# src/jarvis/orchestrator/backends/codex.py
from __future__ import annotations
import os, shutil, subprocess, tempfile, time
from pathlib import Path
from typing import Callable
from jarvis.orchestrator.agent import AgentRequest, AgentResult

CodexRunner = Callable[[list[str], str], subprocess.CompletedProcess]

def _default_runner(argv: list[str], stdin_text: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        argv, input=stdin_text, capture_output=True, text=True, timeout=600,
    )

def _require_live(runner: CodexRunner) -> CodexRunner:
    if runner is _default_runner and os.environ.get("JARVIS_LIVE") != "1":
        def blocked(argv: list[str], stdin_text: str) -> subprocess.CompletedProcess:
            raise NotImplementedError(
                "CodexBackend default runner is gated. Set JARVIS_LIVE=1 to shell out "
                "to the `codex` CLI, or inject a runner= for tests."
            )
        return blocked
    return runner

class CodexBackend:
    """Real Codex CLI backend.

    Uses `codex exec --output-last-message <tempfile>` to capture the final assistant
    message. Prompt is fed via stdin (so context and skills embed cleanly without
    argv quoting issues). Default sandbox policy is read-only — the orchestrator
    routes mutating requests through the control plane, not Codex's sandbox.
    """

    name = "codex"
    capabilities = frozenset({"browser", "desktop", "frontend", "background"})

    def __init__(
        self, *,
        cli_path: str = "codex",
        model: str | None = None,
        sandbox: str = "read-only",
        timeout_s: float = 600.0,
        runner: CodexRunner | None = None,
        extra_flags: list[str] | None = None,
    ):
        self.cli_path = cli_path
        self.model = model
        self.sandbox = sandbox
        self.timeout_s = timeout_s
        self._runner = runner or _default_runner
        self._extra = list(extra_flags or [])

    def _resolve_cli(self) -> str:
        return shutil.which(self.cli_path) or self.cli_path

    def _argv(self, out_file: str) -> list[str]:
        argv = [self._resolve_cli(), "exec",
                "--sandbox", self.sandbox,
                "--output-last-message", out_file]
        if self.model:
            argv += ["-m", self.model]
        argv += self._extra
        # trailing "-" makes codex read the prompt from stdin
        argv.append("-")
        return argv

    def _compose_prompt(self, req: AgentRequest) -> str:
        parts: list[str] = []
        if req.skills:
            lines = ["Relevant skills:"]
            for s in req.skills:
                lines.append(f"- {s.name}: {s.description}")
            parts.append("\n".join(lines))
        if req.context:
            lines = ["Context:"]
            for r in req.context[:6]:
                lines.append(f"- ({r.fact.kind}) {r.fact.text}")
            parts.append("\n".join(lines))
        parts.append(req.task)
        return "\n\n".join(parts)

    def run(self, req: AgentRequest) -> AgentResult:
        prompt = self._compose_prompt(req)
        runner = _require_live(self._runner)
        t0 = time.perf_counter()

        with tempfile.NamedTemporaryFile(prefix="codex-out-", suffix=".txt",
                                          delete=False) as tf:
            out_path = tf.name
        try:
            argv = self._argv(out_path)
            try:
                cp = runner(argv, prompt)
            except subprocess.TimeoutExpired:
                return AgentResult(ok=False, reason="timeout",
                                   latency_ms=int((time.perf_counter() - t0) * 1000))
            except FileNotFoundError as e:
                return AgentResult(ok=False, reason=f"cli not found: {e}",
                                   latency_ms=int((time.perf_counter() - t0) * 1000))

            latency_ms = int((time.perf_counter() - t0) * 1000)
            if cp.returncode != 0:
                reason = (cp.stderr or "").strip() or f"exit code {cp.returncode}"
                return AgentResult(ok=False, reason=reason, latency_ms=latency_ms)

            out_file = Path(out_path)
            if not out_file.exists() or out_file.stat().st_size == 0:
                return AgentResult(ok=False, reason="no output message from codex",
                                   latency_ms=latency_ms)
            text = out_file.read_text(encoding="utf-8", errors="replace").strip()
            return AgentResult(ok=True, output=text, used_tools=["codex:exec"],
                               latency_ms=latency_ms)
        finally:
            try:
                Path(out_path).unlink(missing_ok=True)
            except Exception:
                pass
