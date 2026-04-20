# src/jarvis/orchestrator/backends/claude_code.py
from __future__ import annotations
import json, os, shutil, subprocess, time
from typing import Callable
from jarvis.orchestrator.agent import AgentRequest, AgentResult

ClaudeRunner = Callable[[list[str], str], subprocess.CompletedProcess]

def _default_runner(argv: list[str], stdin_text: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        argv, input=stdin_text, capture_output=True, text=True, timeout=300,
    )

def _require_live(runner: ClaudeRunner) -> ClaudeRunner:
    """If the caller didn't inject a runner, force JARVIS_LIVE=1 before shelling out."""
    if runner is _default_runner and os.environ.get("JARVIS_LIVE") != "1":
        def blocked(argv: list[str], stdin_text: str) -> subprocess.CompletedProcess:
            raise NotImplementedError(
                "ClaudeCodeBackend default runner is gated. Set JARVIS_LIVE=1 to shell "
                "out to the `claude` CLI, or inject a runner= for tests."
            )
        return blocked
    return runner

class ClaudeCodeBackend:
    """Real Claude Code CLI backend.

    Uses `claude -p --output-format json` for headless one-shot runs. The prompt
    is passed over stdin (avoids argv length + quoting pitfalls). Behavior:

    - `runner` default shells out; gated by JARVIS_LIVE=1.
    - Tests inject a `runner` returning a fake `CompletedProcess`.
    - JSON shape: {"type":"result","is_error":bool,"result":str,"num_turns":int,...}
    """

    name = "claude_code"
    capabilities = frozenset({"repo", "refactor", "tests", "implementation"})

    def __init__(
        self, *,
        cli_path: str = "claude",
        model: str | None = None,
        max_turns: int | None = None,
        timeout_s: float = 300.0,
        allow_dirs: list[str] | None = None,
        skip_permissions: bool = False,
        runner: ClaudeRunner | None = None,
        extra_flags: list[str] | None = None,
    ):
        self.cli_path = cli_path
        self.model = model
        self.max_turns = max_turns
        self.timeout_s = timeout_s
        # Claude Code defaults to the workspace dir only. Tell it about
        # writable build directories so it doesn't prompt for each write.
        self.allow_dirs = list(allow_dirs or [])
        # In autonomous Jarvis mode, Claude's own approval prompts are
        # redundant with our verifier+safe-mode gates. Allow skipping them.
        self.skip_permissions = skip_permissions
        self._runner = runner or _default_runner
        self._extra = list(extra_flags or [])

    def _resolve_cli(self) -> str:
        p = shutil.which(self.cli_path) or self.cli_path
        return p

    def _argv(self) -> list[str]:
        argv = [
            self._resolve_cli(), "-p",
            "--output-format", "json",
            "--no-session-persistence",
        ]
        if self.model:
            argv += ["--model", self.model]
        if self.max_turns is not None:
            argv += ["--max-turns", str(self.max_turns)]
        for d in self.allow_dirs:
            argv += ["--add-dir", d]
        if self.skip_permissions:
            argv += ["--dangerously-skip-permissions"]
        argv += self._extra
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
        argv = self._argv()
        runner = _require_live(self._runner)
        t0 = time.perf_counter()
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

        try:
            payload = json.loads(cp.stdout or "{}")
        except json.JSONDecodeError as e:
            return AgentResult(ok=False, reason=f"json parse error: {e}",
                               latency_ms=latency_ms)

        if payload.get("is_error"):
            reason = payload.get("result") or payload.get("subtype") or "cli reported is_error=true"
            return AgentResult(ok=False, reason=reason, latency_ms=latency_ms)

        result_text = payload.get("result") or ""
        used = []
        if payload.get("num_turns") is not None:
            used.append(f"claude:{payload['num_turns']}turn")
        return AgentResult(
            ok=True, output=result_text, used_tools=used, latency_ms=latency_ms,
        )
