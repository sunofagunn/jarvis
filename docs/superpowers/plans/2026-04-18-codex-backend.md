# Codex Backend — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development.

**Goal:** Replace the `CodexBackend` stub with a real `codex exec` subprocess call. Same injectable-runner + `JARVIS_LIVE` gate pattern as `ClaudeCodeBackend`.

**Architecture:** One file rewritten (`backends/codex.py`), one new test file, existing stub test already handles the split (`CodexBackend` stays in the stub-NotImplementedError list until we flip it).

**Tech Stack:** Python 3.11 stdlib (`subprocess`, `tempfile`, `os`, `shutil`). No new deps.

**Codex CLI shape** (verified from `codex exec --help`):
- `codex exec [PROMPT]` — non-interactive; prompt via arg or stdin (`-` or piped).
- `--output-last-message <FILE>` — writes the final assistant message to a file.
- `--sandbox read-only|workspace-write|danger-full-access` — sandbox policy.
- `-m <MODEL>` — model override.

We capture the final message via `--output-last-message <tempfile>` and read that file. Cleaner than parsing the stdout stream.

---

## Task 1: Wire the real Codex backend

**Files:**
- Modify: `src/jarvis/orchestrator/backends/codex.py`
- Create: `tests/orchestrator/test_codex_backend.py`
- Modify: `tests/orchestrator/test_backends_stub.py` — remove `CodexBackend` from `STUBS`; add it to the "is-no-longer-a-stub" coverage.

- [ ] **Step 1: Write backend test**

```python
# tests/orchestrator/test_codex_backend.py
import os, shutil, subprocess, tempfile, pytest
from pathlib import Path
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.codex import CodexBackend

def _req(task="say hi") -> AgentRequest:
    return AgentRequest(task=task, context=[], skills=[], task_id="t1")

def _fake_runner(canned_text: str = "codex says hi",
                 returncode: int = 0,
                 stderr: str = "",
                 do_write: bool = True):
    """Returns a runner that writes `canned_text` to --output-last-message's path."""
    def runner(argv, stdin_text):
        # locate --output-last-message <path>
        try:
            i = argv.index("--output-last-message")
            out_path = argv[i + 1]
            if do_write:
                Path(out_path).write_text(canned_text)
        except ValueError:
            pass
        return subprocess.CompletedProcess(args=argv, returncode=returncode,
                                           stdout="event1\nevent2\n", stderr=stderr)
    return runner

def test_success_reads_last_message_file():
    b = CodexBackend(runner=_fake_runner("codex reply"))
    r = b.run(_req())
    assert r.ok is True and r.output == "codex reply"

def test_nonzero_exit_is_failure():
    b = CodexBackend(runner=_fake_runner(returncode=1, stderr="auth required"))
    r = b.run(_req())
    assert r.ok is False and "auth required" in (r.reason or "")

def test_missing_output_file_is_failure():
    b = CodexBackend(runner=_fake_runner(do_write=False))
    r = b.run(_req())
    assert r.ok is False and "no output" in (r.reason or "").lower()

def test_argv_shape():
    captured = {}
    def runner(argv, stdin_text):
        captured["argv"] = argv
        captured["stdin"] = stdin_text
        # write the expected output file
        i = argv.index("--output-last-message")
        Path(argv[i + 1]).write_text("ok")
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="", stderr="")

    b = CodexBackend(runner=runner, model="gpt-5", sandbox="read-only")
    b.run(_req(task="frontend iterate"))
    assert captured["argv"][0].endswith("codex")
    assert "exec" in captured["argv"]
    assert "--sandbox" in captured["argv"] and "read-only" in captured["argv"]
    assert "--output-last-message" in captured["argv"]
    assert "-m" in captured["argv"] and "gpt-5" in captured["argv"]
    # prompt goes via stdin (arg is '-' OR not set)
    assert "frontend iterate" in captured["stdin"]

def test_default_runner_raises_when_not_live(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    b = CodexBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(_req())
    assert "JARVIS_LIVE" in str(exc.value)

def test_context_and_skills_in_stdin():
    captured = {}
    def runner(argv, stdin_text):
        captured["stdin"] = stdin_text
        i = argv.index("--output-last-message")
        Path(argv[i + 1]).write_text("ok")
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="", stderr="")
    from jarvis.memory.models import Fact, Recall
    from jarvis.orchestrator.agent import SkillMeta
    req = AgentRequest(
        task="do the thing",
        context=[Recall(fact=Fact(text="user prefers dark mode", kind="preference"),
                        score=0.9, source="hybrid")],
        skills=[SkillMeta(name="grepper", description="search", triggers=["grep"])],
        task_id="t1",
    )
    CodexBackend(runner=runner).run(req)
    s = captured["stdin"]
    assert "grepper" in s and "dark mode" in s and "do the thing" in s

@pytest.mark.live
def test_live_smoke_codex_cli():
    if shutil.which("codex") is None:
        pytest.skip("codex CLI not on PATH")
    os.environ["JARVIS_LIVE"] = "1"
    try:
        b = CodexBackend(sandbox="read-only")
        r = b.run(_req(task="Reply with just the word: pong"))
        assert r.ok, r.reason
        assert "pong" in r.output.lower()
    finally:
        os.environ.pop("JARVIS_LIVE", None)
```

- [ ] **Step 2: Rewrite `backends/codex.py`**

```python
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
```

- [ ] **Step 3: Update stub test file**

Edit `tests/orchestrator/test_backends_stub.py`:

- Remove `CodexBackend` from `STUBS`.
- Add it to `ALL` so the name/caps test still covers it.
- Add a matching `test_codex_is_no_longer_a_stub` test mirroring the Claude Code one.

Final content:

```python
# tests/orchestrator/test_backends_stub.py
import pytest
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.hermes import HermesBackend
from jarvis.orchestrator.backends.grok import GrokBackend
from jarvis.orchestrator.backends.local_hermes import LocalHermesBackend
from jarvis.orchestrator.backends.claude_code import ClaudeCodeBackend
from jarvis.orchestrator.backends.codex import CodexBackend

STUBS = [HermesBackend, GrokBackend, LocalHermesBackend]
ALL = STUBS + [ClaudeCodeBackend, CodexBackend]

@pytest.mark.parametrize("cls", ALL)
def test_backend_has_name_and_caps(cls):
    b = cls()
    assert isinstance(b.name, str) and b.name
    assert len(b.capabilities) > 0

@pytest.mark.parametrize("cls", STUBS)
def test_stub_raises_helpful_notimplemented(cls):
    b = cls()
    req = AgentRequest(task="x", context=[], skills=[], task_id="t")
    with pytest.raises(NotImplementedError) as exc:
        b.run(req)
    msg = str(exc.value)
    assert any(hint in msg.lower() for hint in
               ("configure", "api key", "daemon", "cli", "url", "replace this stub"))

def test_claude_code_is_no_longer_a_stub(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    b = ClaudeCodeBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    assert "JARVIS_LIVE" in str(exc.value)

def test_codex_is_no_longer_a_stub(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    b = CodexBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    assert "JARVIS_LIVE" in str(exc.value)
```

- [ ] **Step 4: Run**

- `pytest tests/orchestrator/test_codex_backend.py -v -m "not live"` — 6 passed, 1 deselected.
- `pytest tests/orchestrator/test_backends_stub.py -v` — 5 (name/caps) + 3 (stubs) + 2 (not-a-stub) = 10 passed.
- `pytest -q -m "not live"` — expect **173 passed** (167 prior + 6 new Codex tests).

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/orchestrator/backends/codex.py tests/orchestrator/test_codex_backend.py tests/orchestrator/test_backends_stub.py
git commit -m "feat(orchestrator/backends): real Codex CLI backend (gated by JARVIS_LIVE)"
```

---

## Self-review

- Spec coverage: real `codex exec` invocation ✓, `--output-last-message` file read ✓, argv shape assertions ✓, context+skills threaded into stdin ✓, gate behavior ✓, live smoke test behind marker ✓.
- No placeholders. All code blocks complete.
- Safety: default sandbox is `read-only` because the orchestrator runs mutations through the control plane, not through Codex's sandbox. If a caller wants workspace-write, they pass `sandbox="workspace-write"` explicitly — no foot-gun default.
- Temp file cleanup is in a `finally` block with `missing_ok=True` so test runners with tempfile quirks don't fail mysteriously.
