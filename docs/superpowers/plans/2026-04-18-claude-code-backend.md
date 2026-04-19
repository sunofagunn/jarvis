# Claude Code Backend — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development.

**Goal:** Replace the `ClaudeCodeBackend` stub with a real `claude -p --output-format json` subprocess call. Keep it testable without shelling out; live behavior gated by either an injected runner or `JARVIS_LIVE=1`.

**Architecture:** One file rewritten (`src/jarvis/orchestrator/backends/claude_code.py`) plus a second test file for the real behavior. Update the existing stub test to cover the new seam. Live smoke test marked `@pytest.mark.live`.

**Tech Stack:** Python 3.11 stdlib (`subprocess`, `json`, `shutil`). No new deps.

---

## Task 1: Wire the real backend behind an injectable runner

**Files:**
- Modify: `src/jarvis/orchestrator/backends/claude_code.py`
- Modify: `tests/orchestrator/test_backends_stub.py` (update the Claude Code specific assertions; other backends keep their existing `NotImplementedError` assertion)
- Create: `tests/orchestrator/test_claude_code_backend.py`
- Modify: `pyproject.toml` to add a `live` pytest marker registration.

- [ ] **Step 1: Register the `live` pytest marker**

Edit `pyproject.toml`. Under `[tool.pytest.ini_options]`, add:

```toml
markers = [
  "live: tests that shell out to real external services; opt-in",
]
```

Verify: `pytest --markers | grep -i live` shows the marker.

- [ ] **Step 2: Write new backend test**

```python
# tests/orchestrator/test_claude_code_backend.py
import json
import subprocess
import pytest
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.claude_code import ClaudeCodeBackend, ClaudeRunner

def _req(task="say hi") -> AgentRequest:
    return AgentRequest(task=task, context=[], skills=[], task_id="t1")

def test_fake_runner_success():
    """Inject a runner that returns a canned CLI response; verify parsing."""
    payload = json.dumps({
        "type": "result", "subtype": "success",
        "is_error": False, "num_turns": 1,
        "result": "hi there",
        "duration_ms": 123,
    })
    def runner(argv, stdin_text):
        return subprocess.CompletedProcess(args=argv, returncode=0,
                                           stdout=payload, stderr="")
    b = ClaudeCodeBackend(runner=runner)
    r = b.run(_req())
    assert r.ok is True
    assert "hi there" in r.output
    assert r.latency_ms >= 0

def test_fake_runner_reports_cli_error():
    """Non-zero exit with stderr should surface as ok=False."""
    def runner(argv, stdin_text):
        return subprocess.CompletedProcess(args=argv, returncode=1,
                                           stdout="", stderr="rate limited")
    b = ClaudeCodeBackend(runner=runner)
    r = b.run(_req())
    assert r.ok is False and "rate limited" in (r.reason or "")

def test_fake_runner_reports_is_error_true():
    """CLI returned 0 but is_error=true in JSON — treat as failed."""
    payload = json.dumps({"type":"result","is_error":True,"result":"","num_turns":1})
    def runner(argv, stdin_text):
        return subprocess.CompletedProcess(args=argv, returncode=0,
                                           stdout=payload, stderr="")
    b = ClaudeCodeBackend(runner=runner)
    r = b.run(_req())
    assert r.ok is False and r.reason

def test_fake_runner_handles_malformed_json():
    def runner(argv, stdin_text):
        return subprocess.CompletedProcess(args=argv, returncode=0,
                                           stdout="not json", stderr="")
    b = ClaudeCodeBackend(runner=runner)
    r = b.run(_req())
    assert r.ok is False and "parse" in (r.reason or "").lower()

def test_argv_includes_expected_flags():
    """Spot-check that we invoke claude with the right headless flags."""
    captured = {}
    def runner(argv, stdin_text):
        captured["argv"] = argv
        captured["stdin"] = stdin_text
        payload = json.dumps({"type":"result","is_error":False,"result":"ok","num_turns":1})
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout=payload, stderr="")
    b = ClaudeCodeBackend(runner=runner, cli_path="claude")
    b.run(_req(task="do the thing"))
    assert "claude" in captured["argv"][0]
    assert "-p" in captured["argv"] or "--print" in captured["argv"]
    assert "--output-format" in captured["argv"] and "json" in captured["argv"]
    # prompt goes via stdin, not argv
    assert "do the thing" in captured["stdin"]

def test_default_runner_raises_when_not_live(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    b = ClaudeCodeBackend()
    with pytest.raises(NotImplementedError) as e:
        b.run(_req())
    assert "JARVIS_LIVE" in str(e.value)

@pytest.mark.live
def test_live_smoke_claude_cli():
    """Opt-in smoke test — actually shells out to `claude -p`. Skipped by default."""
    import os, shutil
    if shutil.which("claude") is None:
        pytest.skip("claude CLI not on PATH")
    os.environ["JARVIS_LIVE"] = "1"
    try:
        b = ClaudeCodeBackend()
        r = b.run(_req(task="Reply with just the word: pong"))
        assert r.ok, r.reason
        assert "pong" in r.output.lower()
    finally:
        os.environ.pop("JARVIS_LIVE", None)
```

- [ ] **Step 3: Rewrite the backend**

```python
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
        runner: ClaudeRunner | None = None,
        extra_flags: list[str] | None = None,
    ):
        self.cli_path = cli_path
        self.model = model
        self.max_turns = max_turns
        self.timeout_s = timeout_s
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
```

- [ ] **Step 4: Update the stub test for Claude Code specifically**

The existing `tests/orchestrator/test_backends_stub.py` has a parametrized test that asserts every backend raises NotImplementedError. That is no longer true for `ClaudeCodeBackend`. Remove `ClaudeCodeBackend` from the `ALL` list; the other 4 stubs still raise. Replace the current test file with:

```python
# tests/orchestrator/test_backends_stub.py
import pytest
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.hermes import HermesBackend
from jarvis.orchestrator.backends.codex import CodexBackend
from jarvis.orchestrator.backends.grok import GrokBackend
from jarvis.orchestrator.backends.local_hermes import LocalHermesBackend
from jarvis.orchestrator.backends.claude_code import ClaudeCodeBackend

STUBS = [HermesBackend, CodexBackend, GrokBackend, LocalHermesBackend]
ALL = STUBS + [ClaudeCodeBackend]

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
    """Claude Code is real now — default-runner path is gated by JARVIS_LIVE."""
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    b = ClaudeCodeBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    assert "JARVIS_LIVE" in str(exc.value)
```

- [ ] **Step 5: Run tests**

```
pytest tests/orchestrator/test_claude_code_backend.py -v -m "not live"
pytest tests/orchestrator/test_backends_stub.py -v
pytest -q -m "not live"
```

- All Claude Code backend tests pass (6, excluding the live smoke which skips by marker).
- Stub parametrized tests pass for the other 4 stubs.
- The full suite stays green: 161 + 6 new = 167, minus 1 test we removed from stub parametrization (the old Claude Code raises check) = **167 passed**.

- [ ] **Step 6: Commit**

```bash
git add src/jarvis/orchestrator/backends/claude_code.py tests/orchestrator/test_claude_code_backend.py tests/orchestrator/test_backends_stub.py pyproject.toml
git commit -m "feat(orchestrator/backends): real Claude Code CLI backend (gated by JARVIS_LIVE)"
```

---

## Self-review

- Spec coverage: real subprocess call ✓, JSON parsing ✓, error propagation (exit code, is_error, parse) ✓, timeout ✓, tests use injectable runner ✓, live smoke behind marker ✓.
- No placeholders. The argv shape matches the actual `claude --help` output captured earlier (`-p`, `--output-format`, `--no-session-persistence`).
- The existing stub test still covers the other 4 backends; Claude Code-specific behavior has its own test file.
- The live smoke test is the only thing that could talk to a real `claude` process — gated by `@pytest.mark.live` and `JARVIS_LIVE=1`, skipped by default.
