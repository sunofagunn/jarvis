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
