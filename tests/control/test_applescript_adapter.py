# tests/control/test_applescript_adapter.py
import os, shutil, subprocess, pytest
from jarvis.control.adapters.applescript import RealAppleScript

def _fake_runner(stdout: str = "hi", stderr: str = "", returncode: int = 0):
    def runner(argv, stdin_text):
        return subprocess.CompletedProcess(args=argv, returncode=returncode,
                                           stdout=stdout, stderr=stderr)
    return runner

def test_success_captures_stdout():
    osa = RealAppleScript(runner=_fake_runner(stdout="hello world\n"))
    r = osa.run_script('tell application "Finder" to return "hello world"')
    assert r.ok is True and r.source == "applescript"
    assert r.output.get("stdout") == "hello world"

def test_nonzero_exit_returns_failure():
    osa = RealAppleScript(runner=_fake_runner(stderr="syntax error", returncode=1))
    r = osa.run_script("bad script")
    assert r.ok is False and "syntax error" in (r.reason or "")

def test_argv_shape():
    captured = {}
    def runner(argv, stdin_text):
        captured["argv"] = argv
        captured["stdin"] = stdin_text
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="", stderr="")
    osa = RealAppleScript(runner=runner)
    osa.run_script('say "hi"')
    assert captured["argv"][0].endswith("osascript")
    # script goes via stdin (-), not argv, so it's safe regardless of content
    assert captured["argv"][-1] == "-"
    assert 'say "hi"' in captured["stdin"]

def test_timeout_reported():
    def runner(argv, stdin_text):
        raise subprocess.TimeoutExpired(cmd=argv, timeout=1.0)
    osa = RealAppleScript(runner=runner, timeout=1.0)
    r = osa.run_script('delay 10')
    assert r.ok is False and "timeout" in (r.reason or "").lower()

def test_default_runner_gated_when_not_live(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    osa = RealAppleScript()
    r = osa.run_script('tell app "Finder" to return "x"')
    # Non-live returns ok=False with explanatory reason; does NOT execute the script.
    assert r.ok is False and "jarvis_live" in (r.reason or "").lower()

@pytest.mark.live
def test_live_smoke_returns_simple_string():
    if os.environ.get("JARVIS_LIVE") != "1":
        pytest.skip("JARVIS_LIVE not set")
    if shutil.which("osascript") is None:
        pytest.skip("osascript not on PATH")
    osa = RealAppleScript()
    r = osa.run_script('return "pong"')
    assert r.ok, r.reason
    assert "pong" in r.output.get("stdout", "")
