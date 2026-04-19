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
