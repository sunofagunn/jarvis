import os, subprocess, pytest
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.hermes import HermesBackend


def _req(task="hi") -> AgentRequest:
    return AgentRequest(task=task, context=[], skills=[], task_id="t1")


def _runner(stdout: str = "", stderr: str = "", returncode: int = 0):
    def r(argv, stdin_text):
        return subprocess.CompletedProcess(args=argv, returncode=returncode,
                                           stdout=stdout, stderr=stderr)
    return r


def _boxed(answer: str) -> str:
    """Mimic the Hermes chat CLI boxed panel."""
    return (
        "Query: hi\n"
        "Initializing agent...\n"
        "\n\n"
        "╭─ ⚕ Hermes ───────────────────────────────────────╮\n"
        f"    {answer}\n"
        "╰──────────────────────────────────────────────────╯\n"
        "\n"
        "Resume this session with:\n"
        "  hermes --resume 20260419_120000_abcdef\n"
    )


def test_success_extracts_boxed_answer():
    b = HermesBackend(runner=_runner(stdout=_boxed("pong")))
    r = b.run(_req())
    assert r.ok is True and "pong" in r.output


def test_multi_line_answer():
    body = "line one\n    line two\n    line three"
    b = HermesBackend(runner=_runner(stdout=_boxed(body)))
    r = b.run(_req())
    assert r.ok and "line one" in r.output and "line three" in r.output


def test_nonzero_exit_is_failure():
    b = HermesBackend(runner=_runner(stderr="config missing", returncode=1))
    r = b.run(_req())
    assert r.ok is False and "config missing" in (r.reason or "")


def test_file_not_found_is_failure():
    def missing(argv, stdin):
        raise FileNotFoundError("no hermes CLI")
    b = HermesBackend(runner=missing)
    r = b.run(_req())
    assert r.ok is False and "hermes CLI not found" in (r.reason or "")


def test_provider_and_model_in_argv():
    captured = {}
    def r(argv, stdin):
        captured["argv"] = argv
        return subprocess.CompletedProcess(args=argv, returncode=0,
                                           stdout=_boxed("ok"), stderr="")
    b = HermesBackend(runner=r, provider="xai", model="grok-4-latest")
    b.run(_req())
    assert "--provider" in captured["argv"] and "xai" in captured["argv"]
    assert "-m" in captured["argv"] and "grok-4-latest" in captured["argv"]
    assert "chat" in captured["argv"] and "-q" in captured["argv"]


def test_context_and_skills_in_query():
    from jarvis.memory.models import Fact, Recall
    from jarvis.orchestrator.agent import SkillMeta
    captured = {}
    def r(argv, stdin):
        captured["argv"] = argv
        return subprocess.CompletedProcess(args=argv, returncode=0,
                                           stdout=_boxed("ok"), stderr="")
    req = AgentRequest(
        task="schedule today",
        context=[Recall(fact=Fact(text="prefers mornings", kind="preference"),
                        score=0.9, source="semantic")],
        skills=[SkillMeta(name="cal", description="calendar", triggers=["schedule"])],
        task_id="t1",
    )
    HermesBackend(runner=r).run(req)
    q = captured["argv"][captured["argv"].index("-q") + 1]
    assert "cal" in q and "mornings" in q and "schedule today" in q


def test_empty_output_is_failure():
    b = HermesBackend(runner=_runner(stdout=""))
    r = b.run(_req())
    assert r.ok is False and "empty" in (r.reason or "").lower()


def test_default_runner_gated_when_not_live(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    b = HermesBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(_req())
    assert "JARVIS_LIVE" in str(exc.value)


@pytest.mark.live
def test_live_smoke_hermes_cli():
    if os.environ.get("JARVIS_LIVE") != "1":
        pytest.skip("JARVIS_LIVE not set")
    import shutil
    if shutil.which("hermes") is None and not os.path.isfile(os.path.expanduser("~/.local/bin/hermes")):
        pytest.skip("hermes CLI not installed")
    if not os.environ.get("XAI_API_KEY") and not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("no LLM provider credentials available")
    b = HermesBackend(provider="xai", model="grok-4-latest")
    r = b.run(_req(task="Reply with exactly one word: pong"))
    assert r.ok, r.reason
    assert "pong" in r.output.lower()
