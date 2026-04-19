import os, pytest
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.local_hermes import LocalHermesBackend

def _req(task="say hi") -> AgentRequest:
    return AgentRequest(task=task, context=[], skills=[], task_id="t1")

def test_injected_generator_success():
    calls = []
    def gen(prompt: str) -> str:
        calls.append(prompt)
        return "local reply"
    b = LocalHermesBackend(generate=gen)
    r = b.run(_req(task="hello"))
    assert r.ok is True and r.output == "local reply"
    assert "hello" in calls[0]

def test_injected_generator_exception_fails_gracefully():
    def gen(prompt: str) -> str:
        raise RuntimeError("out of memory")
    b = LocalHermesBackend(generate=gen)
    r = b.run(_req())
    assert r.ok is False and "out of memory" in (r.reason or "")

def test_empty_output_is_failure():
    b = LocalHermesBackend(generate=lambda p: "")
    r = b.run(_req())
    assert r.ok is False and "empty" in (r.reason or "").lower()

def test_context_and_skills_in_prompt():
    from jarvis.memory.models import Fact, Recall
    from jarvis.orchestrator.agent import SkillMeta
    captured = {}
    def gen(prompt: str) -> str:
        captured["prompt"] = prompt
        return "ok"
    b = LocalHermesBackend(generate=gen)
    req = AgentRequest(
        task="private summary please",
        context=[Recall(fact=Fact(text="user is in Bangalore", kind="fact"),
                        score=0.9, source="semantic")],
        skills=[SkillMeta(name="summarize", description="summarizes text",
                          triggers=["summary"])],
        task_id="t1",
    )
    b.run(req)
    assert "summarize" in captured["prompt"]
    assert "Bangalore" in captured["prompt"]
    assert "private summary please" in captured["prompt"]

def test_default_generate_gated_without_live(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    b = LocalHermesBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(_req())
    msg = str(exc.value).lower()
    assert "jarvis_live" in msg or "mlx" in msg

def test_default_generate_without_mlx_raises_helpfully(monkeypatch):
    """With JARVIS_LIVE=1 but mlx_lm not importable, raise a helpful NotImplementedError
    that tells the user to install the [mlx] extra."""
    monkeypatch.setenv("JARVIS_LIVE", "1")
    b = LocalHermesBackend(_mlx_available=False)
    with pytest.raises(NotImplementedError) as exc:
        b.run(_req())
    msg = str(exc.value).lower()
    assert "mlx" in msg and ("install" in msg or "pip install" in msg)

def test_max_tokens_respected():
    """If the injected generator accepts **kwargs, max_tokens should be forwarded."""
    seen = {}
    def gen(prompt: str, *, max_tokens: int | None = None) -> str:
        seen["mt"] = max_tokens
        return "x"
    b = LocalHermesBackend(generate=gen, max_tokens=64)
    b.run(_req())
    assert seen["mt"] == 64

@pytest.mark.live
def test_live_smoke_local_hermes():
    if os.environ.get("JARVIS_LIVE") != "1":
        pytest.skip("JARVIS_LIVE not set")
    try:
        import mlx_lm  # noqa: F401
    except ImportError:
        pytest.skip("mlx-lm not installed (pip install -e '.[mlx]')")
    b = LocalHermesBackend()
    r = b.run(_req(task="Reply with just the word: pong"))
    assert r.ok, r.reason
    assert "pong" in r.output.lower()
