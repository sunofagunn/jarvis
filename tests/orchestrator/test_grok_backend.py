# tests/orchestrator/test_grok_backend.py
import json, os, pytest, httpx
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.grok import GrokBackend

def _req(task="say hi") -> AgentRequest:
    return AgentRequest(task=task, context=[], skills=[], task_id="t1")

def _mock(responder):
    """Build an httpx.Client with a MockTransport around `responder`."""
    def handler(req: httpx.Request) -> httpx.Response:
        return responder(req)
    return httpx.Client(transport=httpx.MockTransport(handler))

def test_success_parses_choice_content():
    captured = {}
    def responder(req: httpx.Request) -> httpx.Response:
        captured["url"] = str(req.url)
        captured["auth"] = req.headers.get("authorization", "")
        captured["body"] = json.loads(req.content.decode())
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "btc is $68k"}}],
            "usage": {"total_tokens": 42},
        })
    b = GrokBackend(api_key="test_key", client=_mock(responder))
    r = b.run(_req(task="latest btc"))
    assert r.ok is True and r.output == "btc is $68k"
    assert "api.x.ai" in captured["url"] and "chat/completions" in captured["url"]
    assert captured["auth"].startswith("Bearer test_key")
    # prompt goes in messages[-1].content
    assert captured["body"]["messages"][-1]["content"].endswith("latest btc")
    assert captured["body"]["stream"] is False

def test_non_200_is_failure():
    def responder(req):
        return httpx.Response(401, json={"error": {"message": "invalid api key"}})
    b = GrokBackend(api_key="bad", client=_mock(responder))
    r = b.run(_req())
    assert r.ok is False and "401" in (r.reason or "") and "invalid api key" in (r.reason or "")

def test_network_error_is_failure():
    def responder(req):
        raise httpx.ConnectError("no route to host")
    b = GrokBackend(api_key="x", client=_mock(responder))
    r = b.run(_req())
    assert r.ok is False and ("no route" in (r.reason or "").lower()
                              or "connecterror" in (r.reason or "").lower())

def test_empty_choices_is_failure():
    def responder(req):
        return httpx.Response(200, json={"choices": []})
    b = GrokBackend(api_key="x", client=_mock(responder))
    r = b.run(_req())
    assert r.ok is False and "no choice" in (r.reason or "").lower()

def test_context_and_skills_in_prompt():
    from jarvis.memory.models import Fact, Recall
    from jarvis.orchestrator.agent import SkillMeta
    captured = {}
    def responder(req):
        captured["body"] = json.loads(req.content.decode())
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}}],
        })
    b = GrokBackend(api_key="x", client=_mock(responder))
    req = AgentRequest(
        task="summarize the news",
        context=[Recall(fact=Fact(text="user in Bangalore", kind="fact"),
                        score=0.9, source="semantic")],
        skills=[SkillMeta(name="news_skill", description="fetches headlines",
                          triggers=["news"])],
        task_id="t1",
    )
    b.run(req)
    last = captured["body"]["messages"][-1]["content"]
    assert "news_skill" in last and "Bangalore" in last and "summarize" in last

def test_default_no_api_key_raises(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    b = GrokBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(_req())
    msg = str(exc.value)
    assert "XAI_API_KEY" in msg

@pytest.mark.live
def test_live_smoke_grok():
    if not os.environ.get("XAI_API_KEY"):
        pytest.skip("XAI_API_KEY not set")
    b = GrokBackend()
    r = b.run(_req(task="Reply with just the word: pong"))
    assert r.ok, r.reason
    assert "pong" in r.output.lower()
