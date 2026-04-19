import json, os, pytest, httpx
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.hermes import HermesBackend

def _req(task="hello") -> AgentRequest:
    return AgentRequest(task=task, context=[], skills=[], task_id="t1")

def _mock(responder):
    return httpx.Client(transport=httpx.MockTransport(responder))

def test_success_parses_response_content():
    captured = {}
    def responder(req):
        captured["url"] = str(req.url)
        captured["body"] = json.loads(req.content.decode())
        return httpx.Response(200, json={
            "session_id": "jarvis-default",
            "response": {"content": "hermes here", "tool_calls": []},
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })
    b = HermesBackend(client=_mock(responder))
    r = b.run(_req(task="what's my name"))
    assert r.ok is True and r.output == "hermes here"
    assert "/sessions/jarvis-default/messages" in captured["url"]
    assert captured["body"]["content"].endswith("what's my name")
    assert captured["body"]["stream"] is False

def test_custom_session_id_used():
    captured = {}
    def responder(req):
        captured["url"] = str(req.url)
        return httpx.Response(200, json={"response": {"content": "ok"}})
    b = HermesBackend(client=_mock(responder), session_id="custom-session")
    b.run(_req())
    assert "/sessions/custom-session/messages" in captured["url"]

def test_non_200_is_failure():
    def responder(req):
        return httpx.Response(502, json={"error": "hermes daemon crashed"})
    b = HermesBackend(client=_mock(responder))
    r = b.run(_req())
    assert r.ok is False and "502" in (r.reason or "")

def test_connection_refused_is_failure():
    def responder(req):
        raise httpx.ConnectError("connection refused")
    b = HermesBackend(client=_mock(responder))
    r = b.run(_req())
    assert r.ok is False
    reason_l = (r.reason or "").lower()
    assert "connection refused" in reason_l or "connecterror" in reason_l

def test_missing_content_is_failure():
    def responder(req):
        return httpx.Response(200, json={"response": {}})
    b = HermesBackend(client=_mock(responder))
    r = b.run(_req())
    assert r.ok is False and "no content" in (r.reason or "").lower()

def test_bearer_token_when_set():
    captured = {}
    def responder(req):
        captured["auth"] = req.headers.get("authorization", "")
        return httpx.Response(200, json={"response": {"content": "ok"}})
    b = HermesBackend(client=_mock(responder), bearer_token="t_abc")
    b.run(_req())
    assert captured["auth"] == "Bearer t_abc"

def test_context_and_skills_in_content():
    from jarvis.memory.models import Fact, Recall
    from jarvis.orchestrator.agent import SkillMeta
    captured = {}
    def responder(req):
        captured["body"] = json.loads(req.content.decode())
        return httpx.Response(200, json={"response": {"content": "ok"}})
    b = HermesBackend(client=_mock(responder))
    req = AgentRequest(
        task="schedule my day",
        context=[Recall(fact=Fact(text="prefers mornings", kind="preference"),
                        score=0.9, source="semantic")],
        skills=[SkillMeta(name="calendar", description="schedules events", triggers=["schedule"])],
        task_id="t1",
    )
    b.run(req)
    content = captured["body"]["content"]
    assert "calendar" in content and "mornings" in content and "schedule my day" in content

def test_default_no_daemon_reachable_raises_helpfully(monkeypatch):
    """Without JARVIS_LIVE AND no client injection, constructor allows live path
    but the underlying connect will fail at runtime. Without JARVIS_LIVE=1,
    we gate the default client path with a helpful NotImplementedError."""
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    b = HermesBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(_req())
    assert "JARVIS_LIVE" in str(exc.value) or "hermes" in str(exc.value).lower()

@pytest.mark.live
def test_live_smoke_hermes():
    import socket
    os.environ["JARVIS_LIVE"] = "1"
    try:
        # probe for daemon
        s = socket.socket(); s.settimeout(0.5)
        try:
            s.connect(("127.0.0.1", 4500))
            s.close()
        except OSError:
            pytest.skip("hermes daemon not listening on 127.0.0.1:4500")
        b = HermesBackend()
        r = b.run(_req(task="Reply with just the word: pong"))
        assert r.ok, r.reason
        assert "pong" in r.output.lower()
    finally:
        os.environ.pop("JARVIS_LIVE", None)
