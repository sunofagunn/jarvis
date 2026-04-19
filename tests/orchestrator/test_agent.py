# tests/orchestrator/test_agent.py
from jarvis.orchestrator.agent import (
    Agent, AgentRequest, AgentResult, FakeAgent, SkillMeta,
)

def test_fake_agent_returns_canned_result():
    a = FakeAgent(name="fake", capabilities={"test"}, canned_output="ok")
    req = AgentRequest(task="hello", context=[], skills=[], task_id="t1")
    r = a.run(req)
    assert r.ok is True and r.output == "ok"
    assert r.latency_ms >= 0
    assert "fake" in a.name

def test_fake_agent_records_received_requests():
    a = FakeAgent(name="fake", capabilities=set(), canned_output="x")
    a.run(AgentRequest(task="one", context=[], skills=[], task_id="t1"))
    a.run(AgentRequest(task="two", context=[], skills=[], task_id="t2"))
    assert [r.task for r in a.received] == ["one", "two"]

def test_agent_request_roundtrip():
    req = AgentRequest(task="x", context=[], skills=[SkillMeta(name="s", description="d", triggers=["t"])], task_id="t")
    s = req.model_dump_json()
    req2 = AgentRequest.model_validate_json(s)
    assert req2.skills[0].name == "s"
