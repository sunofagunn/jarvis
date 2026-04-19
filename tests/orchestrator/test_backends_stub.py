import pytest
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.hermes import HermesBackend
from jarvis.orchestrator.backends.local_hermes import LocalHermesBackend
from jarvis.orchestrator.backends.claude_code import ClaudeCodeBackend
from jarvis.orchestrator.backends.codex import CodexBackend
from jarvis.orchestrator.backends.grok import GrokBackend

STUBS = [LocalHermesBackend]
ALL = STUBS + [ClaudeCodeBackend, CodexBackend, GrokBackend, HermesBackend]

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
    with pytest.raises(NotImplementedError) as exc:
        ClaudeCodeBackend().run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    assert "JARVIS_LIVE" in str(exc.value)

def test_codex_is_no_longer_a_stub(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    with pytest.raises(NotImplementedError) as exc:
        CodexBackend().run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    assert "JARVIS_LIVE" in str(exc.value)

def test_grok_is_no_longer_a_stub(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    with pytest.raises(NotImplementedError) as exc:
        GrokBackend().run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    assert "XAI_API_KEY" in str(exc.value)

def test_hermes_is_no_longer_a_stub(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    with pytest.raises(NotImplementedError) as exc:
        HermesBackend().run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    msg = str(exc.value).lower()
    assert "jarvis_live" in msg or "hermes" in msg
