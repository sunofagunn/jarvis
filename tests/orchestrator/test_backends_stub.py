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
