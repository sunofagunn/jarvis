# tests/orchestrator/test_backends_stub.py
import pytest
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.hermes import HermesBackend
from jarvis.orchestrator.backends.claude_code import ClaudeCodeBackend
from jarvis.orchestrator.backends.codex import CodexBackend
from jarvis.orchestrator.backends.grok import GrokBackend
from jarvis.orchestrator.backends.local_hermes import LocalHermesBackend

ALL = [HermesBackend, ClaudeCodeBackend, CodexBackend, GrokBackend, LocalHermesBackend]

@pytest.mark.parametrize("cls", ALL)
def test_stub_has_name_and_caps(cls):
    b = cls()
    assert isinstance(b.name, str) and b.name
    assert len(b.capabilities) > 0

@pytest.mark.parametrize("cls", ALL)
def test_stub_raises_helpful_notimplemented(cls):
    b = cls()
    req = AgentRequest(task="x", context=[], skills=[], task_id="t")
    with pytest.raises(NotImplementedError) as exc:
        b.run(req)
    msg = str(exc.value)
    # Must mention what's missing so the user knows how to wire it
    assert any(hint in msg.lower() for hint in
               ("configure", "api key", "daemon", "cli", "url", "replace this stub"))
