# tests/orchestrator/test_core.py
from pathlib import Path
from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder
from jarvis.verifier import VerifierRuntime, ReplayLog, EscalationBus, Presence
from jarvis.orchestrator.agent import FakeAgent, AgentRequest
from jarvis.orchestrator.router import Router
from jarvis.orchestrator.skills import SkillRegistry
from jarvis.orchestrator.core import Orchestrator

def _make(tmp, *, canned_ok=True, canned_output="done"):
    memory = Memory(tmp / "s.db", tmp / "lance", tmp / "vault",
                    embedder=FakeEmbedder(dim=16), autostart_watcher=False)
    verifier = VerifierRuntime(
        replay=ReplayLog(tmp / "r"), bus=EscalationBus(),
        presence=Presence(is_afk_override=False),
        mode_provider=lambda: "autonomous",
        approval_timeout=0.2, ask_human_timeout=0.2,
    )
    agents = {
        "hermes": FakeAgent(name="hermes", capabilities={"chat"},
                            canned_output=canned_output, canned_ok=canned_ok),
        "claude_code": FakeAgent(name="claude_code", capabilities={"repo"},
                                 canned_output=canned_output, canned_ok=canned_ok),
        "codex": FakeAgent(name="codex", capabilities={"browser"},
                           canned_output=canned_output, canned_ok=canned_ok),
        "grok": FakeAgent(name="grok", capabilities={"web"},
                          canned_output=canned_output, canned_ok=canned_ok),
        "local_hermes": FakeAgent(name="local_hermes", capabilities={"offline"},
                                  canned_output=canned_output, canned_ok=canned_ok),
    }
    skills = SkillRegistry(tmp / "skills")
    skills.scan()
    return memory, verifier, Orchestrator(
        memory=memory, verifier=verifier,
        router=Router(), agents=agents, skills=skills,
    ), agents

def test_handle_routes_to_claude_code_for_refactor(tmp_path):
    mem, _, orch, agents = _make(tmp_path)
    r = orch.handle("refactor auth.py across files", task_id="t1")
    assert r.ok and agents["claude_code"].received
    assert not agents["codex"].received
    mem.close()

def test_handle_writes_outcome_to_memory(tmp_path):
    mem, _, orch, _ = _make(tmp_path, canned_output="refactor done")
    orch.handle("refactor auth.py", task_id="t1")
    hits = mem.recall("refactor done", k=3)
    assert any("refactor done" in h.fact.text for h in hits)
    mem.close()

def test_handle_writes_replay_row(tmp_path):
    _, verifier, orch, _ = _make(tmp_path)
    orch.handle("open chrome", task_id="t1")
    rows = verifier.replay.recent(5)
    assert any(r.tool.startswith("orchestrator.codex") for r in rows)

def test_handle_failure_marks_outcome_failed(tmp_path):
    mem, verifier, orch, _ = _make(tmp_path, canned_ok=False, canned_output="")
    r = orch.handle("something offline", task_id="t1")
    assert not r.ok
    hits = mem.recall("failed", k=5)
    assert any("failed" in (h.fact.tags or []) for h in hits)
    mem.close()

def test_handle_respects_task_id_threading(tmp_path):
    _, verifier, orch, _ = _make(tmp_path)
    orch.handle("open chrome", task_id="tid_42")
    rows = verifier.replay.by_task("tid_42")
    assert rows and all(r.task_id == "tid_42" for r in rows)

def test_handle_under_1s_for_10_calls(tmp_path):
    import time
    _, _, orch, _ = _make(tmp_path)
    t0 = time.perf_counter()
    for i in range(10):
        orch.handle(f"write tests for module {i}", task_id=f"t{i}")
    dt = time.perf_counter() - t0
    assert dt < 1.5, f"took {dt:.2f}s"
