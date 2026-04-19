# tests/orchestrator/test_acceptance.py
from pathlib import Path
from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder
from jarvis.verifier import VerifierRuntime, ReplayLog, EscalationBus, Presence
from jarvis.orchestrator import FakeAgent, Orchestrator, Router, SkillRegistry

def _env(tmp):
    mem = Memory(tmp / "s.db", tmp / "l", tmp / "v",
                 embedder=FakeEmbedder(dim=16), autostart_watcher=False)
    ver = VerifierRuntime(
        replay=ReplayLog(tmp / "r"), bus=EscalationBus(),
        presence=Presence(is_afk_override=False),
        mode_provider=lambda: "autonomous",
    )
    skills_root = tmp / "skills"
    skills_root.mkdir()
    (skills_root / "grepper").mkdir()
    (skills_root / "grepper" / "SKILL.md").write_text(
        "---\nname: grepper\ndescription: helps you search\ntriggers: [grep, search]\n---\nUse ripgrep."
    )
    reg = SkillRegistry(skills_root); reg.scan()
    agents = {n: FakeAgent(name=n, capabilities=set(), canned_output=f"{n} ran")
              for n in ["hermes","claude_code","codex","grok","local_hermes"]}
    return mem, ver, Orchestrator(memory=mem, verifier=ver, router=Router(),
                                  agents=agents, skills=reg), agents

def test_skill_matched_on_trigger_word(tmp_path):
    mem, _, orch, agents = _env(tmp_path)
    orch.handle("please grep logs for error", task_id="t1")
    got = agents["hermes"].received[-1] if agents["hermes"].received else None
    # 'grep' has no router rule → default hermes; skill should be attached
    assert got is not None
    assert any(s.name == "grepper" for s in got.skills)
    mem.close()

def test_routing_coverage_end_to_end(tmp_path):
    mem, ver, orch, agents = _env(tmp_path)
    cases = [
        ("refactor auth.py across files", "claude_code"),
        ("open chrome and go to github", "codex"),
        ("latest btc price", "grok"),
        ("summarize this offline", "local_hermes"),
        ("let's brainstorm dinner", "hermes"),
    ]
    for i, (prompt, expected) in enumerate(cases):
        r = orch.handle(prompt, task_id=f"t{i}")
        assert r.ok, f"{prompt}: {r.reason}"
        assert agents[expected].received, f"{prompt} did not hit {expected}"
    # every call should be in the replay log
    rows = ver.replay.recent(10)
    assert len(rows) == len(cases)
    mem.close()

def test_outcome_written_and_recallable(tmp_path):
    mem, _, orch, _ = _env(tmp_path)
    orch.handle("refactor something", task_id="t1")
    hits = mem.recall("claude_code ran", k=3)
    assert any("claude_code ran" in h.fact.text for h in hits)
    mem.close()
