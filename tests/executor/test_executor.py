import json, pytest
from jarvis.executor.executor import MultiStepExecutor
from jarvis.executor.models import Plan, Step
from jarvis.executor.planner import Planner
from jarvis.orchestrator import Orchestrator, Router, SkillRegistry, FakeAgent
from jarvis.orchestrator.agent import AgentResult
from jarvis.verifier import EscalationBus, ReplayLog, VerifierRuntime, Presence
from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder
from jarvis.control import ControlPlane
from jarvis.control.adapters.fake import (
    FakeAX, FakeAppleScript, FakeOmniParser, FakeBrowser,
)
from jarvis.control.models import Rect, UIElement


def _env(tmp_path, *, planner_json: str = None, agent_outputs: dict = None):
    mem = Memory(tmp_path / "s.db", tmp_path / "l", tmp_path / "v",
                 embedder=FakeEmbedder(dim=8), autostart_watcher=False)
    bus = EscalationBus()
    verifier = VerifierRuntime(
        replay=ReplayLog(tmp_path / "r"), bus=bus,
        presence=Presence(is_afk_override=False),
        mode_provider=lambda: "autonomous",
        approval_timeout=0.2, ask_human_timeout=0.2,
    )
    agent_outputs = agent_outputs or {}
    agents = {
        n: FakeAgent(name=n, capabilities=set(),
                     canned_output=agent_outputs.get(n, f"{n} ran"))
        for n in ["hermes", "claude_code", "codex", "grok", "local_hermes"]
    }
    # Planner agent is just another FakeAgent returning canned JSON
    planner_agent = FakeAgent(
        name="planner", capabilities=set(),
        canned_output=planner_json or json.dumps({
            "steps": [
                {"tool": "done", "args": {"answer": "empty"}},
            ],
        }),
    )
    skills = SkillRegistry(tmp_path / "sk"); skills.scan()
    orch = Orchestrator(memory=mem, verifier=verifier, router=Router(),
                        agents=agents, skills=skills)
    ax = FakeAX()
    ax.add_element(UIElement(role="AXButton", app="X", title="Send",
                             frame=Rect(x=10, y=20, w=30, h=40), source="ax"))
    control = ControlPlane(verifier=verifier, ax=ax, osa=FakeAppleScript(),
                           omni=FakeOmniParser(), browser=FakeBrowser(),
                           safe_mode=False)  # test live writes
    omni = FakeOmniParser(detections=[
        {"label": "Send button", "box": Rect(x=100, y=100, w=50, h=30), "confidence": 0.9},
    ])
    return {
        "memory": mem, "orch": orch, "control": control, "omni": omni,
        "planner": Planner(planner_agent),
    }


def test_single_done_step(tmp_path):
    e = _env(tmp_path, planner_json=json.dumps({
        "steps": [{"tool": "done", "args": {"answer": "hello"}}]
    }))
    ex = MultiStepExecutor(orchestrator=e["orch"], control=e["control"],
                           memory=e["memory"], planner=e["planner"], omni=e["omni"])
    task = ex.run("say hello")
    assert task.status == "done"
    assert task.final_answer == "hello"
    assert len(task.history) == 1
    e["memory"].close()


def test_vision_screenshot_then_detect_then_click(tmp_path):
    e = _env(tmp_path, planner_json=json.dumps({
        "steps": [
            {"tool": "vision.screenshot", "args": {}},
            {"tool": "vision.detect", "args": {}},
            {"tool": "control.click", "args": {"label": "Send"}},
            {"tool": "done", "args": {"answer": "clicked"}},
        ]
    }))
    ex = MultiStepExecutor(orchestrator=e["orch"], control=e["control"],
                           memory=e["memory"], planner=e["planner"], omni=e["omni"])
    task = ex.run("click Send")
    assert task.status == "done", task.final_answer
    # check each step ran and was ok
    tools = [h.tool for h in task.history]
    assert tools == ["vision.screenshot", "vision.detect", "control.click", "done"]
    for h in task.history:
        assert h.ok, (h.tool, h.reason)
    e["memory"].close()


def test_agent_step_routes_to_named_backend(tmp_path):
    e = _env(tmp_path, planner_json=json.dumps({
        "steps": [
            {"tool": "agent.grok", "args": {"prompt": "latest weather"}},
            {"tool": "done", "args": {}, "refs": {"answer_from_step": "<previous>"}},
        ]
    }), agent_outputs={"grok": "sunny and 72"})
    ex = MultiStepExecutor(orchestrator=e["orch"], control=e["control"],
                           memory=e["memory"], planner=e["planner"], omni=e["omni"])
    task = ex.run("what's the weather")
    assert task.status == "done"
    assert "sunny" in (task.final_answer or "") or any(
        "sunny" in str(h.output) for h in task.history
    )
    e["memory"].close()


def test_memory_recall_and_remember(tmp_path):
    e = _env(tmp_path, planner_json=json.dumps({
        "steps": [
            {"tool": "memory.remember", "args": {"text": "user likes dark mode",
                                                 "kind": "preference"}},
            {"tool": "memory.recall", "args": {"query": "dark mode", "k": 3}},
            {"tool": "done", "args": {"answer": "recalled"},
             "refs": {"answer": "<previous>"}},
        ]
    }))
    ex = MultiStepExecutor(orchestrator=e["orch"], control=e["control"],
                           memory=e["memory"], planner=e["planner"], omni=e["omni"])
    task = ex.run("remember my preferences")
    assert task.status == "done"
    # recall step output should include the stored fact
    recall_hit = [h for h in task.history if h.tool == "memory.recall"][0]
    texts = [r["text"] for r in recall_hit.output]
    assert any("dark mode" in t for t in texts)
    e["memory"].close()


def test_failure_triggers_replan_then_recovery(tmp_path):
    # First plan: attempt an unknown tool via careful injection — simulate by a
    # plan that calls control.click with no target and no detections, which raises.
    planner_json = json.dumps({
        "steps": [
            {"tool": "control.click", "args": {}},
            {"tool": "done", "args": {"answer": "wont reach"}},
        ]
    })
    e = _env(tmp_path, planner_json=planner_json)
    # The replanner is the same FakeAgent so it keeps returning the same JSON.
    # To recover, swap its canned output mid-run — achieved via a mutable holder.
    class _PatchedFake(FakeAgent):
        calls = 0
        def run(self, req):
            type(self).calls += 1
            if type(self).calls > 1:
                # replan: recover with done
                self._canned_output = json.dumps({
                    "steps": [{"tool": "done", "args": {"answer": "recovered"}}],
                })
            return super().run(req)
    e["planner"].agent = _PatchedFake(
        name="planner", capabilities=set(), canned_output=planner_json,
    )
    ex = MultiStepExecutor(orchestrator=e["orch"], control=e["control"],
                           memory=e["memory"], planner=e["planner"], omni=e["omni"])
    task = ex.run("try-and-recover")
    # Should land in done with the recovered answer
    tools = [h.tool for h in task.history]
    assert "control.click" in tools
    assert task.status == "done"
    assert "recovered" in (task.final_answer or "") or any(
        "recovered" in str(h.output) for h in task.history
    )
    e["memory"].close()


def test_max_steps_cap(tmp_path):
    # Plan of many vision.screenshots, no done — should hit cap
    e = _env(tmp_path, planner_json=json.dumps({
        "steps": [{"tool": "vision.screenshot", "args": {}} for _ in range(30)]
    }))
    ex = MultiStepExecutor(orchestrator=e["orch"], control=e["control"],
                           memory=e["memory"], planner=e["planner"], omni=e["omni"])
    task = ex.run("loop forever")
    assert task.status == "failed"
    assert "Halted" in (task.final_answer or "")
    e["memory"].close()
