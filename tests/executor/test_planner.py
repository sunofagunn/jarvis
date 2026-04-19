import json
from jarvis.executor.planner import Planner, _extract_json, _validate_plan
from jarvis.executor.models import Plan
from jarvis.orchestrator.agent import AgentRequest, AgentResult, FakeAgent


def _agent_returning(text: str) -> FakeAgent:
    """FakeAgent whose canned output is `text` — for exercising the parser."""
    a = FakeAgent(name="planner", capabilities=set(), canned_output=text)
    return a


def test_extract_json_plain():
    js = '{"steps":[{"tool":"done","args":{}}]}'
    assert _extract_json(js) == js

def test_extract_json_with_code_fence():
    wrapped = '```json\n{"steps":[{"tool":"done","args":{}}]}\n```'
    out = _extract_json(wrapped)
    assert out and out.strip().startswith("{")

def test_extract_json_with_prose_around():
    raw = "Here is the plan:\n{\"steps\":[{\"tool\":\"done\",\"args\":{}}]} enjoy!"
    out = _extract_json(raw)
    assert out == '{"steps":[{"tool":"done","args":{}}]}'

def test_validate_plan_rejects_bad_tool():
    p = _validate_plan({"steps":[{"tool":"not_a_tool","args":{}}]})
    assert p is None

def test_validate_plan_accepts_minimal():
    p = _validate_plan({"steps":[{"tool":"done","args":{"answer":"hi"}}]})
    assert isinstance(p, Plan) and len(p.steps) == 1 and p.steps[0].tool == "done"

def test_planner_happy_path():
    llm_out = json.dumps({
        "steps": [
            {"tool": "vision.screenshot", "args": {}, "rationale": "see screen"},
            {"tool": "vision.detect", "args": {}, "rationale": "find elements"},
            {"tool": "agent.grok", "args": {"prompt": "describe scene"},
             "rationale": "describe it"},
            {"tool": "done", "args": {"answer": "described"}, "rationale": "end"},
        ]
    })
    p = Planner(_agent_returning(llm_out)).decompose("describe my screen")
    assert p.goal == "describe my screen"
    assert len(p.steps) == 4
    assert p.steps[-1].tool == "done"

def test_planner_adds_terminal_done_if_missing():
    llm_out = json.dumps({
        "steps": [{"tool": "agent.hermes", "args": {"prompt": "hi"},
                   "rationale": "answer"}],
    })
    p = Planner(_agent_returning(llm_out)).decompose("hi")
    assert p.steps[-1].tool == "done"

def test_planner_fallback_on_bad_json():
    p = Planner(_agent_returning("this is not json at all")).decompose("hello")
    assert p.goal == "hello"
    # fallback shape: agent.hermes then done
    assert p.steps[0].tool == "agent.hermes"
    assert p.steps[-1].tool == "done"
    assert "fallback" in p.notes

def test_planner_fallback_on_agent_failure():
    bad = FakeAgent(name="x", capabilities=set(), canned_ok=False, canned_reason="bad")
    p = Planner(bad).decompose("hi")
    assert "fallback" in p.notes
