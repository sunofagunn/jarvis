from jarvis.verifier.models import (
    ToolCall, ToolResult, PostcheckResult, VerifierEvent, ApprovalRequest,
)

def test_tool_call_roundtrip_json():
    c = ToolCall(tool="x", task_id="t", input={}, output={}, ok=True,
                 attempts=1, risky=False, approval="implicit",
                 postcheck="pass", latency_ms=5)
    s = c.model_dump_json()
    c2 = ToolCall.model_validate_json(s)
    assert c2.tool == "x"

def test_postcheck_result_reasons():
    r = PostcheckResult(passed=False, reason="button not found")
    assert r.passed is False and r.reason

def test_tool_result_defaults():
    t = ToolResult(ok=True, output={"x": 1}, replay_id="01J", attempts=1)
    assert t.reason is None

def test_verifier_event_kinds():
    for kind in ("ask_human", "approval", "warning"):
        e = VerifierEvent(kind=kind, message="hi", payload={})
        assert e.kind == kind

def test_approval_request_has_id():
    a = ApprovalRequest(tool="x", input={}, risky=True)
    assert a.id
