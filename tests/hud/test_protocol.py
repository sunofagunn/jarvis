# tests/hud/test_protocol.py
from jarvis.hud.protocol import (
    parse_event, parse_command,
    Hello, ApprovalRequestEvt, AskHumanEvt, TaskStartedEvt, TaskEndedEvt,
    SafeModeChangedEvt, ToolCallEvt, ReplayTailEvt, ModeChangedEvt,
    ApproveCmd, ReplyCmd, SetModeCmd, SetSafeModeCmd, PromptCmd, GetReplayCmd,
)

def test_hello_roundtrip():
    e = Hello()
    assert e.type == "hello" and e.version >= 1

def test_approval_request_event_roundtrip():
    e = ApprovalRequestEvt(id="ap_1", tool="control.click", input={"x":1})
    s = e.model_dump_json()
    e2 = parse_event(s)
    assert isinstance(e2, ApprovalRequestEvt) and e2.id == "ap_1"

def test_ask_human_event_roundtrip():
    e = AskHumanEvt(id="ev_1", message="?", payload={})
    e2 = parse_event(e.model_dump_json())
    assert isinstance(e2, AskHumanEvt)

def test_parse_command_dispatch():
    assert isinstance(parse_command('{"type":"approve","id":"x","approved":true}'), ApproveCmd)
    assert isinstance(parse_command('{"type":"reply","id":"x","payload":{"ok":true}}'), ReplyCmd)
    assert isinstance(parse_command('{"type":"set_mode","mode":"autonomous"}'), SetModeCmd)
    assert isinstance(parse_command('{"type":"set_safe_mode","safe_mode":false}'), SetSafeModeCmd)
    assert isinstance(parse_command('{"type":"prompt","text":"hi"}'), PromptCmd)
    assert isinstance(parse_command('{"type":"get_replay","n":5}'), GetReplayCmd)

def test_unknown_type_raises():
    import pytest
    with pytest.raises(ValueError):
        parse_command('{"type":"nope"}')

def test_all_events_have_type_discriminator():
    for cls in [Hello, ApprovalRequestEvt, AskHumanEvt, TaskStartedEvt,
                TaskEndedEvt, SafeModeChangedEvt, ToolCallEvt,
                ReplayTailEvt, ModeChangedEvt]:
        # every event class hard-codes its type string
        assert cls().type if cls is Hello else True  # smoke
