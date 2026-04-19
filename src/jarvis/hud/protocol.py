# src/jarvis/hud/protocol.py
from __future__ import annotations
import json
from typing import Any, Literal, Union
from pydantic import BaseModel, Field, TypeAdapter

# ============ events: server → client ============

class Hello(BaseModel):
    type: Literal["hello"] = "hello"
    version: int = 1

class TaskStartedEvt(BaseModel):
    type: Literal["task_started"] = "task_started"
    task_id: str = ""
    prompt: str = ""

class TaskEndedEvt(BaseModel):
    type: Literal["task_ended"] = "task_ended"
    task_id: str = ""
    ok: bool = True
    output: str = ""

class ToolCallEvt(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    name: str = ""
    input: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    attempts: int = 1

class ApprovalRequestEvt(BaseModel):
    type: Literal["approval_request"] = "approval_request"
    id: str = ""
    tool: str = ""
    input: dict[str, Any] = Field(default_factory=dict)

class AskHumanEvt(BaseModel):
    type: Literal["ask_human"] = "ask_human"
    id: str = ""
    message: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)

class ModeChangedEvt(BaseModel):
    type: Literal["mode_changed"] = "mode_changed"
    mode: str = "confirm-everything"

class SafeModeChangedEvt(BaseModel):
    type: Literal["safe_mode_changed"] = "safe_mode_changed"
    safe_mode: bool = True

class ReplayTailEvt(BaseModel):
    type: Literal["replay_tail"] = "replay_tail"
    rows: list[dict[str, Any]] = Field(default_factory=list)

Event = Union[
    Hello, TaskStartedEvt, TaskEndedEvt, ToolCallEvt, ApprovalRequestEvt,
    AskHumanEvt, ModeChangedEvt, SafeModeChangedEvt, ReplayTailEvt,
]
_event_adapter = TypeAdapter(Event)

def parse_event(raw: str) -> Event:
    return _event_adapter.validate_json(raw)

# ============ commands: client → server ============

class ApproveCmd(BaseModel):
    type: Literal["approve"] = "approve"
    id: str
    approved: bool

class ReplyCmd(BaseModel):
    type: Literal["reply"] = "reply"
    id: str
    payload: dict[str, Any]

class SetModeCmd(BaseModel):
    type: Literal["set_mode"] = "set_mode"
    mode: Literal["autonomous", "confirm-everything"]

class SetSafeModeCmd(BaseModel):
    type: Literal["set_safe_mode"] = "set_safe_mode"
    safe_mode: bool

class PromptCmd(BaseModel):
    type: Literal["prompt"] = "prompt"
    text: str

class GetReplayCmd(BaseModel):
    type: Literal["get_replay"] = "get_replay"
    n: int = 5

Command = Union[ApproveCmd, ReplyCmd, SetModeCmd, SetSafeModeCmd, PromptCmd, GetReplayCmd]
_cmd_adapter = TypeAdapter(Command)

def parse_command(raw: str) -> Command:
    try:
        return _cmd_adapter.validate_json(raw)
    except Exception as e:
        try:
            obj = json.loads(raw)
        except Exception:
            raise ValueError(f"invalid json: {e}") from e
        raise ValueError(f"unknown or invalid command: {obj.get('type')}") from e
