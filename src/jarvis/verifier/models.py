from __future__ import annotations
from datetime import datetime, timezone
from typing import Literal, Any
from pydantic import BaseModel, Field
import secrets, string

def _ulid() -> str:
    alphabet = string.ascii_uppercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(26))

def _now() -> datetime:
    return datetime.now(timezone.utc)

ApprovalStatus = Literal["implicit", "approved", "denied", "autonomous", "dry_run"]
PostcheckStatus = Literal["pass", "fail", "error"]
EventKind = Literal["ask_human", "approval", "warning"]

class PostcheckResult(BaseModel):
    passed: bool
    reason: str | None = None

class ToolCall(BaseModel):
    id: str = Field(default_factory=_ulid)
    ts: datetime = Field(default_factory=_now)
    tool: str
    task_id: str | None = None
    input: dict[str, Any]
    output: dict[str, Any]
    ok: bool
    attempts: int
    risky: bool
    approval: ApprovalStatus
    postcheck: PostcheckStatus
    latency_ms: int
    undo_available: bool = False

class ToolResult(BaseModel):
    ok: bool
    output: dict[str, Any] | None = None
    replay_id: str | None = None
    attempts: int = 0
    reason: str | None = None  # "denied", "timeout", "postcheck_failed", "error"

class ApprovalRequest(BaseModel):
    id: str = Field(default_factory=_ulid)
    ts: datetime = Field(default_factory=_now)
    tool: str
    input: dict[str, Any]
    risky: bool

class VerifierEvent(BaseModel):
    id: str = Field(default_factory=_ulid)
    ts: datetime = Field(default_factory=_now)
    kind: EventKind
    message: str
    payload: dict[str, Any]
