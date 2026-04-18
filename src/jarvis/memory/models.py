from __future__ import annotations
from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field
import secrets, string

def _ulid() -> str:
    # Simplified: 26-char sortable-ish id (not true ULID, but fine for v1)
    alphabet = string.ascii_uppercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(26))

Kind = Literal["preference", "fact", "outcome", "note", "skill", "conversation"]

class Fact(BaseModel):
    id: str = Field(default_factory=_ulid)
    text: str
    kind: Kind
    tags: list[str] = Field(default_factory=list)
    source: str | None = None
    vault_path: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class Recall(BaseModel):
    fact: Fact
    score: float = Field(ge=0.0, le=1.0)
    source: Literal["semantic", "bm25", "hybrid"]

class TaskHandle(BaseModel):
    task_id: str
    plan: list[str] = Field(default_factory=list)
    steps_done: list[str] = Field(default_factory=list)
    pending_approval: dict | None = None
    last_error: str | None = None
