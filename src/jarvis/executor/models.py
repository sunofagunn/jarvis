"""Types for the multi-step agentic executor."""
from __future__ import annotations
from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, Field
import secrets, string


def _ulid() -> str:
    alphabet = string.ascii_uppercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(26))


def _now() -> datetime:
    return datetime.now(timezone.utc)


# Tool identifiers the planner can use. Kept explicit so the planner's prompt
# can list them. Adding a new tool = one line here + one dispatcher branch.
Tool = Literal[
    "vision.screenshot",   # capture screen → bytes  (no args)
    "vision.detect",       # OmniParser on last screenshot → list of elements
    "control.click",       # click(target|xy)
    "control.type",        # type_text(text, into?)
    "control.press",       # press(keys)
    "control.open_app",    # open_app(name)
    "control.focus",       # focus_window(app, title_substr?)
    "control.applescript", # run_script(script)
    "control.browser",     # browser_do(BrowserCommand)
    "agent.hermes",        # hermes answers prompt
    "agent.claude_code",   # Claude Code answers prompt
    "agent.codex",         # Codex answers prompt
    "agent.grok",          # Grok answers prompt
    "agent.local_hermes",  # local MLX
    "memory.recall",       # recall(query, k)
    "memory.remember",     # remember(text, kind)
    "done",                # terminate successfully
]


class Step(BaseModel):
    """One step in a plan."""
    id: str = Field(default_factory=_ulid)
    tool: Tool
    args: dict[str, Any] = Field(default_factory=dict)
    # References to prior step outputs — resolved at dispatch time.
    # Example: {"target_from_step": "01J..."} means "use step 01J...'s output as target"
    refs: dict[str, str] = Field(default_factory=dict)
    rationale: str = ""


class StepResult(BaseModel):
    step_id: str
    tool: str
    ok: bool
    output: Any = None
    reason: str | None = None
    latency_ms: int = 0
    ts: datetime = Field(default_factory=_now)


class Plan(BaseModel):
    id: str = Field(default_factory=_ulid)
    goal: str
    steps: list[Step] = Field(default_factory=list)
    notes: str = ""


class Task(BaseModel):
    id: str = Field(default_factory=_ulid)
    goal: str
    plan: Plan
    history: list[StepResult] = Field(default_factory=list)
    status: Literal["pending", "running", "done", "failed", "paused"] = "pending"
    max_steps: int = 20
    max_replans: int = 3
    started_at: datetime = Field(default_factory=_now)
    finished_at: datetime | None = None
    final_answer: str | None = None
