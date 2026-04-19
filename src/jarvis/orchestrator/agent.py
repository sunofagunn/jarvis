# src/jarvis/orchestrator/agent.py
from __future__ import annotations
import time
from typing import Protocol, runtime_checkable
from pydantic import BaseModel, Field
from jarvis.memory.models import Recall

class SkillMeta(BaseModel):
    name: str
    description: str
    triggers: list[str] = Field(default_factory=list)
    compatible_backends: list[str] | None = None
    body: str = ""
    path: str | None = None

class AgentRequest(BaseModel):
    task: str
    context: list[Recall]
    skills: list[SkillMeta] = Field(default_factory=list)
    task_id: str
    max_tokens: int = 4096

class AgentResult(BaseModel):
    ok: bool
    output: str = ""
    used_tools: list[str] = Field(default_factory=list)
    latency_ms: int = 0
    reason: str | None = None

@runtime_checkable
class Agent(Protocol):
    name: str
    capabilities: frozenset[str]
    def run(self, req: AgentRequest) -> AgentResult: ...

class FakeAgent:
    """Test double. Records incoming requests, returns canned output."""
    def __init__(self, *, name: str, capabilities: set[str], canned_output: str = "ok",
                 canned_ok: bool = True, canned_reason: str | None = None):
        self.name = name
        self.capabilities = frozenset(capabilities)
        self._canned_output = canned_output
        self._canned_ok = canned_ok
        self._canned_reason = canned_reason
        self.received: list[AgentRequest] = []

    def run(self, req: AgentRequest) -> AgentResult:
        t0 = time.perf_counter()
        self.received.append(req)
        return AgentResult(
            ok=self._canned_ok,
            output=self._canned_output if self._canned_ok else "",
            reason=self._canned_reason,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
