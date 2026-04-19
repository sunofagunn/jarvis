# src/jarvis/hud/bridge.py
from __future__ import annotations
import secrets, string
from typing import Callable, Any
from jarvis.hud.protocol import (
    Event, Hello,
    ApprovalRequestEvt, AskHumanEvt, ModeChangedEvt, SafeModeChangedEvt,
    TaskStartedEvt, TaskEndedEvt, ReplayTailEvt,
    parse_command,
    ApproveCmd, ReplyCmd, SetModeCmd, SetSafeModeCmd, PromptCmd, GetReplayCmd,
)
from jarvis.verifier import EscalationBus, VerifierRuntime
from jarvis.verifier.models import VerifierEvent

Emitter = Callable[[Event], None]

def _task_id() -> str:
    alphabet = string.ascii_lowercase + string.digits
    return "t_" + "".join(secrets.choice(alphabet) for _ in range(8))

class HudBridge:
    """Wires EscalationBus/Memory/Orchestrator to a single emit callable + command handler.

    The emit callable is the 'send to client' seam. In server.py it's a per-WS
    queue push; in tests it's a list capture.
    """

    def __init__(
        self, *,
        bus: EscalationBus,
        memory,                         # jarvis.memory.facade.Memory
        verifier: VerifierRuntime,
        emit: Emitter,
        orchestrator=None,              # optional jarvis.orchestrator.Orchestrator
    ):
        self.bus = bus
        self.memory = memory
        self.verifier = verifier
        self.emit = emit
        self.orchestrator = orchestrator
        self._attached = False

    def attach(self) -> None:
        if self._attached:
            return
        self._attached = True
        self.emit(Hello())
        self.bus.subscribe(self._on_bus_event)

    def _on_bus_event(self, ev: VerifierEvent) -> None:
        if ev.kind == "approval":
            self.emit(ApprovalRequestEvt(
                id=ev.id,
                tool=str(ev.payload.get("tool", "")),
                input=dict(ev.payload.get("input") or {}),
            ))
        elif ev.kind == "ask_human":
            self.emit(AskHumanEvt(id=ev.id, message=ev.message, payload=ev.payload))
        # warnings could be surfaced too; skipped in v1

    def handle_command(self, raw: str) -> None:
        cmd = parse_command(raw)
        if isinstance(cmd, ApproveCmd):
            self.bus.resolve_approval(cmd.id, approved=cmd.approved)
        elif isinstance(cmd, ReplyCmd):
            self.bus.reply(cmd.id, cmd.payload)
        elif isinstance(cmd, SetModeCmd):
            self.memory.short.set_kv("mode", cmd.mode)
            self.emit(ModeChangedEvt(mode=cmd.mode))
        elif isinstance(cmd, SetSafeModeCmd):
            self.memory.short.set_kv("safe_mode", "true" if cmd.safe_mode else "false")
            self.emit(SafeModeChangedEvt(safe_mode=cmd.safe_mode))
        elif isinstance(cmd, PromptCmd):
            self._run_prompt(cmd.text)
        elif isinstance(cmd, GetReplayCmd):
            rows = [r.model_dump(mode="json") for r in self.verifier.replay.recent(cmd.n)]
            self.emit(ReplayTailEvt(rows=rows))

    def _run_prompt(self, text: str) -> None:
        if self.orchestrator is None:
            return
        tid = _task_id()
        self.emit(TaskStartedEvt(task_id=tid, prompt=text))
        try:
            res = self.orchestrator.handle(text, task_id=tid)
            self.emit(TaskEndedEvt(task_id=tid, ok=bool(res.ok), output=res.output or ""))
        except Exception as e:
            self.emit(TaskEndedEvt(task_id=tid, ok=False, output=str(e)))
