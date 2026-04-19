# src/jarvis/hud/bridge.py
from __future__ import annotations
import secrets, string, threading
from typing import Callable, Any
from jarvis.hud.protocol import (
    Event, Hello,
    ApprovalRequestEvt, AskHumanEvt, ModeChangedEvt, SafeModeChangedEvt,
    TaskStartedEvt, TaskEndedEvt, ReplayTailEvt,
    PlanCreatedEvt, StepStartedEvt, StepEndedEvt, ReplanEvt,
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
        executor=None,                  # optional jarvis.executor.MultiStepExecutor
    ):
        self.bus = bus
        self.memory = memory
        self.verifier = verifier
        self.emit = emit
        self.orchestrator = orchestrator
        self.executor = executor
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
        # Run in a background thread so the WS loop stays responsive
        threading.Thread(
            target=self._run_prompt_blocking, args=(text,), daemon=True,
        ).start()

    def _run_prompt_blocking(self, text: str) -> None:
        tid = _task_id()
        self.emit(TaskStartedEvt(task_id=tid, prompt=text))
        try:
            if self.executor is not None:
                self._run_via_executor(text, tid)
            elif self.orchestrator is not None:
                res = self.orchestrator.handle(text, task_id=tid)
                self.emit(TaskEndedEvt(task_id=tid, ok=bool(res.ok), output=res.output or ""))
            else:
                self.emit(TaskEndedEvt(task_id=tid, ok=False,
                                       output="no orchestrator or executor configured"))
        except Exception as e:
            self.emit(TaskEndedEvt(task_id=tid, ok=False, output=str(e)))

    def _run_via_executor(self, text: str, tid: str) -> None:
        """Execute through MultiStepExecutor, streaming every step to the HUD."""
        # Generate the plan first so we can broadcast it
        plan = self.executor.planner.decompose(text)
        self.emit(PlanCreatedEvt(
            task_id=tid, goal=text,
            steps=[{"id": s.id, "tool": s.tool, "rationale": s.rationale}
                   for s in plan.steps],
        ))

        def on_step(step, result):
            # A step just finished; emit end event. We approximate step_started
            # inline (executor doesn't expose begin hook) by emitting it just
            # before end with zero-delay, which in a real UI looks like both
            # events in quick succession.
            idx = self.executor._current_step_index if hasattr(self.executor, "_current_step_index") else 0
            self.emit(StepStartedEvt(
                task_id=tid, step_index=idx,
                step_id=step.id, tool=step.tool,
                args={k: _truncate(v, 200) for k, v in step.args.items()},
                rationale=step.rationale,
            ))
            self.emit(StepEndedEvt(
                task_id=tid, step_index=idx,
                step_id=step.id, tool=step.tool,
                ok=result.ok,
                summary=_summarize_output(result.output)
                    if result.ok else (result.reason or "failed"),
                latency_ms=result.latency_ms,
                reason=result.reason,
            ))

        task = self.executor.run_plan(plan, on_step=on_step)
        self.emit(TaskEndedEvt(
            task_id=tid, ok=(task.status == "done"),
            output=task.final_answer or "",
        ))


def _truncate(v: Any, n: int) -> Any:
    if isinstance(v, str) and len(v) > n:
        return v[:n] + "…"
    if isinstance(v, (bytes, bytearray)):
        return f"<{len(v)} bytes>"
    return v


def _summarize_output(out: Any) -> str:
    """Short human-readable preview of a step's output for the HUD."""
    if out is None:
        return "(none)"
    if isinstance(out, (bytes, bytearray)):
        return f"<{len(out)} bytes>"
    if isinstance(out, str):
        s = out.strip().replace("\n", " ")
        return s[:200] + ("…" if len(s) > 200 else "")
    if isinstance(out, list):
        return f"[{len(out)} items]"
    if isinstance(out, dict):
        if "output" in out and isinstance(out["output"], str):
            s = out["output"].strip().replace("\n", " ")
            return s[:200] + ("…" if len(s) > 200 else "")
        return "{" + ", ".join(f"{k}=…" for k in list(out.keys())[:5]) + "}"
    return str(out)[:200]
