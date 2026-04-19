# src/jarvis/verifier/contract.py
from __future__ import annotations
import functools, time
from dataclasses import dataclass, field
from typing import Callable, Any
from jarvis.verifier.escalation import EscalationBus
from jarvis.verifier.models import (
    ApprovalRequest, PostcheckResult, ToolCall, ToolResult, VerifierEvent,
)
from jarvis.verifier.presence import Presence
from jarvis.verifier.replay import ReplayLog

Postcheck = Callable[[dict, dict], bool | PostcheckResult]
UndoFn = Callable[[dict, dict], dict]

@dataclass
class VerifierRuntime:
    replay: ReplayLog
    bus: EscalationBus
    presence: Presence
    mode_provider: Callable[[], str] = field(default=lambda: "confirm-everything")
    approval_timeout: float = 300.0
    ask_human_timeout: float = 300.0
    afk_threshold: float = 60.0

def _run_postcheck(pc: Postcheck, inp: dict, out: dict) -> PostcheckResult:
    try:
        r = pc(inp, out)
    except Exception as e:
        return PostcheckResult(passed=False, reason=f"postcheck raised: {e}")
    if isinstance(r, PostcheckResult):
        return r
    return PostcheckResult(passed=bool(r))

def verified(
    *,
    name: str,
    runtime: VerifierRuntime,
    postcheck: Postcheck | None = None,
    risky: bool = False,
    max_retries: int = 1,
    undo: UndoFn | None = None,
    approval_timeout: float | None = None,
    ask_human_timeout: float | None = None,
):
    pc = postcheck or (lambda i, o: True)
    ato = approval_timeout if approval_timeout is not None else runtime.approval_timeout
    hto = ask_human_timeout if ask_human_timeout is not None else runtime.ask_human_timeout

    def decorator(fn: Callable[..., dict]):
        @functools.wraps(fn)
        def wrapper(*args, task_id: str | None = None, **kwargs) -> ToolResult:
            mode = runtime.mode_provider()
            input_snapshot = {"args": list(args), "kwargs": dict(kwargs)}
            approval: str = "autonomous" if mode == "autonomous" else "implicit"

            if risky and mode == "confirm-everything":
                req = ApprovalRequest(tool=name, input=input_snapshot, risky=True)
                ok = runtime.bus.wait_for_approval(req, timeout=ato)
                if not ok:
                    call = ToolCall(
                        tool=name, task_id=task_id, input=input_snapshot,
                        output={}, ok=False, attempts=0, risky=risky,
                        approval="denied", postcheck="fail", latency_ms=0,
                        undo_available=False,
                    )
                    runtime.replay.append(call)
                    return ToolResult(ok=False, replay_id=call.id, attempts=0, reason="denied")
                approval = "approved"

            attempts = 0
            last_output: dict = {}
            postcheck_status = "fail"
            t0 = time.perf_counter()
            while attempts <= max_retries:
                attempts += 1
                try:
                    out = fn(*args, **kwargs)
                    if not isinstance(out, dict):
                        out = {"value": out}
                    last_output = out
                    pr = _run_postcheck(pc, input_snapshot, out)
                    postcheck_status = "pass" if pr.passed else "fail"
                    if pr.passed:
                        latency_ms = int((time.perf_counter() - t0) * 1000)
                        call = ToolCall(
                            tool=name, task_id=task_id, input=input_snapshot,
                            output=out, ok=True, attempts=attempts, risky=risky,
                            approval=approval, postcheck="pass", latency_ms=latency_ms,
                            undo_available=undo is not None,
                        )
                        runtime.replay.append(call)
                        return ToolResult(ok=True, output=out, replay_id=call.id, attempts=attempts)
                except Exception as e:
                    last_output = {"error": str(e)}
                    postcheck_status = "error"

            # out of retries; ask human
            event = VerifierEvent(
                kind="ask_human",
                message=f"{name} failed after {attempts} attempts",
                payload={"input": input_snapshot, "last_output": last_output},
            )
            runtime.bus.publish(event)
            # if AFK, also kick ntfy (caller wires an NtfyClient via bus subscriber)
            reply = runtime.bus.wait_for_reply(event.id, timeout=hto)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            call = ToolCall(
                tool=name, task_id=task_id, input=input_snapshot,
                output=last_output, ok=bool(reply and reply.get("ok")),
                attempts=attempts, risky=risky, approval=approval,
                postcheck=postcheck_status, latency_ms=latency_ms,
                undo_available=undo is not None,
            )
            runtime.replay.append(call)
            if reply is None:
                return ToolResult(ok=False, output=last_output, replay_id=call.id,
                                  attempts=attempts, reason="timeout")
            if reply.get("ok"):
                return ToolResult(ok=True, output=last_output, replay_id=call.id, attempts=attempts)
            return ToolResult(ok=False, output=last_output, replay_id=call.id,
                              attempts=attempts, reason="postcheck_failed")
        wrapper.__verified_undo__ = undo  # type: ignore[attr-defined]
        return wrapper
    return decorator
