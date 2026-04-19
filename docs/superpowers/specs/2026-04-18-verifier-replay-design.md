# Verifier + Replay Log — Design Spec

**Date:** 2026-04-18
**Parent:** `2026-04-18-jarvis-master-architecture.md`
**Status:** Draft for user review

## 1. Purpose

Provide the safety net every later subsystem plugs into: wrap every tool call in a `retry → self-verify → escalate` contract, persist an append-only replay log of every call with inputs/outputs/postcheck results, and route unresolved `ask_human` events to the HUD first and the user's iPhone second when AFK.

This is the backbone that turns "Jarvis will hallucinate" from a footgun into a logged, recoverable event.

## 2. Non-goals

- Time-travel debugging (replay log supports it, we won't build a UI in v1).
- Cryptographic audit trails (append-only file suffices; single-user machine).
- Network queue / durability guarantees for ntfy.sh (best-effort notification; HUD is the primary channel).

## 3. Components

```
┌─ Tool callsite ────────────────────────────────────────────────────────┐
│                                                                         │
│  @verified(name="desktop.click", risky=True, postcheck=confirm_click)   │
│  def click(x, y): ...                                                   │
│                                                                         │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                    ┌────────────▼─────────────┐
                    │  Verifier runtime         │
                    │  1. execute               │
                    │  2. run postcheck         │
                    │  3. retry once on fail    │
                    │  4. emit ask_human event  │
                    └─────┬────────────┬────────┘
                          │            │
                ┌─────────▼──┐  ┌──────▼─────────┐
                │ Replay log │  │ Escalation bus │
                │  JSONL     │  │  HUD (primary) │
                │  per day   │  │  ntfy (fallback│
                │            │  │  if AFK > 60s) │
                └────────────┘  └────────────────┘
```

Four modules under `jarvis.verifier`:

| Module | Responsibility |
|---|---|
| `contract.py` | `@verified` decorator, `ToolResult`, `PostcheckResult`, approval-mode lookup |
| `replay.py` | Append-only JSONL writer, reader, `undo_last` query |
| `escalation.py` | HUD event bus (in-proc) + ntfy.sh client with reply-roundtrip |
| `presence.py` | User-presence detection (keyboard/mouse idle via macOS APIs) |

Plus one Pydantic model module `models.py` reusing `TaskHandle` from memory + adding `ToolCall`, `ApprovalRequest`, `VerifierEvent`.

## 4. The `@verified` contract

```python
from jarvis.verifier import verified

@verified(
    name="desktop.click",
    risky=True,                          # => approval gate in confirm-everything mode
    postcheck=lambda inp, out: out.get("clicked") is True,
    max_retries=1,
)
def click(x: int, y: int) -> dict:
    ...
```

Execution flow the decorator runs:

1. Check global mode (`autonomous` | `confirm-everything`) from `Memory.short.get_kv("mode")` (default `confirm-everything` on first boot).
2. If `risky` AND mode is `confirm-everything`, emit `ApprovalRequest` to escalation bus and block until approved/denied.
3. Execute the wrapped function.
4. Run `postcheck(input, output) -> PostcheckResult`. Default postcheck: return True if no exception + truthy output.
5. If postcheck fails and `retries_remaining > 0`, retry once with identical args.
6. If still failing, emit `VerifierEvent(kind="ask_human", ...)` and block until human responds.
7. Append `ToolCall` row to today's replay JSONL in all cases (success, retry, escalation, denial).
8. Return `ToolResult(ok, output, replay_id, attempts)`.

All blocking waits use a `threading.Event` with a configurable timeout (default: 5 min). Timeout → emit `ToolResult(ok=False, reason="timeout")` and log.

## 5. Replay log

Append-only JSONL at `~/.jarvis/replay/YYYY-MM-DD.jsonl`. One line per `ToolCall`:

```json
{"id":"01J...","ts":"2026-04-18T17:30:21.123Z","tool":"desktop.click","task_id":"t_42","input":{"x":100,"y":200},"output":{"clicked":true},"ok":true,"attempts":1,"risky":true,"approval":"implicit","postcheck":"pass","latency_ms":87}
```

- **Rotation:** new file per UTC day. No size cap in v1.
- **Queries:** `ReplayLog.recent(n)`, `ReplayLog.by_task(task_id)`, `ReplayLog.undo_last()` — returns the last `ok=True` call that declares an `undo` handler.
- **Undo handlers:** a tool registers an undo via `@verified(..., undo=undo_fn)`. `undo_last()` executes the undo inside the same verifier wrapper (so the undo itself is logged and postchecked). Tools without an undo fn can't be undone — that's reported honestly.

## 6. Escalation

Two channels, in order:

1. **HUD event bus** — in-process `queue.Queue`. HUD subsystem subscribes via `EscalationBus.subscribe()`. First try.
2. **ntfy.sh** — if HUD doesn't `acknowledge()` within `presence.idle_seconds > 60`, publish to `https://ntfy.sh/jarvis-<random>` (self-hosted URL configurable via `~/.jarvis/config.yaml`). The notification carries the `event.id`; a reply comes back via long-poll on the same topic. Timeouts per §4.

`ApprovalRequest` and `ask_human` use the same bus — just different `kind` tags.

## 7. Presence detection

Simple on macOS: `CGEventSourceSecondsSinceLastEventType` via PyObjC reports seconds since last keyboard/mouse event system-wide. Polled every 5 s by a background thread. Exposed as `Presence.is_afk(threshold=60) -> bool`.

Fallback when PyObjC unavailable: treat user as present (conservative — prefers HUD over phone spam).

## 8. Isolation & testability

- `ReplayLog` takes a path; tests use `tmp_path`.
- `EscalationBus` is in-process; tests subscribe and assert events.
- `NtfyClient` has an `httpx.MockTransport` seam for tests.
- `Presence` has an `is_afk_override` field for tests.
- `@verified` takes an injectable `runtime: VerifierRuntime` parameter; tests pass a hand-built runtime with stubbed bus/log/presence. The module-level default runtime is built lazily from config.

## 9. Failure modes

- **Replay file write fails** (disk full) → log to stderr, execute the tool anyway. Safety always wins over observability.
- **ntfy.sh unreachable** → retry 3× with backoff; if still down, surface a visible HUD warning and leave the event in the bus for when HUD comes back.
- **Postcheck raises** → treat as postcheck failure, retry once.
- **Undo handler raises** → log as failed-undo; don't loop.

## 10. Acceptance criteria

- A `@verified` function whose postcheck returns False retries exactly once, then emits one `ask_human` event.
- In autonomous mode with a succeeding postcheck: no approval prompt, one replay row, `attempts=1`.
- In confirm-everything mode with `risky=True`: exactly one `ApprovalRequest` event, no execution before approval, denial → `ToolResult(ok=False, reason="denied")`.
- `ReplayLog.undo_last()` runs the registered undo and writes its own replay row.
- With `is_afk_override=True` and no HUD ack in 100 ms (test-tuned timeouts), ntfy.sh mock receives exactly one POST.
- 100 sequential `@verified` calls on a no-op function complete under 1 s cold (decorator overhead budget).

## 11. Resolved decisions (inherited from master arch)

- Global mode toggle (`autonomous | confirm-everything`), default `confirm-everything`.
- ntfy.sh self-hosted; topic configurable.
- Postcheck is synchronous in v1 (async comes when control plane needs it).
- Approval timeout defaults to 5 min; denial ≠ failure (reason="denied", don't retry).
- Retry count: 1 retry (so max 2 attempts). Subsystems can override via `@verified(max_retries=N)`.
