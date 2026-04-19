# Verifier + Replay Log Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the retry-verify-escalate safety net (decorator + replay log + escalation bus + presence detection) that every future subsystem plugs into.

**Architecture:** Pure-Python package `jarvis.verifier` with four modules (`contract`, `replay`, `escalation`, `presence`) plus typed models. No servers; JSONL on disk; ntfy.sh via HTTP.

**Tech Stack:** Python 3.11, `pydantic`, `httpx`, `pyobjc-framework-Quartz` (optional, macOS presence), `pytest`. Reuses `jarvis.memory` for the `mode` kv flag.

---

## File Structure

```
src/jarvis/verifier/__init__.py       # re-exports verified, ReplayLog, EscalationBus
src/jarvis/verifier/models.py         # ToolCall, ToolResult, PostcheckResult, VerifierEvent, ApprovalRequest
src/jarvis/verifier/replay.py         # append-only JSONL, recent/by_task/undo_last
src/jarvis/verifier/escalation.py     # in-proc Queue bus + ntfy.sh client
src/jarvis/verifier/presence.py       # macOS idle detection + override
src/jarvis/verifier/contract.py       # @verified decorator + VerifierRuntime
tests/verifier/__init__.py            # empty
tests/verifier/test_models.py
tests/verifier/test_replay.py
tests/verifier/test_escalation.py
tests/verifier/test_presence.py
tests/verifier/test_contract.py
tests/verifier/test_acceptance.py
```

---

## Task 1: Models

**Files:**
- Create: `src/jarvis/verifier/__init__.py` (empty for now; will re-export at end)
- Create: `src/jarvis/verifier/models.py`
- Create: `tests/verifier/__init__.py` (empty)
- Create: `tests/verifier/test_models.py`

- [ ] **Step 1: Write test**

```python
# tests/verifier/test_models.py
from jarvis.verifier.models import (
    ToolCall, ToolResult, PostcheckResult, VerifierEvent, ApprovalRequest,
)

def test_tool_call_roundtrip_json():
    c = ToolCall(tool="x", task_id="t", input={}, output={}, ok=True,
                 attempts=1, risky=False, approval="implicit",
                 postcheck="pass", latency_ms=5)
    s = c.model_dump_json()
    c2 = ToolCall.model_validate_json(s)
    assert c2.tool == "x"

def test_postcheck_result_reasons():
    r = PostcheckResult(passed=False, reason="button not found")
    assert r.passed is False and r.reason

def test_tool_result_defaults():
    t = ToolResult(ok=True, output={"x": 1}, replay_id="01J", attempts=1)
    assert t.reason is None

def test_verifier_event_kinds():
    for kind in ("ask_human", "approval", "warning"):
        e = VerifierEvent(kind=kind, message="hi", payload={})
        assert e.kind == kind

def test_approval_request_has_id():
    a = ApprovalRequest(tool="x", input={}, risky=True)
    assert a.id
```

- [ ] **Step 2: Run — expect ImportError.**

Run: `pytest tests/verifier/test_models.py -v`

- [ ] **Step 3: Write models.py**

```python
# src/jarvis/verifier/models.py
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

ApprovalStatus = Literal["implicit", "approved", "denied", "autonomous"]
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
```

- [ ] **Step 4: Run — expect 5 passed.**

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/verifier/ tests/verifier/
git commit -m "feat(verifier): pydantic models"
```

---

## Task 2: Replay log

**Files:**
- Create: `src/jarvis/verifier/replay.py`
- Create: `tests/verifier/test_replay.py`

- [ ] **Step 1: Test**

```python
# tests/verifier/test_replay.py
from datetime import datetime, timezone
from jarvis.verifier.replay import ReplayLog
from jarvis.verifier.models import ToolCall

def _mk(tool, task, ok=True, undo=False):
    return ToolCall(tool=tool, task_id=task, input={}, output={"x":1},
                    ok=ok, attempts=1, risky=False, approval="implicit",
                    postcheck="pass", latency_ms=1, undo_available=undo)

def test_append_and_recent(tmp_path):
    log = ReplayLog(tmp_path / "replay")
    log.append(_mk("a", "t1"))
    log.append(_mk("b", "t1"))
    rows = log.recent(n=10)
    assert [r.tool for r in rows] == ["b", "a"]

def test_by_task(tmp_path):
    log = ReplayLog(tmp_path / "replay")
    log.append(_mk("a", "t1"))
    log.append(_mk("b", "t2"))
    assert [r.tool for r in log.by_task("t1")] == ["a"]

def test_file_rotates_per_day(tmp_path):
    log = ReplayLog(tmp_path / "replay")
    log.append(_mk("a", "t1"))
    # simulate day rollover by writing with an overridden ts
    late = _mk("b", "t1")
    late.ts = datetime(2099, 1, 1, tzinfo=timezone.utc)
    log.append(late)
    files = sorted((tmp_path / "replay").glob("*.jsonl"))
    assert len(files) == 2

def test_undo_last_picks_undoable_ok_row(tmp_path):
    log = ReplayLog(tmp_path / "replay")
    log.append(_mk("a", "t1", ok=True, undo=False))
    log.append(_mk("b", "t1", ok=True, undo=True))
    log.append(_mk("c", "t1", ok=False, undo=True))
    row = log.undo_last()
    assert row and row.tool == "b"

def test_undo_last_returns_none_when_nothing(tmp_path):
    log = ReplayLog(tmp_path / "replay")
    log.append(_mk("a", "t1", ok=True, undo=False))
    assert log.undo_last() is None
```

- [ ] **Step 2: Run — expect ImportError.**

- [ ] **Step 3: Write replay.py**

```python
# src/jarvis/verifier/replay.py
from __future__ import annotations
from pathlib import Path
from typing import Iterable
from jarvis.verifier.models import ToolCall

class ReplayLog:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path_for(self, call: ToolCall) -> Path:
        return self.root / f"{call.ts.strftime('%Y-%m-%d')}.jsonl"

    def append(self, call: ToolCall) -> None:
        p = self._path_for(call)
        try:
            with p.open("a", encoding="utf-8") as f:
                f.write(call.model_dump_json() + "\n")
        except OSError as e:
            import sys
            print(f"[replay] write failed: {e}", file=sys.stderr)

    def _iter_all(self) -> Iterable[ToolCall]:
        for path in sorted(self.root.glob("*.jsonl"), reverse=True):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in reversed(lines):
                if not line.strip():
                    continue
                try:
                    yield ToolCall.model_validate_json(line)
                except Exception:
                    continue

    def recent(self, n: int = 50) -> list[ToolCall]:
        out: list[ToolCall] = []
        for c in self._iter_all():
            out.append(c)
            if len(out) >= n:
                break
        return out

    def by_task(self, task_id: str, n: int = 50) -> list[ToolCall]:
        out: list[ToolCall] = []
        for c in self._iter_all():
            if c.task_id == task_id:
                out.append(c)
            if len(out) >= n:
                break
        return out

    def undo_last(self) -> ToolCall | None:
        for c in self._iter_all():
            if c.ok and c.undo_available:
                return c
        return None
```

- [ ] **Step 4: Run — expect 5 passed.**

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/verifier/replay.py tests/verifier/test_replay.py
git commit -m "feat(verifier): append-only replay log (JSONL per day)"
```

---

## Task 3: Escalation bus + ntfy client

**Files:**
- Create: `src/jarvis/verifier/escalation.py`
- Create: `tests/verifier/test_escalation.py`

- [ ] **Step 1: Test**

```python
# tests/verifier/test_escalation.py
import threading, time
import httpx
from jarvis.verifier.escalation import EscalationBus, NtfyClient
from jarvis.verifier.models import VerifierEvent, ApprovalRequest

def test_bus_publish_subscribe_roundtrip():
    bus = EscalationBus()
    got = []
    bus.subscribe(got.append)
    bus.publish(VerifierEvent(kind="warning", message="hi", payload={}))
    time.sleep(0.05)
    assert len(got) == 1 and got[0].message == "hi"

def test_bus_awaits_reply():
    bus = EscalationBus()
    ev = VerifierEvent(kind="ask_human", message="?", payload={})
    def respond():
        time.sleep(0.05)
        bus.reply(ev.id, {"answer": "yes"})
    threading.Thread(target=respond).start()
    reply = bus.wait_for_reply(ev.id, timeout=1.0)
    assert reply == {"answer": "yes"}

def test_bus_reply_timeout_returns_none():
    bus = EscalationBus()
    ev = VerifierEvent(kind="ask_human", message="?", payload={})
    reply = bus.wait_for_reply(ev.id, timeout=0.1)
    assert reply is None

def test_approval_publish_and_resolve():
    bus = EscalationBus()
    req = ApprovalRequest(tool="x", input={}, risky=True)
    def approver():
        time.sleep(0.05)
        bus.resolve_approval(req.id, approved=True)
    threading.Thread(target=approver).start()
    ok = bus.wait_for_approval(req, timeout=1.0)
    assert ok is True

def test_ntfy_post_uses_topic():
    calls = []
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((str(request.url), request.content.decode()))
        return httpx.Response(200)
    transport = httpx.MockTransport(handler)
    client = NtfyClient(base_url="https://ntfy.example", topic="jarvis-test",
                        transport=transport)
    client.post("hello", title="t")
    assert calls and "jarvis-test" in calls[0][0] and "hello" in calls[0][1]
```

- [ ] **Step 2: Run — expect ImportError.**

- [ ] **Step 3: Write escalation.py**

```python
# src/jarvis/verifier/escalation.py
from __future__ import annotations
import threading
from typing import Callable
import httpx
from jarvis.verifier.models import VerifierEvent, ApprovalRequest

Subscriber = Callable[[VerifierEvent], None]

class EscalationBus:
    def __init__(self):
        self._subs: list[Subscriber] = []
        self._lock = threading.Lock()
        self._replies: dict[str, dict] = {}
        self._reply_events: dict[str, threading.Event] = {}
        self._approvals: dict[str, bool] = {}
        self._approval_events: dict[str, threading.Event] = {}

    def subscribe(self, fn: Subscriber) -> None:
        with self._lock:
            self._subs.append(fn)

    def publish(self, event: VerifierEvent) -> None:
        with self._lock:
            subs = list(self._subs)
        for s in subs:
            try:
                s(event)
            except Exception:
                pass

    # ask_human replies
    def wait_for_reply(self, event_id: str, timeout: float) -> dict | None:
        ev = self._reply_events.setdefault(event_id, threading.Event())
        if ev.wait(timeout):
            return self._replies.pop(event_id, None)
        return None

    def reply(self, event_id: str, payload: dict) -> None:
        self._replies[event_id] = payload
        self._reply_events.setdefault(event_id, threading.Event()).set()

    # approvals
    def publish_approval(self, req: ApprovalRequest) -> None:
        self.publish(VerifierEvent(
            id=req.id, kind="approval",
            message=f"approve {req.tool}?", payload=req.model_dump(mode="json"),
        ))

    def wait_for_approval(self, req: ApprovalRequest, timeout: float) -> bool:
        ev = self._approval_events.setdefault(req.id, threading.Event())
        self.publish_approval(req)
        if ev.wait(timeout):
            return self._approvals.pop(req.id, False)
        return False

    def resolve_approval(self, request_id: str, approved: bool) -> None:
        self._approvals[request_id] = approved
        self._approval_events.setdefault(request_id, threading.Event()).set()


class NtfyClient:
    def __init__(self, base_url: str, topic: str, *, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.topic = topic
        self._client = httpx.Client(base_url=self.base_url, transport=transport, timeout=5.0)

    def post(self, body: str, *, title: str = "Jarvis") -> None:
        url = f"{self.base_url}/{self.topic}"
        self._client.post(url, content=body.encode(), headers={"Title": title})

    def close(self) -> None:
        self._client.close()
```

- [ ] **Step 4: Run — expect 5 passed.**

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/verifier/escalation.py tests/verifier/test_escalation.py
git commit -m "feat(verifier): in-proc escalation bus + ntfy client"
```

---

## Task 4: Presence

**Files:**
- Create: `src/jarvis/verifier/presence.py`
- Create: `tests/verifier/test_presence.py`

- [ ] **Step 1: Test**

```python
# tests/verifier/test_presence.py
from jarvis.verifier.presence import Presence

def test_override_afk():
    p = Presence(is_afk_override=True)
    assert p.is_afk(threshold=60) is True
    p = Presence(is_afk_override=False)
    assert p.is_afk(threshold=60) is False

def test_when_quartz_unavailable_default_present(monkeypatch):
    p = Presence(_quartz_available=False)
    assert p.is_afk(threshold=60) is False
```

- [ ] **Step 2: Run — expect ImportError.**

- [ ] **Step 3: Write presence.py**

```python
# src/jarvis/verifier/presence.py
from __future__ import annotations

def _try_import_quartz() -> bool:
    try:
        import Quartz  # noqa: F401
        return True
    except Exception:
        return False

class Presence:
    def __init__(
        self,
        *,
        is_afk_override: bool | None = None,
        _quartz_available: bool | None = None,
    ):
        self.is_afk_override = is_afk_override
        self._quartz = _try_import_quartz() if _quartz_available is None else _quartz_available

    def idle_seconds(self) -> float:
        if not self._quartz:
            return 0.0
        import Quartz
        # CGEventSourceSecondsSinceLastEventType with kCGAnyInputEventType
        return float(Quartz.CGEventSourceSecondsSinceLastEventType(
            Quartz.kCGEventSourceStateHIDSystemState,
            Quartz.kCGAnyInputEventType,
        ))

    def is_afk(self, threshold: float = 60.0) -> bool:
        if self.is_afk_override is not None:
            return self.is_afk_override
        if not self._quartz:
            return False
        return self.idle_seconds() > threshold
```

- [ ] **Step 4: Run — expect 2 passed.**

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/verifier/presence.py tests/verifier/test_presence.py
git commit -m "feat(verifier): macOS presence detection with override"
```

---

## Task 5: `@verified` decorator + runtime

**Files:**
- Create: `src/jarvis/verifier/contract.py`
- Create: `tests/verifier/test_contract.py`
- Modify: `src/jarvis/verifier/__init__.py` — re-export `verified`, `VerifierRuntime`, `ReplayLog`, `EscalationBus`, `Presence`

- [ ] **Step 1: Test**

```python
# tests/verifier/test_contract.py
import threading, time, pytest
from jarvis.verifier.contract import VerifierRuntime, verified
from jarvis.verifier.escalation import EscalationBus
from jarvis.verifier.presence import Presence
from jarvis.verifier.replay import ReplayLog

def _mk_runtime(tmp_path, *, mode="autonomous", afk=False):
    return VerifierRuntime(
        replay=ReplayLog(tmp_path / "r"),
        bus=EscalationBus(),
        presence=Presence(is_afk_override=afk),
        mode_provider=lambda: mode,
        approval_timeout=0.5,
        ask_human_timeout=0.5,
    )

def test_autonomous_happy_path(tmp_path):
    rt = _mk_runtime(tmp_path, mode="autonomous")
    @verified(name="t1", runtime=rt, postcheck=lambda i, o: True)
    def f(x):
        return {"x": x}
    r = f(1)
    assert r.ok and r.attempts == 1
    assert len(rt.replay.recent(10)) == 1

def test_postcheck_fail_retries_once_then_asks(tmp_path):
    rt = _mk_runtime(tmp_path, mode="autonomous")
    got: list = []
    rt.bus.subscribe(got.append)

    @verified(name="t2", runtime=rt, postcheck=lambda i, o: False, max_retries=1)
    def f():
        return {}
    r = f()
    assert r.ok is False and r.attempts == 2 and r.reason == "timeout"
    kinds = [e.kind for e in got]
    assert kinds.count("ask_human") == 1

def test_confirm_everything_blocks_then_approves(tmp_path):
    rt = _mk_runtime(tmp_path, mode="confirm-everything")
    @verified(name="t3", risky=True, runtime=rt, postcheck=lambda i, o: True)
    def f():
        return {"ok": 1}

    result_box = {}
    def call():
        result_box["r"] = f()
    t = threading.Thread(target=call)
    t.start()
    # wait for the approval request to land
    time.sleep(0.05)
    # find its id
    req_id = None
    for r in list(rt.bus._approval_events.keys()):
        req_id = r
        break
    assert req_id
    rt.bus.resolve_approval(req_id, approved=True)
    t.join(timeout=1.0)
    assert result_box["r"].ok is True

def test_confirm_everything_denial_returns_denied(tmp_path):
    rt = _mk_runtime(tmp_path, mode="confirm-everything")
    @verified(name="t4", risky=True, runtime=rt, postcheck=lambda i, o: True,
              approval_timeout=0.2)
    def f():
        return {}
    r = f()  # no approver => timeout; approval defaults to False
    assert r.ok is False and r.reason == "denied"

def test_undo_flag_written_when_handler_registered(tmp_path):
    rt = _mk_runtime(tmp_path, mode="autonomous")
    def undo(input_, output):
        return {"undone": True}
    @verified(name="t5", runtime=rt, postcheck=lambda i, o: True, undo=undo)
    def f():
        return {"x": 1}
    f()
    rows = rt.replay.recent(1)
    assert rows[0].undo_available is True

def test_decorator_overhead_budget(tmp_path):
    rt = _mk_runtime(tmp_path, mode="autonomous")
    @verified(name="noop", runtime=rt, postcheck=lambda i, o: True)
    def f():
        return {}
    t0 = time.perf_counter()
    for _ in range(100):
        f()
    dt = time.perf_counter() - t0
    assert dt < 1.0, f"100 calls took {dt:.2f}s"
```

- [ ] **Step 2: Run — expect ImportError.**

- [ ] **Step 3: Write contract.py**

```python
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
```

- [ ] **Step 4: Update `src/jarvis/verifier/__init__.py`**

```python
from jarvis.verifier.contract import VerifierRuntime, verified
from jarvis.verifier.escalation import EscalationBus, NtfyClient
from jarvis.verifier.presence import Presence
from jarvis.verifier.replay import ReplayLog

__all__ = [
    "verified", "VerifierRuntime",
    "EscalationBus", "NtfyClient",
    "Presence", "ReplayLog",
]
```

- [ ] **Step 5: Run — expect 6 passed.** Then run full suite (`pytest -q`) — all memory + verifier tests should pass.

- [ ] **Step 6: Commit**

```bash
git add src/jarvis/verifier/contract.py tests/verifier/test_contract.py src/jarvis/verifier/__init__.py
git commit -m "feat(verifier): @verified decorator + VerifierRuntime"
```

---

## Task 6: Acceptance + AFK ntfy integration

**Files:**
- Create: `tests/verifier/test_acceptance.py`

- [ ] **Step 1: Test**

```python
# tests/verifier/test_acceptance.py
import time, httpx
from jarvis.verifier import (
    verified, VerifierRuntime, EscalationBus, NtfyClient, Presence, ReplayLog,
)

def test_ask_human_escalates_to_ntfy_when_afk(tmp_path):
    posts = []
    def handler(req: httpx.Request) -> httpx.Response:
        posts.append(req.content.decode())
        return httpx.Response(200)
    transport = httpx.MockTransport(handler)
    ntfy = NtfyClient(base_url="https://ntfy.example", topic="j-test", transport=transport)

    bus = EscalationBus()
    # subscriber forwards ask_human events to ntfy when AFK
    presence = Presence(is_afk_override=True)
    def forward(ev):
        if ev.kind == "ask_human" and presence.is_afk(0):
            ntfy.post(ev.message, title="Jarvis needs you")
    bus.subscribe(forward)

    rt = VerifierRuntime(
        replay=ReplayLog(tmp_path / "r"),
        bus=bus, presence=presence,
        mode_provider=lambda: "autonomous",
        ask_human_timeout=0.2, approval_timeout=0.2,
    )

    @verified(name="flaky", runtime=rt, postcheck=lambda i, o: False, max_retries=1)
    def f():
        return {"x": 1}

    r = f()
    assert r.ok is False
    assert len(posts) == 1 and "flaky failed" in posts[0]

def test_full_suite_undoable_path(tmp_path):
    bus = EscalationBus()
    rt = VerifierRuntime(
        replay=ReplayLog(tmp_path / "r"),
        bus=bus, presence=Presence(is_afk_override=False),
        mode_provider=lambda: "autonomous",
    )
    state = {"created": False}
    def undo(inp, out):
        state["created"] = False
        return {"undone": True}
    @verified(name="create", runtime=rt, postcheck=lambda i, o: True, undo=undo)
    def create():
        state["created"] = True
        return {"id": 1}
    create()
    row = rt.replay.undo_last()
    assert row and row.tool == "create"
```

- [ ] **Step 2: Run — expect 2 passed.**

- [ ] **Step 3: Run full suite** `pytest -q`. All memory + verifier tests green.

- [ ] **Step 4: Commit**

```bash
git add tests/verifier/test_acceptance.py
git commit -m "test(verifier): end-to-end acceptance (AFK→ntfy, undoable path)"
```

---

## Self-review notes

- Every spec section (§4 contract, §5 replay, §6 escalation, §7 presence, §9 failure modes, §10 acceptance) is covered by a task.
- No placeholders.
- `VerifierRuntime`, `ToolResult`, `ApprovalStatus`, `PostcheckStatus` are used consistently across tasks.
- Acceptance §10 criterion #6 (100 calls under 1 s) is covered in `test_decorator_overhead_budget`.
- §5 rotation is covered by `test_file_rotates_per_day`.
- §6 AFK→ntfy is covered by `test_ask_human_escalates_to_ntfy_when_afk`.
- Undo path §5 is covered by `test_undo_flag_written_when_handler_registered` and `test_full_suite_undoable_path`.
