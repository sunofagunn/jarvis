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
