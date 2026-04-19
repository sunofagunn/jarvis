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
