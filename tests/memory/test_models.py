from datetime import datetime
from jarvis.memory.models import Fact, Recall, TaskHandle

def test_fact_defaults():
    f = Fact(text="hi", kind="preference")
    assert f.tags == []
    assert isinstance(f.created_at, datetime)
    assert len(f.id) == 26  # ULID length

def test_recall_score_bounds():
    r = Recall(fact=Fact(text="x", kind="note"), score=0.5, source="semantic")
    assert 0 <= r.score <= 1

def test_task_handle_mutable_state():
    t = TaskHandle(task_id="t1")
    t.steps_done.append("planned")
    assert t.steps_done == ["planned"]
