from jarvis.memory.short_term import ShortTermStore
from jarvis.memory.models import Fact, TaskHandle

def test_kv_roundtrip(tmp_state_dir):
    s = ShortTermStore(tmp_state_dir / "state.db")
    s.set_kv("mode", "autonomous")
    assert s.get_kv("mode") == "autonomous"

def test_task_persistence_across_reopen(tmp_state_dir):
    path = tmp_state_dir / "state.db"
    s1 = ShortTermStore(path)
    s1.save_task(TaskHandle(task_id="t1", plan=["a", "b"]))
    s1.close()
    s2 = ShortTermStore(path)
    loaded = s2.load_task("t1")
    assert loaded.plan == ["a", "b"]

def test_fts_search_facts(tmp_state_dir):
    s = ShortTermStore(tmp_state_dir / "state.db")
    s.index_fact(Fact(text="I prefer dark mode", kind="preference"))
    s.index_fact(Fact(text="Coffee in the morning", kind="preference"))
    hits = s.search_fts("dark mode", k=5)
    assert len(hits) == 1
    assert "dark" in hits[0].text.lower()

def test_log_tool_call(tmp_state_dir):
    s = ShortTermStore(tmp_state_dir / "state.db")
    s.log_tool_call("t1", "click", {"x": 10}, {"ok": True}, ok=True, latency_ms=12)
    rows = s.recent_tool_calls("t1")
    assert len(rows) == 1
    assert rows[0]["tool"] == "click"
