from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder

def _make(tmp):
    return Memory(
        state_db=tmp / "state.db",
        lance_path=tmp / "lance",
        vault_path=tmp / "vault",
        embedder=FakeEmbedder(dim=16),
        autostart_watcher=False,
    )

def test_remember_and_recall_survive_reopen(tmp_state_dir):
    m = _make(tmp_state_dir)
    fid = m.remember("I prefer dark mode", kind="preference")
    assert fid
    m.close()

    m2 = _make(tmp_state_dir)
    hits = m2.recall("dark mode", k=3)
    assert any("dark" in h.fact.text.lower() for h in hits)
    m2.close()

def test_recall_hybrid_ranks_bm25_and_semantic(tmp_state_dir):
    m = _make(tmp_state_dir)
    m.remember("dark mode preferred", kind="preference")
    m.remember("bright theme disliked", kind="preference")
    hits = m.recall("dark mode", k=5)
    assert hits[0].fact.text == "dark mode preferred"
    m.close()

def test_task_handle_roundtrip(tmp_state_dir):
    m = _make(tmp_state_dir)
    t = m.task("t1")
    t.plan = ["a", "b"]
    m.save_task(t)
    t2 = m.task("t1")
    assert t2.plan == ["a", "b"]
    m.close()
