from jarvis.memory.semantic import SemanticStore
from jarvis.memory.embeddings import FakeEmbedder
from jarvis.memory.models import Fact


def test_upsert_and_query(tmp_state_dir):
    s = SemanticStore(tmp_state_dir / "lance", embedder=FakeEmbedder(dim=16))
    s.upsert(Fact(text="I prefer dark mode", kind="preference"))
    s.upsert(Fact(text="Coffee in the morning", kind="preference"))
    hits = s.query("I prefer dark mode", k=1)
    assert len(hits) == 1
    assert "dark" in hits[0].fact.text.lower()
    assert hits[0].score > 0.9


def test_filter_by_kind(tmp_state_dir):
    s = SemanticStore(tmp_state_dir / "lance", embedder=FakeEmbedder(dim=16))
    s.upsert(Fact(text="dark mode on", kind="preference"))
    s.upsert(Fact(text="click finished", kind="outcome"))
    hits = s.query("dark", k=5, kind="outcome")
    assert all(h.fact.kind == "outcome" for h in hits)


def test_delete_by_id(tmp_state_dir):
    s = SemanticStore(tmp_state_dir / "lance", embedder=FakeEmbedder(dim=16))
    f = Fact(text="temp", kind="note")
    s.upsert(f)
    s.delete(f.id)
    hits = s.query("temp", k=5)
    assert all(h.fact.id != f.id for h in hits)
