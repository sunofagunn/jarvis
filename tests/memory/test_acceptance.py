import time
from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder


def test_preference_persists_across_restart(tmp_state_dir):
    m = Memory(tmp_state_dir / "s.db", tmp_state_dir / "lance",
               tmp_state_dir / "vault", embedder=FakeEmbedder(dim=32),
               autostart_watcher=False)
    m.remember("I prefer dark mode", kind="preference")
    m.close()
    m2 = Memory(tmp_state_dir / "s.db", tmp_state_dir / "lance",
                tmp_state_dir / "vault", embedder=FakeEmbedder(dim=32),
                autostart_watcher=False)
    hits = m2.recall("dark mode", k=3)
    assert hits and hits[0].score >= 0.7
    m2.close()


def test_vault_edit_updates_semantic_within_1s(tmp_state_dir):
    vault = tmp_state_dir / "vault"
    vault.mkdir()
    m = Memory(tmp_state_dir / "s.db", tmp_state_dir / "lance",
               vault, embedder=FakeEmbedder(dim=32),
               autostart_watcher=True)
    try:
        note = vault / "dark.md"
        note.write_text("---\nkind: preference\n---\nI prefer dark mode")
        time.sleep(0.8)
        hits = m.recall("dark mode", k=3)
        assert any("dark" in h.fact.text.lower() for h in hits)
    finally:
        m.close()
