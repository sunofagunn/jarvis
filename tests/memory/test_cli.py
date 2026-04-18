from jarvis.memory.cli import rebuild_semantic
from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder

def test_rebuild_semantic_restores_from_sqlite(tmp_state_dir):
    m = Memory(
        state_db=tmp_state_dir / "state.db",
        lance_path=tmp_state_dir / "lance",
        vault_path=tmp_state_dir / "vault",
        embedder=FakeEmbedder(dim=16),
        autostart_watcher=False,
    )
    m.remember("foo", kind="fact")
    m.remember("bar", kind="fact")
    m.close()

    # wipe lance dir
    import shutil
    shutil.rmtree(tmp_state_dir / "lance")

    rebuild_semantic(
        state_db=tmp_state_dir / "state.db",
        lance_path=tmp_state_dir / "lance",
        embedder=FakeEmbedder(dim=16),
    )

    m2 = Memory(
        state_db=tmp_state_dir / "state.db",
        lance_path=tmp_state_dir / "lance",
        vault_path=tmp_state_dir / "vault",
        embedder=FakeEmbedder(dim=16),
        autostart_watcher=False,
    )
    hits = m2.semantic.query("foo", k=5)
    assert any(h.fact.text == "foo" for h in hits)
    m2.close()
