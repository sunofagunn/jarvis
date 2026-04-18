import time
from pathlib import Path
from jarvis.memory.vault import VaultStore, parse_markdown
from jarvis.memory.semantic import SemanticStore
from jarvis.memory.embeddings import FakeEmbedder

def test_parse_markdown_frontmatter(tmp_path):
    p = tmp_path / "note.md"
    p.write_text("---\nkind: preference\ntags: [a, b]\n---\nDark mode please\n")
    parsed = parse_markdown(p)
    assert parsed.kind == "preference"
    assert parsed.tags == ["a", "b"]
    assert "Dark mode" in parsed.text

def test_parse_markdown_no_frontmatter_defaults_to_note(tmp_path):
    p = tmp_path / "x.md"
    p.write_text("just text")
    parsed = parse_markdown(p)
    assert parsed.kind == "note"
    assert parsed.text.strip() == "just text"

def test_watcher_indexes_on_create(tmp_path, tmp_state_dir):
    vault = tmp_path / "vault"
    vault.mkdir()
    semantic = SemanticStore(tmp_state_dir / "lance", embedder=FakeEmbedder(dim=16))
    v = VaultStore(vault, semantic=semantic, debounce_ms=100)
    v.start()
    try:
        (vault / "hello.md").write_text("---\nkind: note\n---\nHello world")
        # wait for debounce + dispatch
        time.sleep(0.5)
        hits = semantic.query("Hello world", k=1)
        assert len(hits) == 1
        assert hits[0].fact.vault_path == "hello.md"
    finally:
        v.stop()

def test_watcher_removes_on_delete(tmp_path, tmp_state_dir):
    vault = tmp_path / "vault"
    vault.mkdir()
    semantic = SemanticStore(tmp_state_dir / "lance", embedder=FakeEmbedder(dim=16))
    v = VaultStore(vault, semantic=semantic, debounce_ms=100)
    v.start()
    try:
        note = vault / "temp.md"
        note.write_text("kind: note\n\ntemp note")
        time.sleep(0.4)
        note.unlink()
        time.sleep(0.4)
        hits = semantic.query("temp note", k=5)
        assert all(h.fact.vault_path != "temp.md" for h in hits)
    finally:
        v.stop()
