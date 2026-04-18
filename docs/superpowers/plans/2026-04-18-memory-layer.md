# Memory Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the three-layer memory subsystem (SQLite short-term, LanceDB semantic, Obsidian vault watcher) with a unified `Memory` facade, meeting the acceptance criteria in `docs/superpowers/specs/2026-04-18-memory-layer-design.md`.

**Architecture:** Pure-Python package `jarvis.memory` with four modules (`short_term`, `semantic`, `vault`, `embeddings`) behind a single `Memory` facade. All stores are file-backed, no servers. Tests use `tmp_path` fixtures; no test touches `~/.jarvis` or a real Obsidian vault.

**Tech Stack:** Python 3.11, SQLite (stdlib + FTS5), LanceDB (`lancedb`), `watchdog` for fsevents, `mlx-embeddings` for local `bge-m3`, `openai` SDK for API fallback, `pytest` + `pytest-asyncio`.

---

## File Structure

```
pyproject.toml
src/jarvis/memory/__init__.py      # re-exports Memory
src/jarvis/memory/embeddings.py    # bge-m3 via MLX + API fallback
src/jarvis/memory/short_term.py    # SQLite WAL, tables + FTS5
src/jarvis/memory/semantic.py      # LanceDB collections + hybrid recall
src/jarvis/memory/vault.py         # Obsidian watcher + markdown parser
src/jarvis/memory/facade.py        # Memory class
src/jarvis/memory/models.py        # Pydantic types (Recall, TaskHandle, Fact)
tests/conftest.py                  # tmp_path fixtures
tests/memory/test_short_term.py
tests/memory/test_semantic.py
tests/memory/test_vault.py
tests/memory/test_embeddings.py
tests/memory/test_facade.py
tests/memory/test_benchmark.py     # 1000-write + 1000-query < 10s
```

Each file has one responsibility. The facade is the only public surface; other modules are importable but not the intended entry point.

---

## Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `src/jarvis/__init__.py` (empty)
- Create: `src/jarvis/memory/__init__.py`
- Create: `tests/__init__.py` (empty)
- Create: `tests/memory/__init__.py` (empty)
- Create: `.gitignore`

- [ ] **Step 1: Write pyproject.toml**

```toml
[project]
name = "jarvis"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  "lancedb>=0.14",
  "pyarrow>=17",
  "watchdog>=5",
  "pydantic>=2.8",
  "numpy>=1.26",
  "openai>=1.40",
]

[project.optional-dependencies]
mlx = ["mlx>=0.18", "mlx-embeddings>=0.0.3"]
dev = ["pytest>=8", "pytest-asyncio>=0.24", "pytest-benchmark>=4"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/jarvis"]

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
```

- [ ] **Step 2: Write .gitignore**

```
__pycache__/
*.py[cod]
.venv/
.pytest_cache/
*.egg-info/
dist/
build/
.jarvis/
```

- [ ] **Step 3: Write src/jarvis/memory/__init__.py**

```python
from jarvis.memory.facade import Memory

__all__ = ["Memory"]
```

- [ ] **Step 4: Install and verify**

Run: `python -m venv .venv && . .venv/bin/activate && pip install -e '.[dev]'`
Expected: successful install, `pytest --version` works.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .gitignore src/ tests/
git commit -m "chore: scaffold jarvis.memory package"
```

---

## Task 2: Pydantic models

**Files:**
- Create: `src/jarvis/memory/models.py`
- Test: `tests/memory/test_models.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/memory/test_models.py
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
```

- [ ] **Step 2: Run test — expect ImportError**

Run: `pytest tests/memory/test_models.py -v`
Expected: `ImportError: cannot import name 'Fact'`.

- [ ] **Step 3: Write models.py**

```python
# src/jarvis/memory/models.py
from __future__ import annotations
from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field
import secrets, string

def _ulid() -> str:
    # Simplified: 26-char sortable-ish id (not true ULID, but fine for v1)
    alphabet = string.ascii_uppercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(26))

Kind = Literal["preference", "fact", "outcome", "note", "skill", "conversation"]

class Fact(BaseModel):
    id: str = Field(default_factory=_ulid)
    text: str
    kind: Kind
    tags: list[str] = Field(default_factory=list)
    source: str | None = None
    vault_path: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class Recall(BaseModel):
    fact: Fact
    score: float = Field(ge=0.0, le=1.0)
    source: Literal["semantic", "bm25", "hybrid"]

class TaskHandle(BaseModel):
    task_id: str
    plan: list[str] = Field(default_factory=list)
    steps_done: list[str] = Field(default_factory=list)
    pending_approval: dict | None = None
    last_error: str | None = None
```

- [ ] **Step 4: Run tests — expect PASS**

Run: `pytest tests/memory/test_models.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/memory/models.py tests/memory/test_models.py
git commit -m "feat(memory): pydantic models (Fact, Recall, TaskHandle)"
```

---

## Task 3: Short-term store (SQLite + FTS5)

**Files:**
- Create: `src/jarvis/memory/short_term.py`
- Test: `tests/memory/test_short_term.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Write conftest.py**

```python
# tests/conftest.py
import pytest
from pathlib import Path

@pytest.fixture
def tmp_state_dir(tmp_path: Path) -> Path:
    d = tmp_path / "state"
    d.mkdir()
    return d
```

- [ ] **Step 2: Write the failing test**

```python
# tests/memory/test_short_term.py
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
```

- [ ] **Step 3: Run test — expect ImportError**

Run: `pytest tests/memory/test_short_term.py -v`
Expected: `ImportError`.

- [ ] **Step 4: Write short_term.py**

```python
# src/jarvis/memory/short_term.py
from __future__ import annotations
import json, sqlite3, time
from pathlib import Path
from jarvis.memory.models import Fact, TaskHandle

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA busy_timeout=5000;

CREATE TABLE IF NOT EXISTS kv (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    data    TEXT NOT NULL,
    updated REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id   TEXT NOT NULL,
    ts        REAL NOT NULL,
    tool      TEXT NOT NULL,
    input     TEXT NOT NULL,
    output    TEXT NOT NULL,
    ok        INTEGER NOT NULL,
    latency_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_tool_calls_task ON tool_calls(task_id, ts);

CREATE TABLE IF NOT EXISTS facts (
    id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    kind TEXT NOT NULL,
    tags TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    text, kind, content='facts', content_rowid='rowid'
);
CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
  INSERT INTO facts_fts(rowid, text, kind) VALUES (new.rowid, new.text, new.kind);
END;
"""

class ShortTermStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # kv
    def set_kv(self, k: str, v: str) -> None:
        self.conn.execute("INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, v))

    def get_kv(self, k: str) -> str | None:
        row = self.conn.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return row["v"] if row else None

    # tasks
    def save_task(self, t: TaskHandle) -> None:
        self.conn.execute(
            "INSERT INTO tasks(task_id,data,updated) VALUES(?,?,?) "
            "ON CONFLICT(task_id) DO UPDATE SET data=excluded.data, updated=excluded.updated",
            (t.task_id, t.model_dump_json(), time.time()),
        )

    def load_task(self, task_id: str) -> TaskHandle | None:
        row = self.conn.execute("SELECT data FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        return TaskHandle.model_validate_json(row["data"]) if row else None

    # tool calls
    def log_tool_call(self, task_id, tool, input_, output, ok: bool, latency_ms: int) -> None:
        self.conn.execute(
            "INSERT INTO tool_calls(task_id,ts,tool,input,output,ok,latency_ms) VALUES(?,?,?,?,?,?,?)",
            (task_id, time.time(), tool, json.dumps(input_), json.dumps(output), int(ok), latency_ms),
        )

    def recent_tool_calls(self, task_id: str, limit: int = 50) -> list[dict]:
        rows = self.conn.execute(
            "SELECT tool,input,output,ok,latency_ms,ts FROM tool_calls WHERE task_id=? ORDER BY ts DESC LIMIT ?",
            (task_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    # facts + FTS
    def index_fact(self, f: Fact) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO facts(id,text,kind,tags,created_at) VALUES(?,?,?,?,?)",
            (f.id, f.text, f.kind, json.dumps(f.tags), f.created_at.isoformat()),
        )

    def search_fts(self, query: str, k: int = 8) -> list[Fact]:
        rows = self.conn.execute(
            "SELECT f.id,f.text,f.kind,f.tags,f.created_at "
            "FROM facts_fts JOIN facts f ON f.rowid = facts_fts.rowid "
            "WHERE facts_fts MATCH ? LIMIT ?",
            (query, k),
        ).fetchall()
        return [
            Fact(id=r["id"], text=r["text"], kind=r["kind"],
                 tags=json.loads(r["tags"]), created_at=r["created_at"])
            for r in rows
        ]
```

- [ ] **Step 5: Run tests — expect PASS**

Run: `pytest tests/memory/test_short_term.py -v`
Expected: 4 passed.

- [ ] **Step 6: Commit**

```bash
git add src/jarvis/memory/short_term.py tests/memory/test_short_term.py tests/conftest.py
git commit -m "feat(memory): short-term SQLite store with FTS5"
```

---

## Task 4: Embeddings (API-first, MLX optional)

**Files:**
- Create: `src/jarvis/memory/embeddings.py`
- Test: `tests/memory/test_embeddings.py`

Design note: in tests we stub embeddings with a deterministic hash-to-vector so we never hit the network or load a model. Real backends (API, MLX) are constructed but not called in unit tests.

- [ ] **Step 1: Write the failing test**

```python
# tests/memory/test_embeddings.py
import numpy as np
from jarvis.memory.embeddings import Embedder, FakeEmbedder

def test_fake_embedder_deterministic():
    e = FakeEmbedder(dim=8)
    v1 = e.embed("hello")
    v2 = e.embed("hello")
    assert np.allclose(v1, v2)
    assert v1.shape == (8,)

def test_fake_embedder_different_inputs_different_vectors():
    e = FakeEmbedder(dim=8)
    assert not np.allclose(e.embed("a"), e.embed("b"))

def test_embedder_protocol():
    e: Embedder = FakeEmbedder(dim=4)
    out = e.embed_batch(["x", "y"])
    assert out.shape == (2, 4)
```

- [ ] **Step 2: Run test — expect ImportError**

Run: `pytest tests/memory/test_embeddings.py -v`
Expected: `ImportError`.

- [ ] **Step 3: Write embeddings.py**

```python
# src/jarvis/memory/embeddings.py
from __future__ import annotations
import hashlib
from typing import Protocol
import numpy as np

class Embedder(Protocol):
    dim: int
    def embed(self, text: str) -> np.ndarray: ...
    def embed_batch(self, texts: list[str]) -> np.ndarray: ...

class FakeEmbedder:
    """Deterministic hash-based embedder for tests. Not semantic, but stable."""
    def __init__(self, dim: int = 384):
        self.dim = dim
    def embed(self, text: str) -> np.ndarray:
        h = hashlib.sha256(text.encode()).digest()
        # expand hash to dim floats in [-1, 1]
        raw = np.frombuffer((h * ((self.dim // len(h)) + 1))[: self.dim], dtype=np.uint8)
        v = (raw.astype(np.float32) - 127.5) / 127.5
        n = np.linalg.norm(v) or 1.0
        return v / n
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed(t) for t in texts])

class APIEmbedder:
    """OpenAI text-embedding-3-small. Used when JARVIS_EMBED=api."""
    def __init__(self, model: str = "text-embedding-3-small", dim: int = 1536):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model
        self.dim = dim
    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return np.array([d.embedding for d in resp.data], dtype=np.float32)

class MLXEmbedder:
    """Local bge-m3 via MLX. Lazy-loads the model."""
    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self._model_name = model_name
        self._model = None
        self.dim = 1024
    def _ensure_loaded(self):
        if self._model is None:
            from mlx_embeddings import load
            self._model = load(self._model_name)
    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        self._ensure_loaded()
        import numpy as np
        # mlx_embeddings returns mlx.array; convert via np.asarray
        out = self._model.encode(texts)
        return np.asarray(out, dtype=np.float32)

def default_embedder() -> Embedder:
    import os
    backend = os.environ.get("JARVIS_EMBED", "fake").lower()
    if backend == "api":
        return APIEmbedder()
    if backend == "mlx":
        return MLXEmbedder()
    return FakeEmbedder()
```

- [ ] **Step 4: Run tests — expect PASS**

Run: `pytest tests/memory/test_embeddings.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/memory/embeddings.py tests/memory/test_embeddings.py
git commit -m "feat(memory): embedder protocol + fake/api/mlx backends"
```

---

## Task 5: Semantic store (LanceDB)

**Files:**
- Create: `src/jarvis/memory/semantic.py`
- Test: `tests/memory/test_semantic.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/memory/test_semantic.py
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
```

- [ ] **Step 2: Run — expect ImportError**

Run: `pytest tests/memory/test_semantic.py -v`

- [ ] **Step 3: Write semantic.py**

```python
# src/jarvis/memory/semantic.py
from __future__ import annotations
import json
from pathlib import Path
import lancedb
import numpy as np
import pyarrow as pa
from jarvis.memory.embeddings import Embedder
from jarvis.memory.models import Fact, Recall

def _schema(dim: int) -> pa.Schema:
    return pa.schema([
        ("id", pa.string()),
        ("text", pa.string()),
        ("kind", pa.string()),
        ("tags", pa.string()),          # JSON-encoded
        ("vault_path", pa.string()),
        ("created_at", pa.string()),
        ("vector", pa.list_(pa.float32(), dim)),
    ])

class SemanticStore:
    def __init__(self, path: str | Path, embedder: Embedder, table: str = "facts"):
        self.db = lancedb.connect(str(path))
        self.embedder = embedder
        self.table_name = table
        self._dim = embedder.dim
        names = self.db.table_names()
        if table not in names:
            self.table = self.db.create_table(table, schema=_schema(self._dim))
        else:
            self.table = self.db.open_table(table)

    def upsert(self, f: Fact) -> None:
        vec = self.embedder.embed(f.text).astype(np.float32).tolist()
        # delete existing row with same id, then add
        try:
            self.table.delete(f"id = '{f.id}'")
        except Exception:
            pass
        self.table.add([{
            "id": f.id,
            "text": f.text,
            "kind": f.kind,
            "tags": json.dumps(f.tags),
            "vault_path": f.vault_path or "",
            "created_at": f.created_at.isoformat(),
            "vector": vec,
        }])

    def delete(self, fact_id: str) -> None:
        self.table.delete(f"id = '{fact_id}'")

    def query(self, text: str, k: int = 8, kind: str | None = None) -> list[Recall]:
        qv = self.embedder.embed(text).astype(np.float32).tolist()
        q = self.table.search(qv).limit(k)
        if kind:
            q = q.where(f"kind = '{kind}'")
        rows = q.to_list()
        out: list[Recall] = []
        for r in rows:
            # lancedb returns _distance (L2 by default); convert to cosine-ish score in [0,1]
            dist = float(r.get("_distance", 0.0))
            score = max(0.0, 1.0 - dist / 2.0)
            from datetime import datetime
            fact = Fact(
                id=r["id"], text=r["text"], kind=r["kind"],
                tags=json.loads(r["tags"]) if r["tags"] else [],
                vault_path=r["vault_path"] or None,
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            out.append(Recall(fact=fact, score=min(1.0, score), source="semantic"))
        return out
```

- [ ] **Step 4: Run — expect PASS**

Run: `pytest tests/memory/test_semantic.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/memory/semantic.py tests/memory/test_semantic.py
git commit -m "feat(memory): LanceDB semantic store with kind filter"
```

---

## Task 6: Vault watcher

**Files:**
- Create: `src/jarvis/memory/vault.py`
- Test: `tests/memory/test_vault.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/memory/test_vault.py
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
```

- [ ] **Step 2: Run — expect ImportError**

Run: `pytest tests/memory/test_vault.py -v`

- [ ] **Step 3: Write vault.py**

```python
# src/jarvis/memory/vault.py
from __future__ import annotations
import hashlib, threading, time
from dataclasses import dataclass
from pathlib import Path
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer
from jarvis.memory.models import Fact
from jarvis.memory.semantic import SemanticStore

@dataclass
class ParsedNote:
    text: str
    kind: str
    tags: list[str]

def parse_markdown(path: Path) -> ParsedNote:
    raw = path.read_text(encoding="utf-8", errors="replace")
    kind = "note"
    tags: list[str] = []
    body = raw
    if raw.startswith("---\n"):
        end = raw.find("\n---", 4)
        if end != -1:
            fm = raw[4:end]
            body = raw[end + 4:].lstrip("\n")
            for line in fm.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                k, v = k.strip(), v.strip()
                if k == "kind":
                    kind = v or "note"
                elif k == "tags":
                    v = v.strip("[]")
                    tags = [t.strip() for t in v.split(",") if t.strip()]
    return ParsedNote(text=body.strip() or raw.strip(), kind=kind, tags=tags)

def _id_for_path(rel: str) -> str:
    return "V" + hashlib.sha1(rel.encode()).hexdigest()[:25].upper()

class _Handler(FileSystemEventHandler):
    def __init__(self, vault: "VaultStore"):
        self.vault = vault
    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith(".md"):
            self.vault._schedule(Path(event.src_path))
    def on_modified(self, event):
        if not event.is_directory and event.src_path.endswith(".md"):
            self.vault._schedule(Path(event.src_path))
    def on_deleted(self, event):
        if not event.is_directory and event.src_path.endswith(".md"):
            self.vault._schedule_delete(Path(event.src_path))

class VaultStore:
    def __init__(self, root: str | Path, semantic: SemanticStore, debounce_ms: int = 500):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.semantic = semantic
        self.debounce = debounce_ms / 1000.0
        self._pending: dict[Path, float] = {}
        self._pending_delete: dict[Path, float] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._obs = Observer()
        self._obs.schedule(_Handler(self), str(self.root), recursive=True)
        self._worker: threading.Thread | None = None

    def start(self) -> None:
        self._obs.start()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop.set()
        self._obs.stop()
        self._obs.join(timeout=2)
        if self._worker:
            self._worker.join(timeout=2)

    def _schedule(self, p: Path) -> None:
        with self._lock:
            self._pending[p] = time.monotonic()

    def _schedule_delete(self, p: Path) -> None:
        with self._lock:
            self._pending_delete[p] = time.monotonic()

    def _run(self) -> None:
        while not self._stop.is_set():
            now = time.monotonic()
            due: list[Path] = []
            due_del: list[Path] = []
            with self._lock:
                for p, t in list(self._pending.items()):
                    if now - t >= self.debounce:
                        due.append(p)
                        self._pending.pop(p, None)
                for p, t in list(self._pending_delete.items()):
                    if now - t >= self.debounce:
                        due_del.append(p)
                        self._pending_delete.pop(p, None)
            for p in due:
                try:
                    self._index(p)
                except Exception:
                    pass
            for p in due_del:
                try:
                    self._delete(p)
                except Exception:
                    pass
            time.sleep(0.05)

    def _rel(self, p: Path) -> str:
        return str(p.resolve().relative_to(self.root.resolve()))

    def _index(self, p: Path) -> None:
        if not p.exists():
            return
        parsed = parse_markdown(p)
        rel = self._rel(p)
        fact = Fact(
            id=_id_for_path(rel),
            text=parsed.text,
            kind=parsed.kind if parsed.kind in {"preference","fact","outcome","note","skill","conversation"} else "note",
            tags=parsed.tags,
            vault_path=rel,
            source="vault",
        )
        self.semantic.upsert(fact)

    def _delete(self, p: Path) -> None:
        rel = self._rel(p)
        self.semantic.delete(_id_for_path(rel))
```

- [ ] **Step 4: Run — expect PASS**

Run: `pytest tests/memory/test_vault.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/memory/vault.py tests/memory/test_vault.py
git commit -m "feat(memory): Obsidian vault watcher with debounced indexing"
```

---

## Task 7: Facade (`Memory`)

**Files:**
- Create: `src/jarvis/memory/facade.py`
- Test: `tests/memory/test_facade.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/memory/test_facade.py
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
```

- [ ] **Step 2: Run — expect ImportError**

Run: `pytest tests/memory/test_facade.py -v`

- [ ] **Step 3: Write facade.py**

```python
# src/jarvis/memory/facade.py
from __future__ import annotations
from pathlib import Path
from typing import Iterable
from jarvis.memory.embeddings import Embedder, default_embedder
from jarvis.memory.models import Fact, Recall, TaskHandle
from jarvis.memory.semantic import SemanticStore
from jarvis.memory.short_term import ShortTermStore
from jarvis.memory.vault import VaultStore

class Memory:
    def __init__(
        self,
        state_db: str | Path,
        lance_path: str | Path,
        vault_path: str | Path,
        embedder: Embedder | None = None,
        autostart_watcher: bool = True,
    ):
        self.short = ShortTermStore(state_db)
        self.semantic = SemanticStore(lance_path, embedder=embedder or default_embedder())
        self.vault = VaultStore(vault_path, semantic=self.semantic)
        if autostart_watcher:
            self.vault.start()

    # --- public API ---
    def remember(self, text: str, *, kind: str = "note",
                 tags: Iterable[str] = (), source: str | None = None) -> str:
        f = Fact(text=text, kind=kind, tags=list(tags), source=source)  # type: ignore[arg-type]
        self.short.index_fact(f)
        self.semantic.upsert(f)
        return f.id

    def recall(self, query: str, *, k: int = 8, kind: str | None = None) -> list[Recall]:
        sem = self.semantic.query(query, k=k, kind=kind)
        bm = self.short.search_fts(query, k=k)
        bm_recalls = [Recall(fact=f, score=0.6, source="bm25") for f in bm
                      if kind is None or f.kind == kind]
        # merge by fact.id, prefer higher score
        merged: dict[str, Recall] = {}
        for r in sem + bm_recalls:
            cur = merged.get(r.fact.id)
            if cur is None or r.score > cur.score:
                merged[r.fact.id] = Recall(fact=r.fact, score=r.score, source="hybrid")
        return sorted(merged.values(), key=lambda r: r.score, reverse=True)[:k]

    def task(self, task_id: str) -> TaskHandle:
        t = self.short.load_task(task_id)
        return t or TaskHandle(task_id=task_id)

    def save_task(self, t: TaskHandle) -> None:
        self.short.save_task(t)

    def close(self) -> None:
        try:
            self.vault.stop()
        finally:
            self.short.close()
```

- [ ] **Step 4: Run — expect PASS**

Run: `pytest tests/memory/test_facade.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/memory/facade.py tests/memory/test_facade.py
git commit -m "feat(memory): Memory facade with hybrid recall"
```

---

## Task 8: Benchmark (acceptance criterion)

**Files:**
- Test: `tests/memory/test_benchmark.py`

- [ ] **Step 1: Write the benchmark test**

```python
# tests/memory/test_benchmark.py
import time
from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder

def test_1000_writes_1000_queries_under_10s(tmp_state_dir):
    m = Memory(
        state_db=tmp_state_dir / "state.db",
        lance_path=tmp_state_dir / "lance",
        vault_path=tmp_state_dir / "vault",
        embedder=FakeEmbedder(dim=64),
        autostart_watcher=False,
    )
    t0 = time.perf_counter()
    for i in range(1000):
        m.remember(f"fact number {i} about topic {i % 20}", kind="fact")
    for i in range(1000):
        m.recall(f"topic {i % 20}", k=3)
    elapsed = time.perf_counter() - t0
    m.close()
    assert elapsed < 10.0, f"took {elapsed:.2f}s"
```

- [ ] **Step 2: Run — expect PASS**

Run: `pytest tests/memory/test_benchmark.py -v -s`
Expected: PASS, elapsed printed.

- [ ] **Step 3: Commit**

```bash
git add tests/memory/test_benchmark.py
git commit -m "test(memory): benchmark 1000w+1000q under 10s"
```

---

## Task 9: Rebuild-semantic CLI (failure recovery)

**Files:**
- Create: `src/jarvis/memory/cli.py`
- Test: `tests/memory/test_cli.py`
- Modify: `pyproject.toml` (add `[project.scripts]` entry)

- [ ] **Step 1: Write the failing test**

```python
# tests/memory/test_cli.py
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
```

- [ ] **Step 2: Write cli.py**

```python
# src/jarvis/memory/cli.py
from __future__ import annotations
import argparse, json, sqlite3
from pathlib import Path
from datetime import datetime
from jarvis.memory.embeddings import Embedder, default_embedder
from jarvis.memory.models import Fact
from jarvis.memory.semantic import SemanticStore

def rebuild_semantic(state_db: Path, lance_path: Path, embedder: Embedder | None = None) -> int:
    conn = sqlite3.connect(state_db)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT id,text,kind,tags,created_at FROM facts").fetchall()
    conn.close()
    s = SemanticStore(lance_path, embedder=embedder or default_embedder())
    for r in rows:
        s.upsert(Fact(
            id=r["id"], text=r["text"], kind=r["kind"],
            tags=json.loads(r["tags"]) if r["tags"] else [],
            created_at=datetime.fromisoformat(r["created_at"]),
        ))
    return len(rows)

def main() -> None:
    ap = argparse.ArgumentParser(prog="jarvis-memory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rb = sub.add_parser("rebuild-semantic")
    rb.add_argument("--state-db", type=Path, required=True)
    rb.add_argument("--lance", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "rebuild-semantic":
        n = rebuild_semantic(args.state_db, args.lance)
        print(f"rebuilt {n} facts")

if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Add script entry to pyproject.toml**

Add under `[project]`:

```toml
[project.scripts]
jarvis-memory = "jarvis.memory.cli:main"
```

- [ ] **Step 4: Run tests — expect PASS**

Run: `pytest tests/memory/test_cli.py -v`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/memory/cli.py tests/memory/test_cli.py pyproject.toml
git commit -m "feat(memory): rebuild-semantic CLI for disaster recovery"
```

---

## Task 10: End-to-end acceptance test

**Files:**
- Test: `tests/memory/test_acceptance.py`

Covers the three acceptance criteria from the spec in one test file.

- [ ] **Step 1: Write the test**

```python
# tests/memory/test_acceptance.py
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
    assert hits and hits[0].score > 0.7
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
```

- [ ] **Step 2: Run — expect PASS**

Run: `pytest tests/memory/test_acceptance.py -v -s`
Expected: 2 passed in < 3 s.

- [ ] **Step 3: Run the full suite**

Run: `pytest -q`
Expected: all green.

- [ ] **Step 4: Commit**

```bash
git add tests/memory/test_acceptance.py
git commit -m "test(memory): end-to-end acceptance tests matching spec §9"
```

---

## Self-review notes

- Every spec section (§2 store choices, §3 interfaces, §4 data flow, §5 watcher, §6 isolation, §7 failure modes, §9 acceptance) is covered by a task.
- No placeholders: every step has concrete code or a concrete command.
- Type consistency: `Fact`, `Recall`, `TaskHandle`, `Embedder`, `Memory` signatures are identical across tasks.
- File boundaries match spec §3 — `short_term.py`, `semantic.py`, `vault.py`, `facade.py`.
- Failure mode §7 (LanceDB corrupted → rebuild from SQLite) → Task 9.
- Acceptance §9 criteria 1 & 3 → Task 10; §9 criterion 4 (1000w+1000q < 10s) → Task 8.
- Data flow §4 step "write markdown summary" is orchestrator-side, not memory-side — correctly out of scope here.
