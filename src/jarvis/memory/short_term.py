from __future__ import annotations
import json, sqlite3, threading, time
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
        self.conn = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # kv
    def set_kv(self, k: str, v: str) -> None:
        with self._lock:
            self.conn.execute("INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, v))

    def get_kv(self, k: str) -> str | None:
        with self._lock:
            row = self.conn.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return row["v"] if row else None

    # tasks
    def save_task(self, t: TaskHandle) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO tasks(task_id,data,updated) VALUES(?,?,?) "
                "ON CONFLICT(task_id) DO UPDATE SET data=excluded.data, updated=excluded.updated",
                (t.task_id, t.model_dump_json(), time.time()),
            )

    def load_task(self, task_id: str) -> TaskHandle | None:
        with self._lock:
            row = self.conn.execute("SELECT data FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        return TaskHandle.model_validate_json(row["data"]) if row else None

    # tool calls
    def log_tool_call(self, task_id, tool, input_, output, ok: bool, latency_ms: int) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO tool_calls(task_id,ts,tool,input,output,ok,latency_ms) VALUES(?,?,?,?,?,?,?)",
                (task_id, time.time(), tool, json.dumps(input_), json.dumps(output), int(ok), latency_ms),
            )

    def recent_tool_calls(self, task_id: str, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT tool,input,output,ok,latency_ms,ts FROM tool_calls WHERE task_id=? ORDER BY ts DESC LIMIT ?",
                (task_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    # facts + FTS
    def index_fact(self, f: Fact) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO facts(id,text,kind,tags,created_at) VALUES(?,?,?,?,?)",
                (f.id, f.text, f.kind, json.dumps(f.tags), f.created_at.isoformat()),
            )

    def search_fts(self, query: str, k: int = 8) -> list[Fact]:
        # FTS5 treats many characters as special syntax; coerce the query into
        # a safe OR-of-tokens to avoid "syntax error" on punctuation like ".".
        tokens = [
            "".join(ch for ch in t if ch.isalnum() or ch == "_")
            for t in query.split()
        ]
        tokens = [t for t in tokens if t]
        if not tokens:
            return []
        fts_query = " OR ".join(tokens)
        try:
            with self._lock:
                rows = self.conn.execute(
                    "SELECT f.id,f.text,f.kind,f.tags,f.created_at "
                    "FROM facts_fts JOIN facts f ON f.rowid = facts_fts.rowid "
                    "WHERE facts_fts MATCH ? LIMIT ?",
                    (fts_query, k),
                ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [
            Fact(id=r["id"], text=r["text"], kind=r["kind"],
                 tags=json.loads(r["tags"]), created_at=r["created_at"])
            for r in rows
        ]
