# Memory Layer — Design Spec

**Date:** 2026-04-18
**Parent:** `2026-04-18-jarvis-master-architecture.md`
**Status:** Draft for user review

## 1. Purpose

Give the orchestrator three complementary memories so it does not lose context across a single task, across a single day, or across the lifetime of the assistant:

| Layer | Lifespan | Store | Access pattern |
|-------|----------|-------|----------------|
| Short-term task state | minutes–hours | SQLite WAL | keyed reads/writes, fast |
| Semantic memory | forever | LanceDB | vector + metadata filter |
| Visible brain | forever | Obsidian vault (markdown) | filesystem + human-editable |

All three live on disk. No servers. No Docker. Survives reboot.

## 2. Store choices and why

- **SQLite (WAL mode)** — one file at `~/.jarvis/state.db`. Tables: `tasks`, `task_steps`, `tool_calls`, `kv`. Good enough for thousands of writes/sec, atomic, queryable. Replaces Redis.
- **LanceDB** — embedded columnar vector store. Native Apple Silicon, no server, Parquet-compatible. Collections: `facts`, `preferences`, `skills_index`, `conversations`. Embeddings from `bge-m3` (MLX) or `text-embedding-3-small` (API fallback).
- **Obsidian vault** — path configurable, defaults to `~/Obsidian/Jarvis`. Watched via `fsevents`. Markdown files become facts in LanceDB via an indexer; edits re-index on save.

## 3. Interfaces

One Python package `jarvis.memory` exposing three clients plus a unified facade:

```python
class Memory:
    short: ShortTermStore   # SQLite
    semantic: SemanticStore # LanceDB
    vault: VaultStore       # Obsidian

    def remember(self, text, *, kind, tags=None, source=None) -> str: ...
    def recall(self, query, *, k=8, kind=None, since=None) -> list[Recall]: ...
    def task(self, task_id) -> TaskHandle: ...   # short-term
```

- `remember` writes to semantic + optionally mirrors into the vault as a new note under `inbox/`.
- `recall` does hybrid: BM25 over SQLite FTS5 + vector over LanceDB, reranked, deduped against vault path.
- `TaskHandle` is the short-term context object the orchestrator threads through a single task run (current plan, steps done, pending approvals, last error).

## 4. Data flow per request

1. Orchestrator opens `Memory.task(id)` — loads or creates short-term state.
2. Before planning, calls `recall(user_prompt, k=12)` — pulls relevant facts/preferences/prior outcomes.
3. During execution, each tool call writes a row to `tool_calls` and, on completion, a summary to semantic via `remember(kind="outcome")`.
4. On task end, writes a markdown summary to `Obsidian/Jarvis/tasks/<date>-<slug>.md`. Vault watcher re-indexes.

## 5. Obsidian watcher

- Runs in-process as a thread.
- On `*.md` create/modify, parses frontmatter + body, computes embedding, upserts into LanceDB `facts` keyed by vault-relative path.
- On delete, removes the row.
- Debounced 500 ms per path.

## 6. Isolation & testability

Each store is constructible against a temp directory and has its own unit tests. The facade has integration tests that spin all three against `tmp_path`. No test touches `~/.jarvis` or the real vault.

## 7. Failure modes

- **LanceDB corrupted** → rebuild from SQLite + vault scan. A `jarvis memory rebuild-semantic` command.
- **SQLite locked** → WAL mode + 5 s busy timeout. Fatal after that; we log and exit the task (not the daemon).
- **Vault path missing** → degrade to SQLite + LanceDB only; emit warning to HUD.

## 8. Out of scope (v1)

- Encryption at rest (filesystem permissions suffice for single-user Mac).
- Multi-device sync (iCloud handles the vault; LanceDB/SQLite are machine-local by design).
- Time-travel queries on semantic store (LanceDB supports this; we just won't expose it yet).

## 9. Acceptance criteria

- `Memory().remember("I prefer dark mode", kind="preference")` persists across process restart.
- `Memory().recall("dark mode")` returns that fact with score > 0.7.
- Editing the markdown note created for that fact in Obsidian and saving it updates the LanceDB row within 1 s.
- **Throughput (single-call path):** 200 `remember()` + 200 `recall()` calls complete under 15 s cold on M1 Max. This is the real-world agent loop; LanceDB FFI floor is ~35 ms/call.
- **Throughput (bulk path):** 1000 facts via `SemanticStore.batch_upsert` complete under 2 s. Used by the rebuild-semantic CLI and any bulk ingest.

## 10. Resolved decisions

- **Embedding model:** local `bge-m3` via MLX by default (private, ~5 s cold start). Opt-in `text-embedding-3-small` API fallback for cold-start or when > 10k docs need bulk embedding.
- **Vault path:** fresh `~/Obsidian/Jarvis`. On first run, create a `Jarvis MOC.md` symlink inside the user's main vault pointing to `~/Obsidian/Jarvis/index.md` so navigation works from either side.
