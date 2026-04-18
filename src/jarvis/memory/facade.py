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
        self._vault_started = False
        if autostart_watcher:
            self.vault.start()
            self._vault_started = True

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
        bm_recalls = [Recall(fact=f, score=0.7, source="bm25") for f in bm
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
            if self._vault_started:
                self.vault.stop()
        except Exception:
            pass
        try:
            self.semantic.compact()
        except Exception:
            pass
        finally:
            self.short.close()
