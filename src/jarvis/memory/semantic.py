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
