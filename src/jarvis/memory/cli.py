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
