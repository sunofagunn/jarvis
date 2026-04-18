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
        try:
            return str(p.resolve().relative_to(self.root.resolve()))
        except ValueError:
            import os
            return os.path.relpath(str(p), str(self.root))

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
