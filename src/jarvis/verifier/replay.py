from __future__ import annotations
from pathlib import Path
from typing import Iterable
from jarvis.verifier.models import ToolCall

class ReplayLog:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path_for(self, call: ToolCall) -> Path:
        return self.root / f"{call.ts.strftime('%Y-%m-%d')}.jsonl"

    def append(self, call: ToolCall) -> None:
        p = self._path_for(call)
        try:
            with p.open("a", encoding="utf-8") as f:
                f.write(call.model_dump_json() + "\n")
        except OSError as e:
            import sys
            print(f"[replay] write failed: {e}", file=sys.stderr)

    def _iter_all(self) -> Iterable[ToolCall]:
        for path in sorted(self.root.glob("*.jsonl"), reverse=True):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in reversed(lines):
                if not line.strip():
                    continue
                try:
                    yield ToolCall.model_validate_json(line)
                except Exception:
                    continue

    def recent(self, n: int = 50) -> list[ToolCall]:
        out: list[ToolCall] = []
        for c in self._iter_all():
            out.append(c)
            if len(out) >= n:
                break
        return out

    def by_task(self, task_id: str, n: int = 50) -> list[ToolCall]:
        out: list[ToolCall] = []
        for c in self._iter_all():
            if c.task_id == task_id:
                out.append(c)
            if len(out) >= n:
                break
        return out

    def undo_last(self) -> ToolCall | None:
        for c in self._iter_all():
            if c.ok and c.undo_available:
                return c
        return None
