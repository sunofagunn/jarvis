# src/jarvis/hud/cli.py
from __future__ import annotations
import argparse, sys, threading, time
from jarvis.hud.protocol import Event

class HeadlessClient:
    """Collects events to stdout; reads JSON commands from stdin."""
    def __init__(self, stream=None, *, max_buffer: int = 500):
        self.stream = stream or sys.stdout
        self._buf: list[str] = []
        self._max = max_buffer
        self._lock = threading.Lock()

    def emit(self, evt: Event) -> None:
        line = evt.model_dump_json()
        with self._lock:
            self._buf.append(line)
            if len(self._buf) > self._max:
                self._buf = self._buf[-self._max:]
        try:
            self.stream.write(line + "\n"); self.stream.flush()
        except Exception:
            pass

    def render_recent(self, n: int = 50) -> str:
        with self._lock:
            return "\n".join(self._buf[-n:])

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jarvis-hud")
    ap.add_argument("--headless", action="store_true",
                    help="Run headless; print events to stdout, read commands from stdin")
    args = ap.parse_args(argv)
    if args.headless:
        print("jarvis-hud headless mode. Wire bridge externally and pipe events into this process.")
        # The bridge is configured by the top-level app; this command is a smoke-level entry.
        return 0
    # non-headless will launch the WS server (done via `jarvis hud serve` in a follow-up)
    print("use --headless; WS launcher coming in follow-up")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
