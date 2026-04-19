# src/jarvis/control/adapters/applescript.py
from __future__ import annotations
import os, subprocess
from jarvis.control.models import ActionResult

class RealAppleScript:
    """osascript subprocess wrapper. Live by default (no permission needed to run
    osascript, though scripts may request permissions)."""
    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout

    def run_script(self, script: str) -> ActionResult:
        if os.environ.get("JARVIS_LIVE") != "1":
            return ActionResult(ok=False, source="applescript",
                                reason="JARVIS_LIVE!=1 (dry by default)")
        try:
            r = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True, text=True, timeout=self.timeout,
            )
            if r.returncode != 0:
                return ActionResult(ok=False, source="applescript",
                                    reason=r.stderr.strip() or f"rc={r.returncode}")
            return ActionResult(ok=True, source="applescript",
                                output={"stdout": r.stdout.strip()})
        except subprocess.TimeoutExpired:
            return ActionResult(ok=False, source="applescript", reason="timeout")
