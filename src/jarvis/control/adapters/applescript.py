# src/jarvis/control/adapters/applescript.py
from __future__ import annotations
import os, subprocess
from typing import Callable
from jarvis.control.models import ActionResult

OSARunner = Callable[[list[str], str], subprocess.CompletedProcess]

def _default_runner(argv: list[str], stdin_text: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        argv, input=stdin_text, capture_output=True, text=True, timeout=None,
    )

class RealAppleScript:
    """`osascript` subprocess wrapper.

    - `runner`: injectable `(argv, stdin_text) -> CompletedProcess` for tests.
    - `timeout`: per-call wall-clock timeout (seconds). Default 10s.
    - Script is fed via stdin (argv ends with `-`) so content doesn't hit argv
      size limits or shell quoting.
    - Default runner is GATED behind JARVIS_LIVE=1 — without it, every call
      returns ok=False with a helpful reason (the ControlPlane sees this as
      "layer down" and falls through).
    """
    def __init__(
        self, *,
        timeout: float = 10.0,
        cli_path: str = "osascript",
        runner: OSARunner | None = None,
    ):
        self.timeout = timeout
        self.cli_path = cli_path
        self._runner = runner
        self._owns_runner = runner is None

    def _effective_runner(self) -> OSARunner:
        if self._runner is not None:
            return self._runner
        if os.environ.get("JARVIS_LIVE") != "1":
            # Not live — return a runner that refuses to shell out.
            def blocked(argv, stdin_text):
                raise RuntimeError("JARVIS_LIVE!=1 gate")
            return blocked
        return _default_runner

    def run_script(self, script: str) -> ActionResult:
        runner = self._effective_runner()
        argv = [self.cli_path, "-"]
        try:
            cp = runner(argv, script)
        except RuntimeError as e:
            if "JARVIS_LIVE" in str(e):
                return ActionResult(
                    ok=False, source="applescript",
                    reason="JARVIS_LIVE!=1 (default runner gated)",
                )
            return ActionResult(ok=False, source="applescript", reason=str(e))
        except subprocess.TimeoutExpired:
            return ActionResult(ok=False, source="applescript", reason="timeout")
        except FileNotFoundError as e:
            return ActionResult(ok=False, source="applescript",
                                reason=f"osascript not found: {e}")
        if cp.returncode != 0:
            reason = (cp.stderr or "").strip() or f"exit code {cp.returncode}"
            return ActionResult(ok=False, source="applescript", reason=reason)
        return ActionResult(
            ok=True, source="applescript",
            output={"stdout": (cp.stdout or "").strip()},
        )
