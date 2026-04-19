# src/jarvis/control/adapters/browser.py
from __future__ import annotations
import os
from jarvis.control.models import ActionResult, BrowserCommand

class RealBrowser:
    """Browser-Use adapter (persistent Playwright session). Not wired; runs dry
    unless JARVIS_LIVE=1 and browser-use is installed."""
    def run(self, cmd: BrowserCommand) -> ActionResult:
        if os.environ.get("JARVIS_LIVE") != "1":
            return ActionResult(ok=False, source="browser",
                                reason="JARVIS_LIVE!=1 (dry by default)")
        return ActionResult(
            ok=False, source="browser",
            reason="RealBrowser not wired yet. pip install browser-use and implement run().",
        )
