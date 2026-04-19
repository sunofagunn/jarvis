# src/jarvis/control/adapters/omniparser.py
from __future__ import annotations
import os
from jarvis.control.adapters.base import DetectedElement, OmniParserUnavailable

class RealOmniParser:
    """Lazy-loaded OmniParser V2 visual grounder. Falls through to
    OmniParserUnavailable if the model can't load."""
    def __init__(self):
        self._model = None

    def _load(self):
        if os.environ.get("JARVIS_LIVE") != "1":
            raise OmniParserUnavailable("JARVIS_LIVE!=1 (dry by default)")
        try:
            # Real impl: from omniparser import load_v2; self._model = load_v2(...)
            raise OmniParserUnavailable(
                "RealOmniParser not wired yet. Install OmniParser weights to "
                "~/.jarvis/models/omniparser-v2 and implement _load()."
            )
        except Exception as e:
            raise OmniParserUnavailable(str(e)) from e

    def detect(self, screenshot: bytes) -> list[DetectedElement]:
        if self._model is None:
            self._load()
        raise OmniParserUnavailable("not implemented")
