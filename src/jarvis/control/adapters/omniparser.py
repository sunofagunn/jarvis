# src/jarvis/control/adapters/omniparser.py
from __future__ import annotations
import os
from pathlib import Path
from typing import Protocol, runtime_checkable
from jarvis.control.adapters.base import DetectedElement, OmniParserUnavailable
from jarvis.control.models import Rect


@runtime_checkable
class OmniEngine(Protocol):
    def detect_in_image(self, png_bytes: bytes) -> list[dict]: ...


def _weights_exist() -> bool:
    return (Path.home() / ".jarvis" / "models" / "omniparser-v2").exists()


class _DummyOmniEngine:
    def __init__(self, *, live: bool, weights_present: bool):
        self._live = live
        self._weights = weights_present
    def detect_in_image(self, png_bytes: bytes) -> list[dict]:
        if not self._live:
            raise OmniParserUnavailable(
                "JARVIS_LIVE!=1 (visual fallback gated). Set JARVIS_LIVE=1 to enable."
            )
        if not self._weights:
            raise OmniParserUnavailable(
                "OmniParser V2 weights missing. Download from Hugging Face to "
                "~/.jarvis/models/omniparser-v2 (microsoft/OmniParser-v2.0)."
            )
        raise OmniParserUnavailable(
            "RealOmniParser live detect_in_image not yet wired. Implement the "
            "model load + forward pass here; keep it lazy."
        )


class RealOmniParser:
    """OmniParser V2 visual grounder behind an engine seam.

    Engine raises OmniParserUnavailable when it can't act; the adapter maps ALL
    engine exceptions into OmniParserUnavailable so the control plane's
    fall-through chain can treat the layer as down consistently.
    """
    def __init__(
        self, *,
        engine: OmniEngine | None = None,
        _weights_present: bool | None = None,
    ):
        live = os.environ.get("JARVIS_LIVE") == "1"
        weights = (_weights_present if _weights_present is not None
                   else _weights_exist())
        self._engine = engine or _DummyOmniEngine(live=live, weights_present=weights)

    def detect(self, screenshot: bytes) -> list[DetectedElement]:
        try:
            raw = self._engine.detect_in_image(screenshot)
        except OmniParserUnavailable:
            raise
        except Exception as e:
            raise OmniParserUnavailable(str(e)) from e
        out: list[DetectedElement] = []
        for d in raw:
            box = d.get("box") or {}
            out.append(DetectedElement(
                label=d.get("label", ""),
                box=Rect(**box) if isinstance(box, dict) else box,
                confidence=float(d.get("confidence", 0.0)),
            ))
        return out
