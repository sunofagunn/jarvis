# tests/control/test_omniparser_adapter.py
import os, pytest
from jarvis.control.adapters.omniparser import RealOmniParser, OmniEngine
from jarvis.control.adapters.base import OmniParserUnavailable
from jarvis.control.models import Rect


class _FakeEngine:
    def __init__(self, *, detections: list[dict] | None = None):
        self.detections = detections or []
        self.calls = 0
    def detect_in_image(self, png_bytes: bytes) -> list[dict]:
        self.calls += 1
        return self.detections


def test_injected_engine_returns_detections():
    eng = _FakeEngine(detections=[
        {"label": "Send", "box": {"x":100,"y":100,"w":50,"h":30}, "confidence":0.92},
        {"label": "Cancel", "box": {"x":200,"y":100,"w":50,"h":30}, "confidence":0.80},
    ])
    omni = RealOmniParser(engine=eng)
    out = omni.detect(b"PNGBYTES")
    assert len(out) == 2
    assert out[0].label == "Send" and out[0].confidence == 0.92
    assert out[0].box.w == 50

def test_empty_detections():
    omni = RealOmniParser(engine=_FakeEngine(detections=[]))
    assert omni.detect(b"x") == []

def test_engine_exception_raises_unavailable():
    class Bad:
        def detect_in_image(self, png_bytes): raise RuntimeError("CUDA OOM")
    omni = RealOmniParser(engine=Bad())
    with pytest.raises(OmniParserUnavailable) as exc:
        omni.detect(b"x")
    assert "CUDA OOM" in str(exc.value) or "oom" in str(exc.value).lower()

def test_default_engine_raises_unavailable_without_live(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    omni = RealOmniParser()
    with pytest.raises(OmniParserUnavailable) as exc:
        omni.detect(b"x")
    assert "JARVIS_LIVE" in str(exc.value)

def test_default_engine_raises_unavailable_without_weights(monkeypatch):
    monkeypatch.setenv("JARVIS_LIVE", "1")
    omni = RealOmniParser(_weights_present=False)
    with pytest.raises(OmniParserUnavailable) as exc:
        omni.detect(b"x")
    msg = str(exc.value).lower()
    assert "weights" in msg or "huggingface" in msg or "download" in msg

@pytest.mark.live
def test_live_smoke_omniparser():
    if os.environ.get("JARVIS_LIVE") != "1":
        pytest.skip("JARVIS_LIVE not set")
    from pathlib import Path
    weights = Path.home() / ".jarvis" / "models" / "omniparser-v2"
    if not weights.exists():
        pytest.skip("OmniParser weights not present")
    pytest.skip("live omni smoke requires a real screenshot + weights (~400MB)")
