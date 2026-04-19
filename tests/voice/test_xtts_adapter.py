# tests/voice/test_xtts_adapter.py
import os, pytest
from datetime import datetime, timezone
from jarvis.voice.models import VoiceProfile
from jarvis.voice.tts import RealXTTS, XTTSEngine, _minimal_wav_header

class _FakeEngine:
    def __init__(self, *, audio=b"\x00\x01\x02"):
        self.audio = audio
        self.calls: list[dict] = []
    def synthesize_wav(self, text: str, *, speaker_embedding_path=None,
                       language="en") -> bytes:
        self.calls.append({"text": text, "embedding": speaker_embedding_path, "language": language})
        return _minimal_wav_header(len(self.audio)) + self.audio

def test_injected_engine_returns_wav_bytes():
    tts = RealXTTS(engine=_FakeEngine(audio=b"\x10" * 100))
    out = tts.synthesize("hello there")
    assert isinstance(out, bytes) and out.startswith(b"RIFF")

def test_profile_embedding_forwarded():
    eng = _FakeEngine()
    tts = RealXTTS(engine=eng)
    prof = VoiceProfile(id="p1", built_at=datetime.now(timezone.utc),
                        source_clip_ids=[], embedding_path="/tmp/emb.npy",
                        sample_hours=1.0)
    tts.synthesize("hi", profile=prof)
    assert eng.calls[0]["embedding"] == "/tmp/emb.npy"

def test_no_profile_yields_default_voice():
    eng = _FakeEngine()
    RealXTTS(engine=eng).synthesize("hi")
    assert eng.calls[0]["embedding"] is None

def test_language_option_forwarded():
    eng = _FakeEngine()
    RealXTTS(engine=eng, language="hi").synthesize("namaste")
    assert eng.calls[0]["language"] == "hi"

def test_default_engine_gated_without_live(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    tts = RealXTTS()
    with pytest.raises(NotImplementedError) as exc:
        tts.synthesize("x")
    assert "JARVIS_LIVE" in str(exc.value)

def test_default_engine_gated_without_coqui(monkeypatch):
    monkeypatch.setenv("JARVIS_LIVE", "1")
    tts = RealXTTS(_coqui_available=False)
    with pytest.raises(NotImplementedError) as exc:
        tts.synthesize("x")
    msg = str(exc.value).lower()
    assert "coqui" in msg or "tts" in msg

@pytest.mark.live
def test_live_smoke_xtts():
    if os.environ.get("JARVIS_LIVE") != "1":
        pytest.skip("JARVIS_LIVE not set")
    try:
        from TTS.api import TTS as _  # noqa: F401
    except ImportError:
        pytest.skip("Coqui TTS not installed (pip install -e '.[voice]')")
    pytest.skip("live xtts smoke requires downloaded model (~1.8GB)")
