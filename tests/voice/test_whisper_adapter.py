# tests/voice/test_whisper_adapter.py
import os, pytest
from datetime import datetime, timezone
from jarvis.voice.models import AudioClip
from jarvis.voice.stt import RealWhisper, WhisperEngine

def _clip(cid="c1", path="c1.wav"):
    return AudioClip(id=cid, path=path, duration_s=2.0, sample_rate=16000,
                     captured_at=datetime.now(timezone.utc))

class _FakeEngine:
    def __init__(self, *, text="fake", confidence=0.9, language="en"):
        self.text = text; self.confidence = confidence; self.language = language
        self.calls = []
    def transcribe_file(self, path: str, *, language: str | None = None):
        self.calls.append({"path": path, "language": language})
        return {"text": self.text, "confidence": self.confidence, "language": self.language}

def test_injected_engine_happy_path():
    eng = _FakeEngine(text="hello world")
    w = RealWhisper(engine=eng)
    t = w.transcribe(_clip())
    assert t.text == "hello world" and t.clip_id == "c1"
    assert t.language == "en" and 0 < t.confidence <= 1
    assert eng.calls and eng.calls[0]["path"].endswith("c1.wav")

def test_injected_engine_exception_fails_gracefully():
    class Bad:
        def transcribe_file(self, path, *, language=None): raise RuntimeError("model crashed")
    w = RealWhisper(engine=Bad())
    with pytest.raises(RuntimeError):
        # STT protocol returns a Transcript, but we surface exceptions so the
        # caller (VoiceLoop) can decide. Explicit: adapter re-raises.
        w.transcribe(_clip())

def test_default_engine_gated_without_live(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    w = RealWhisper()
    with pytest.raises(NotImplementedError) as exc:
        w.transcribe(_clip())
    assert "JARVIS_LIVE" in str(exc.value)

def test_default_engine_gated_without_faster_whisper(monkeypatch):
    monkeypatch.setenv("JARVIS_LIVE", "1")
    w = RealWhisper(_faster_whisper_available=False)
    with pytest.raises(NotImplementedError) as exc:
        w.transcribe(_clip())
    msg = str(exc.value).lower()
    assert "faster-whisper" in msg or "faster_whisper" in msg

def test_language_forwarded():
    eng = _FakeEngine()
    w = RealWhisper(engine=eng, language="hi")
    w.transcribe(_clip())
    assert eng.calls[0]["language"] == "hi"

def test_model_name_accessible():
    w = RealWhisper(model="medium.en")
    assert w.model_name == "medium.en"

@pytest.mark.live
def test_live_smoke_whisper():
    if os.environ.get("JARVIS_LIVE") != "1":
        pytest.skip("JARVIS_LIVE not set")
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        pytest.skip("faster-whisper not installed (pip install -e '.[voice]')")
    # Live test needs a real clip file; skip if absent.
    import os as _os, tempfile
    # ... actual live transcription test lives with the user's own audio
    pytest.skip("live test requires a real audio file; document-only smoke")
