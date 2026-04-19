# tests/voice/test_mic_adapter.py
import os, pytest
from datetime import datetime, timezone
from pathlib import Path
from jarvis.voice.capture import RealMic, MicEngine
from jarvis.voice.models import AudioClip


class _FakeEngine:
    def __init__(self, *, clips_to_yield=2):
        self.n = clips_to_yield
        self.started = False
        self.stopped = False
    def start(self): self.started = True
    def stop(self): self.stopped = True
    def utterances(self, max_clips=-1):
        self.started = True
        n = self.n if max_clips < 0 else min(self.n, max_clips)
        for i in range(n):
            yield AudioClip(id=f"live_{i}", path=f"live_{i}.wav",
                            duration_s=1.5, sample_rate=16000,
                            captured_at=datetime.now(timezone.utc),
                            snr_db=22.0, vad_ratio=0.85)


def test_injected_engine_yields_clips():
    eng = _FakeEngine(clips_to_yield=3)
    m = RealMic(engine=eng)
    m.start()
    assert eng.started
    clips = list(m.clips_stream(max_clips=3))
    assert len(clips) == 3 and clips[0].id == "live_0"
    m.stop()
    assert eng.stopped

def test_max_clips_respected():
    eng = _FakeEngine(clips_to_yield=10)
    m = RealMic(engine=eng)
    m.start()
    clips = list(m.clips_stream(max_clips=2))
    assert len(clips) == 2
    m.stop()

def test_default_engine_gated_without_live(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    m = RealMic()
    with pytest.raises(NotImplementedError) as exc:
        m.start()
    assert "JARVIS_LIVE" in str(exc.value)

def test_default_engine_gated_without_deps(monkeypatch):
    monkeypatch.setenv("JARVIS_LIVE", "1")
    m = RealMic(_deps_available=False)
    with pytest.raises(NotImplementedError) as exc:
        m.start()
    msg = str(exc.value).lower()
    assert "sounddevice" in msg or "webrtcvad" in msg or "[voice]" in msg

@pytest.mark.live
def test_live_smoke_mic():
    if os.environ.get("JARVIS_LIVE") != "1":
        pytest.skip("JARVIS_LIVE not set")
    try:
        import sounddevice as _sd  # noqa: F401
        import webrtcvad as _vad  # noqa: F401
    except ImportError:
        pytest.skip("sounddevice/webrtcvad not installed")
    pytest.skip("live mic test requires microphone permission + human input")
