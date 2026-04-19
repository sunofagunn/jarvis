# tests/voice/test_fakes.py
from datetime import datetime, timezone
from jarvis.voice.models import AudioClip, Transcript, VoiceProfile
from jarvis.voice.stt import FakeSTT, RealWhisper
from jarvis.voice.tts import FakeTTS, RealXTTS
from jarvis.voice.capture import FakeMic, RealMic

def _clip(id="c1", text_hint=""):
    return AudioClip(id=id, path=id + ".wav", duration_s=2.0,
                     sample_rate=16000,
                     captured_at=datetime.now(timezone.utc))

def test_fake_stt_canned():
    stt = FakeSTT(canned={"c1": "hello world"})
    t = stt.transcribe(_clip("c1"))
    assert t.text == "hello world" and t.clip_id == "c1"

def test_fake_stt_fallback():
    stt = FakeSTT(default_text="...")
    t = stt.transcribe(_clip("cX"))
    assert t.text == "..."

def test_fake_tts_returns_bytes():
    tts = FakeTTS()
    out = tts.synthesize("hi")
    assert isinstance(out, bytes) and len(out) > 0

def test_fake_mic_yields_clips():
    mic = FakeMic(clips=[_clip("c1"), _clip("c2")])
    mic.start()
    got = [c for c in mic.clips_stream(max_clips=2)]
    assert [c.id for c in got] == ["c1", "c2"]
    mic.stop()

def test_real_whisper_scaffold_raises_without_live():
    import pytest
    with pytest.raises(NotImplementedError) as e:
        RealWhisper().transcribe(_clip())
    assert "whisper" in str(e.value).lower()

def test_real_xtts_scaffold_raises_without_live():
    import pytest
    with pytest.raises(NotImplementedError) as e:
        RealXTTS().synthesize("hi")
    assert "xtts" in str(e.value).lower() or "coqui" in str(e.value).lower()

def test_real_mic_scaffold_raises_without_live():
    import pytest
    with pytest.raises(NotImplementedError):
        RealMic().start()
