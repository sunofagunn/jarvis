# tests/voice/test_models.py
from datetime import datetime, timezone
from jarvis.voice.models import AudioClip, Transcript, VoiceProfile, CaptureEvent

def test_audio_clip_defaults():
    c = AudioClip(id="c1", path="c1.wav", duration_s=3.0, sample_rate=16000,
                  captured_at=datetime.now(timezone.utc))
    assert c.kept is True and c.snr_db is None

def test_transcript_defaults():
    t = Transcript(id="t1", text="hello")
    assert t.language == "en" and t.confidence == 0.0

def test_voice_profile_fields():
    p = VoiceProfile(id="p1", built_at=datetime.now(timezone.utc),
                     source_clip_ids=["c1"], embedding_path="/tmp/x.npy",
                     sample_hours=0.5)
    assert p.sample_hours == 0.5 and p.source_clip_ids == ["c1"]

def test_capture_event_kinds():
    for kind in ("speech_start", "speech_end", "silence", "error"):
        e = CaptureEvent(kind=kind, at=datetime.now(timezone.utc))
        assert e.kind == kind

def test_capture_event_with_error():
    e = CaptureEvent(kind="error", at=datetime.now(timezone.utc),
                     error="mic denied")
    assert e.error == "mic denied"
