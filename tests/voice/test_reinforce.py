# tests/voice/test_reinforce.py
from datetime import datetime, timezone
from pathlib import Path
from jarvis.voice.clips import ClipStore
from jarvis.voice.models import AudioClip
from jarvis.voice.reinforce import VoiceProfileBuilder
from jarvis.voice.tts import _minimal_wav_header

def _clip(id, *, dur=10.0, snr=20.0):
    return AudioClip(id=id, path=id + ".wav", duration_s=dur, sample_rate=16000,
                     captured_at=datetime.now(timezone.utc),
                     snr_db=snr, vad_ratio=0.8)

def _wav(n=1000):
    return _minimal_wav_header(n) + b"\x00" * (n * 2)

def test_build_creates_profile(tmp_path):
    store = ClipStore(db_path=tmp_path / "s.db", clips_root=tmp_path / "clips")
    for i in range(3):
        store.save(_clip(f"c{i}", dur=30.0, snr=20+i), _wav())
    profile = VoiceProfileBuilder().build(
        clips_root=tmp_path / "clips",
        profile_root=tmp_path / "profile",
        clip_store=store, top_n=3,
    )
    assert Path(profile.embedding_path).exists()
    assert profile.sample_hours == (3 * 30.0) / 3600.0
    assert len(profile.source_clip_ids) == 3

def test_build_respects_top_n(tmp_path):
    store = ClipStore(db_path=tmp_path / "s.db", clips_root=tmp_path / "clips")
    for i in range(5):
        store.save(_clip(f"c{i}", dur=10.0, snr=10+i), _wav())
    profile = VoiceProfileBuilder().build(
        clips_root=tmp_path / "clips",
        profile_root=tmp_path / "profile",
        clip_store=store, top_n=2,
    )
    assert len(profile.source_clip_ids) == 2

def test_build_with_no_clips_still_produces_default(tmp_path):
    store = ClipStore(db_path=tmp_path / "s.db", clips_root=tmp_path / "clips")
    profile = VoiceProfileBuilder().build(
        clips_root=tmp_path / "clips",
        profile_root=tmp_path / "profile",
        clip_store=store, top_n=3,
    )
    assert profile.sample_hours == 0.0
    assert profile.source_clip_ids == []
    # embedding file should still be written (empty/placeholder)
    from pathlib import Path
    assert Path(profile.embedding_path).exists()
