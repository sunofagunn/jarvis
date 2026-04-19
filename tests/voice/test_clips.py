# tests/voice/test_clips.py
from datetime import datetime, timedelta, timezone
import struct
from jarvis.voice.clips import ClipStore
from jarvis.voice.models import AudioClip

def _wav(n_samples: int = 100, sr: int = 16000) -> bytes:
    # reuse minimal header
    from jarvis.voice.tts import _minimal_wav_header
    return _minimal_wav_header(n_samples, sr) + b"\x00" * (n_samples * 2)

def _clip(id, *, snr=20.0, vad=0.8, kept=True):
    return AudioClip(id=id, path=id + ".wav", duration_s=1.0, sample_rate=16000,
                     captured_at=datetime.now(timezone.utc),
                     snr_db=snr, vad_ratio=vad, kept=kept)

def test_save_then_get(tmp_path):
    store = ClipStore(db_path=tmp_path / "s.db", clips_root=tmp_path / "clips")
    c = _clip("c1")
    store.save(c, _wav())
    got = store.get("c1")
    assert got and got.id == "c1"
    assert (tmp_path / "clips" / "c1.wav").exists()

def test_list_kept_filters_by_snr_and_vad(tmp_path):
    store = ClipStore(db_path=tmp_path / "s.db", clips_root=tmp_path / "clips")
    store.save(_clip("c1", snr=25, vad=0.9), _wav())
    store.save(_clip("c2", snr=5, vad=0.9), _wav())   # below SNR threshold
    store.save(_clip("c3", snr=25, vad=0.3), _wav())  # below VAD threshold
    kept = store.list_kept(min_snr_db=10.0, min_vad_ratio=0.6)
    ids = {c.id for c in kept}
    assert ids == {"c1"}

def test_top_clean_orders_by_snr(tmp_path):
    store = ClipStore(db_path=tmp_path / "s.db", clips_root=tmp_path / "clips")
    store.save(_clip("low", snr=12, vad=0.8), _wav())
    store.save(_clip("high", snr=28, vad=0.8), _wav())
    store.save(_clip("mid", snr=18, vad=0.8), _wav())
    top = store.top_clean(n=2)
    assert [c.id for c in top] == ["high", "mid"]

def test_mark_deleted_hides_clip(tmp_path):
    store = ClipStore(db_path=tmp_path / "s.db", clips_root=tmp_path / "clips")
    store.save(_clip("c1"), _wav())
    store.mark_deleted("c1")
    assert store.list_kept() == []
    # but get() still returns it with kept=False
    assert store.get("c1").kept is False
