# src/jarvis/voice/reinforce.py
from __future__ import annotations
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from jarvis.voice.clips import ClipStore
from jarvis.voice.models import VoiceProfile

class VoiceProfileBuilder:
    """Builds a speaker embedding from the cleanest N clips.

    Real implementation would call into XTTS's speaker encoder. This version
    computes a deterministic hash-based pseudo-embedding from each clip's
    wav bytes and averages them — shape is correct, values are stable for
    tests, and real XTTS drop-in replaces only `_embed_clip_wav`.
    """

    def build(
        self, *,
        clips_root: Path | str,
        profile_root: Path | str,
        clip_store: ClipStore,
        stt=None,
        top_n: int = 30,
        dim: int = 512,
    ) -> VoiceProfile:
        profile_root = Path(profile_root)
        profile_root.mkdir(parents=True, exist_ok=True)
        clips_root = Path(clips_root)

        top = clip_store.top_clean(n=top_n)
        if not top:
            emb = np.zeros(dim, dtype=np.float32)
            source_ids: list[str] = []
            sample_hours = 0.0
        else:
            vecs = []
            source_ids = []
            for c in top:
                wav_path = clips_root / c.path
                if not wav_path.exists():
                    continue
                vecs.append(self._embed_clip_wav(wav_path.read_bytes(), dim=dim))
                source_ids.append(c.id)
            emb = np.stack(vecs).mean(axis=0).astype(np.float32) if vecs else np.zeros(dim, dtype=np.float32)
            sample_hours = sum(c.duration_s for c in top if c.id in source_ids) / 3600.0

        emb_path = profile_root / "speaker_embedding.npy"
        np.save(emb_path, emb)

        pid = "vp_" + hashlib.sha1(emb.tobytes()).hexdigest()[:12]
        return VoiceProfile(
            id=pid,
            built_at=datetime.now(timezone.utc),
            source_clip_ids=source_ids,
            embedding_path=str(emb_path),
            sample_hours=sample_hours,
        )

    def _embed_clip_wav(self, wav_bytes: bytes, *, dim: int) -> np.ndarray:
        # Deterministic pseudo-embedding for tests. Real impl uses XTTS speaker encoder.
        h = hashlib.sha256(wav_bytes).digest()
        raw = np.frombuffer((h * ((dim // len(h)) + 1))[:dim], dtype=np.uint8)
        v = (raw.astype(np.float32) - 127.5) / 127.5
        n = np.linalg.norm(v) or 1.0
        return v / n
