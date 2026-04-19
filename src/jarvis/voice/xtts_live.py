"""Live XTTSEngine backed by Coqui TTS XTTS v2.

Loads lazily on first call; first call downloads ~1.8 GB of model weights.
After that, subsequent calls are fast (~1-3s on M1 Max for short phrases).

Voice cloning: pass `speaker_embedding_path` pointing to a reference .wav
file of the user's voice (roughly 6-30 seconds of clean speech). XTTS v2
extracts the speaker embedding internally and synthesizes in that voice.
"""
from __future__ import annotations
import io
import wave
from pathlib import Path


class XTTSLiveEngine:
    """Coqui TTS XTTS v2 engine.

    Accepts either a pre-extracted speaker embedding (.npy, future) OR a
    reference WAV file at `speaker_embedding_path`. Currently uses the WAV
    path since XTTS v2's Python API takes a speaker_wav argument, not a
    raw embedding.
    """

    def __init__(
        self,
        model: str = "tts_models/multilingual/multi-dataset/xtts_v2",
        device: str = "cpu",
    ):
        self.model_name = model
        self.device = device
        self._tts = None

    def _ensure_loaded(self):
        if self._tts is None:
            from TTS.api import TTS
            # progress_bar=False keeps demo output clean
            self._tts = TTS(self.model_name, progress_bar=False).to(self.device)

    def synthesize_wav(
        self,
        text: str,
        *,
        speaker_embedding_path: str | None = None,
        language: str = "en",
    ) -> bytes:
        self._ensure_loaded()

        # XTTS needs a reference speaker_wav for voice cloning.
        # If no profile provided, use a built-in default voice from the
        # model's bundled speakers.
        speaker_wav = None
        default_speaker = None
        if speaker_embedding_path:
            # If the path points to an .npy (pre-extracted embedding), we'd
            # need a custom code path. For v1, the profile stores the raw
            # reference wav path (or we resolve it from the profile root).
            p = Path(speaker_embedding_path)
            # If the given path is the .npy embedding, look next to it for
            # a reference.wav (dropped during enrollment).
            if p.suffix == ".npy":
                ref_wav = p.parent / "reference.wav"
                if ref_wav.exists():
                    speaker_wav = str(ref_wav)
            elif p.suffix in (".wav", ".aiff", ".mp3"):
                speaker_wav = str(p)

        if speaker_wav is None:
            # Fall back to a bundled default voice. XTTS v2 ships with a
            # list of built-in speakers we can pick from.
            try:
                names = getattr(self._tts, "speakers", None) or []
                if names:
                    default_speaker = names[0]
            except Exception:
                pass

        # XTTS API returns a list of samples (float audio @ 24000Hz).
        kwargs: dict = {"text": text, "language": language}
        if speaker_wav:
            kwargs["speaker_wav"] = speaker_wav
        elif default_speaker:
            kwargs["speaker"] = default_speaker

        audio_floats = self._tts.tts(**kwargs)  # list[float] at ~24k
        return self._floats_to_wav(audio_floats, sample_rate=24000)

    @staticmethod
    def _floats_to_wav(audio_floats, sample_rate: int = 24000) -> bytes:
        """Convert float audio (range -1..1) to 16-bit PCM WAV bytes."""
        import numpy as np
        arr = np.asarray(audio_floats, dtype=np.float32)
        # Clip and convert to int16
        arr = np.clip(arr, -1.0, 1.0)
        arr16 = (arr * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)   # 16-bit
            w.setframerate(sample_rate)
            w.writeframes(arr16.tobytes())
        return buf.getvalue()
