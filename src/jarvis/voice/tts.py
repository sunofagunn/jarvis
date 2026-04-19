# src/jarvis/voice/tts.py
from __future__ import annotations
import os, struct
from typing import Protocol, runtime_checkable
from jarvis.voice.models import VoiceProfile


def _minimal_wav_header(n_samples: int = 0, sample_rate: int = 16000) -> bytes:
    byte_rate = sample_rate * 2
    data_size = n_samples * 2
    return (
        b"RIFF" + struct.pack("<I", 36 + data_size) + b"WAVE" +
        b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, byte_rate, 2, 16) +
        b"data" + struct.pack("<I", data_size)
    )


@runtime_checkable
class XTTSEngine(Protocol):
    def synthesize_wav(self, text: str, *,
                       speaker_embedding_path: str | None = None,
                       language: str = "en") -> bytes: ...


class TTS(Protocol):
    def synthesize(self, text: str, *, profile: VoiceProfile | None = None) -> bytes: ...


class FakeTTS:
    def synthesize(self, text: str, *, profile: VoiceProfile | None = None) -> bytes:
        n = max(1, len(text)) * 100
        return _minimal_wav_header(n) + (b"\x00" * (n * 2))


def _try_import_coqui() -> bool:
    try:
        from TTS.api import TTS as _  # noqa: F401
        return True
    except Exception:
        return False


class _DummyXTTSEngine:
    def __init__(self, *, live: bool, coqui_available: bool):
        self._live = live
        self._coqui = coqui_available
    def synthesize_wav(self, text, *, speaker_embedding_path=None, language="en") -> bytes:
        if not self._live:
            raise NotImplementedError(
                "RealXTTS default engine is gated. Set JARVIS_LIVE=1 to use "
                "Coqui TTS XTTS v2, or inject engine= for tests."
            )
        if not self._coqui:
            raise NotImplementedError(
                "Coqui TTS is not installed. Install via: pip install -e '.[voice]'"
            )
        raise NotImplementedError(
            "RealXTTS live synthesize_wav not yet wired. Implement the "
            "TTS(model_name='tts_models/multilingual/multi-dataset/xtts_v2').tts_to_file(...) call here."
        )


class RealXTTS:
    """Coqui TTS XTTS v2 adapter behind an engine seam."""
    def __init__(
        self, *,
        model: str = "tts_models/multilingual/multi-dataset/xtts_v2",
        language: str = "en",
        engine: XTTSEngine | None = None,
        _coqui_available: bool | None = None,
    ):
        self.model_name = model
        self.language = language
        live = os.environ.get("JARVIS_LIVE") == "1"
        coqui = (_coqui_available if _coqui_available is not None
                 else _try_import_coqui())
        self._engine = engine or _DummyXTTSEngine(live=live, coqui_available=coqui)

    def synthesize(self, text: str, *, profile: VoiceProfile | None = None) -> bytes:
        emb = profile.embedding_path if profile else None
        return self._engine.synthesize_wav(text, speaker_embedding_path=emb,
                                            language=self.language)
