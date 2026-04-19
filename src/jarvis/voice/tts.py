# src/jarvis/voice/tts.py
from __future__ import annotations
import os, struct
from typing import Protocol, runtime_checkable
from jarvis.voice.models import VoiceProfile

@runtime_checkable
class TTS(Protocol):
    def synthesize(self, text: str, *, profile: VoiceProfile | None = None) -> bytes: ...

def _minimal_wav_header(n_samples: int = 0, sample_rate: int = 16000) -> bytes:
    # 16-bit mono PCM WAV header for n_samples of silence.
    byte_rate = sample_rate * 2
    data_size = n_samples * 2
    return (
        b"RIFF" + struct.pack("<I", 36 + data_size) + b"WAVE" +
        b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, byte_rate, 2, 16) +
        b"data" + struct.pack("<I", data_size)
    )

class FakeTTS:
    def synthesize(self, text: str, *, profile: VoiceProfile | None = None) -> bytes:
        # deterministic: N samples of silence where N scales with text length
        n = max(1, len(text)) * 100
        return _minimal_wav_header(n) + (b"\x00" * (n * 2))

class RealXTTS:
    """Coqui TTS XTTS v2 scaffold. Activate with JARVIS_LIVE=1 + pip install -e '.[voice]'."""
    def __init__(self, model: str = "tts_models/multilingual/multi-dataset/xtts_v2"):
        self.model_name = model
        self._model = None

    def synthesize(self, text: str, *, profile: VoiceProfile | None = None) -> bytes:
        if os.environ.get("JARVIS_LIVE") != "1":
            raise NotImplementedError(
                "RealXTTS not active. Install Coqui TTS (pip install -e '.[voice]') and set "
                "JARVIS_LIVE=1, then replace this stub. XTTS v2 model_name: " + self.model_name
            )
        raise NotImplementedError("RealXTTS.synthesize not yet implemented")
