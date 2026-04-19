# src/jarvis/voice/stt.py
from __future__ import annotations
import os
from typing import Protocol, runtime_checkable
from jarvis.voice.models import AudioClip, Transcript

@runtime_checkable
class STT(Protocol):
    def transcribe(self, clip: AudioClip) -> Transcript: ...

class FakeSTT:
    def __init__(self, *, canned: dict[str, str] | None = None, default_text: str = ""):
        self._canned = canned or {}
        self._default = default_text

    def transcribe(self, clip: AudioClip) -> Transcript:
        text = self._canned.get(clip.id, self._default)
        return Transcript(id="tr_" + clip.id, text=text, clip_id=clip.id, confidence=0.95)

class RealWhisper:
    """faster-whisper scaffold. Activate with JARVIS_LIVE=1 + pip install -e '.[voice]'."""
    def __init__(self, model: str = "base.en"):
        self.model_name = model
        self._model = None

    def transcribe(self, clip: AudioClip) -> Transcript:
        if os.environ.get("JARVIS_LIVE") != "1":
            raise NotImplementedError(
                "RealWhisper not active. Install faster-whisper (pip install -e '.[voice]') "
                "and set JARVIS_LIVE=1, then replace this stub."
            )
        raise NotImplementedError("RealWhisper.transcribe not yet implemented")
