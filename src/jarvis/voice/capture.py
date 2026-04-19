# src/jarvis/voice/capture.py
from __future__ import annotations
import os
from typing import Iterable, Iterator, Protocol, runtime_checkable
from jarvis.voice.models import AudioClip

@runtime_checkable
class Mic(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def clips_stream(self, max_clips: int = -1) -> Iterator[AudioClip]: ...

class FakeMic:
    def __init__(self, clips: list[AudioClip]):
        self._clips = list(clips)
        self._started = False

    def start(self) -> None: self._started = True
    def stop(self) -> None: self._started = False

    def clips_stream(self, max_clips: int = -1) -> Iterator[AudioClip]:
        n = 0
        for c in self._clips:
            if max_clips > 0 and n >= max_clips:
                return
            yield c
            n += 1

class RealMic:
    """sounddevice scaffold with WebRTC VAD chunking. Activate with JARVIS_LIVE=1."""
    def start(self) -> None:
        if os.environ.get("JARVIS_LIVE") != "1":
            raise NotImplementedError(
                "RealMic not active. Grant microphone permission + install "
                "sounddevice+webrtcvad (pip install -e '.[voice]'), set JARVIS_LIVE=1."
            )
        raise NotImplementedError("RealMic.start not yet implemented")
    def stop(self): return
    def clips_stream(self, max_clips: int = -1):
        raise NotImplementedError("RealMic not wired")
