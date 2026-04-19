# src/jarvis/voice/capture.py
from __future__ import annotations
import os
from typing import Iterator, Protocol, runtime_checkable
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


@runtime_checkable
class MicEngine(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def utterances(self, max_clips: int = -1) -> Iterator[AudioClip]: ...


def _try_import_audio_deps() -> bool:
    try:
        import sounddevice  # noqa: F401
        import webrtcvad  # noqa: F401
        return True
    except Exception:
        return False


class _DummyMicEngine:
    def __init__(self, *, live: bool, deps_available: bool):
        self._live = live
        self._deps = deps_available
    def _nope(self, what: str):
        if not self._live:
            raise NotImplementedError(
                f"RealMic.{what} default engine is gated. Set JARVIS_LIVE=1 and "
                "grant microphone permission, or inject engine= for tests."
            )
        if not self._deps:
            raise NotImplementedError(
                f"RealMic.{what} needs audio deps. Install via: pip install -e '.[voice]' "
                "(brings sounddevice + webrtcvad)."
            )
        raise NotImplementedError(
            f"RealMic.{what} live implementation not yet wired. Implement the "
            "sounddevice InputStream + VAD-chunking loop here."
        )
    def start(self): self._nope("start")
    def stop(self): self._nope("stop")
    def utterances(self, max_clips=-1): self._nope("utterances"); yield  # unreachable


class RealMic:
    """sounddevice + WebRTC VAD adapter behind a MicEngine seam."""
    def __init__(
        self, *,
        engine: MicEngine | None = None,
        _deps_available: bool | None = None,
    ):
        live = os.environ.get("JARVIS_LIVE") == "1"
        deps = (_deps_available if _deps_available is not None
                else _try_import_audio_deps())
        self._engine = engine or _DummyMicEngine(live=live, deps_available=deps)

    def start(self) -> None:
        self._engine.start()

    def stop(self) -> None:
        try:
            self._engine.stop()
        except NotImplementedError:
            raise
        except Exception:
            pass

    def clips_stream(self, max_clips: int = -1) -> Iterator[AudioClip]:
        yield from self._engine.utterances(max_clips=max_clips)
