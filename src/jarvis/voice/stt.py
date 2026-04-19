# src/jarvis/voice/stt.py
from __future__ import annotations
import os
from pathlib import Path
from typing import Protocol, runtime_checkable
from jarvis.voice.models import AudioClip, Transcript


@runtime_checkable
class WhisperEngine(Protocol):
    def transcribe_file(self, path: str, *, language: str | None = None) -> dict: ...


class STT(Protocol):
    def transcribe(self, clip: AudioClip) -> Transcript: ...


class FakeSTT:
    def __init__(self, *, canned: dict[str, str] | None = None, default_text: str = ""):
        self._canned = canned or {}
        self._default = default_text

    def transcribe(self, clip: AudioClip) -> Transcript:
        text = self._canned.get(clip.id, self._default)
        return Transcript(id="tr_" + clip.id, text=text, clip_id=clip.id, confidence=0.95)


def _try_import_faster_whisper() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


class _DummyWhisperEngine:
    def __init__(self, *, live: bool, fw_available: bool):
        self._live = live
        self._fw = fw_available

    def transcribe_file(self, path: str, *, language: str | None = None) -> dict:
        if not self._live:
            raise NotImplementedError(
                "RealWhisper default engine is gated. Set JARVIS_LIVE=1 to use "
                "faster-whisper, or inject engine= for tests."
            )
        if not self._fw:
            raise NotImplementedError(
                "faster-whisper is not installed. Install via: "
                "pip install -e '.[voice]'"
            )
        raise NotImplementedError(
            "RealWhisper live transcribe_file not yet wired. Implement the "
            "faster_whisper.WhisperModel(...).transcribe(path) call here."
        )


class RealWhisper:
    """faster-whisper adapter behind an engine seam.

    - `engine`: injectable `WhisperEngine`; tests pass fakes.
    - `model`: default 'base.en' (~150MB download on first real use).
    - `language`: optional; forwarded to the engine.
    - Lazy model load; re-raises engine exceptions so the caller decides.
    """

    def __init__(
        self, *,
        model: str = "base.en",
        language: str | None = None,
        engine: WhisperEngine | None = None,
        _faster_whisper_available: bool | None = None,
        clips_root: Path | str | None = None,
    ):
        self.model_name = model
        self.language = language
        self.clips_root = Path(clips_root) if clips_root else None
        live = os.environ.get("JARVIS_LIVE") == "1"
        fw = (_faster_whisper_available if _faster_whisper_available is not None
              else _try_import_faster_whisper())
        self._engine = engine or _DummyWhisperEngine(live=live, fw_available=fw)

    def _resolve_path(self, clip: AudioClip) -> str:
        if self.clips_root is not None:
            return str((self.clips_root / clip.path).resolve())
        return clip.path

    def transcribe(self, clip: AudioClip) -> Transcript:
        path = self._resolve_path(clip)
        result = self._engine.transcribe_file(path, language=self.language)
        return Transcript(
            id="tr_" + clip.id,
            text=(result.get("text") or "").strip(),
            language=result.get("language") or (self.language or "en"),
            clip_id=clip.id,
            confidence=float(result.get("confidence") or 0.0),
        )
