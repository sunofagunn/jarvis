# src/jarvis/voice/loop.py
from __future__ import annotations
from typing import Any
from jarvis.voice.capture import Mic
from jarvis.voice.clips import ClipStore
from jarvis.voice.models import AudioClip, Transcript, VoiceProfile
from jarvis.voice.stt import STT
from jarvis.voice.tts import TTS

class VoiceLoop:
    def __init__(
        self, *,
        mic: Mic, stt: STT, tts: TTS,
        orchestrator,
        clip_store: ClipStore,
        profile: VoiceProfile | None = None,
        memory=None,
    ):
        self.mic = mic
        self.stt = stt
        self.tts = tts
        self.orch = orchestrator
        self.store = clip_store
        self.profile = profile
        self.memory = memory

    def _next_clip(self) -> AudioClip | None:
        self.mic.start()
        try:
            for c in self.mic.clips_stream(max_clips=1):
                return c
        finally:
            self.mic.stop()
        return None

    def one_shot(self) -> dict[str, Any]:
        clip = self._next_clip()
        if clip is None:
            return {"transcript": None, "agent_result": None, "wav_out_bytes": b""}

        transcript = self.stt.transcribe(clip)

        # persist transcript id back to clip row
        got = self.store.get(clip.id)
        if got:
            updated = got.model_copy(update={"transcript_id": transcript.id})
            # simulate an UPSERT by re-saving; wav bytes re-read (or empty if missing)
            from pathlib import Path
            wav_path = Path(self.store.clips_root) / got.path
            wav_bytes = wav_path.read_bytes() if wav_path.exists() else b""
            self.store.save(updated, wav_bytes)

        result = self.orch.handle(transcript.text)

        if self.memory is not None:
            tag = "failed" if not result.ok else "voice"
            text = result.output or (result.reason or "empty")
            self.memory.remember(text, kind="outcome", tags=["voice", tag])

        wav_out = self.tts.synthesize(result.output or (result.reason or ""),
                                       profile=self.profile)
        return {"transcript": transcript, "agent_result": result, "wav_out_bytes": wav_out}

    def run_forever(self) -> None:
        try:
            while True:
                self.one_shot()
        except KeyboardInterrupt:
            return
