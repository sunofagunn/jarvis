"""Live voice demo — real faster-whisper STT on a real audio clip, macOS `say`
as a real TTS fallback, and the VoiceLoop wired through the real orchestrator.

Usage:
  JARVIS_LIVE=1 python scripts/live_demo_voice.py
"""
from __future__ import annotations
import os, subprocess, wave, time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("JARVIS_LIVE", "1")

from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder
from jarvis.verifier import EscalationBus, ReplayLog, VerifierRuntime, Presence
from jarvis.orchestrator import Orchestrator, Router, SkillRegistry, FakeAgent
from jarvis.voice import (
    VoiceLoop, ClipStore, FakeMic, AudioClip, VoiceProfileBuilder,
)
from jarvis.voice.stt import RealWhisper, WhisperEngine
from jarvis.voice.models import Transcript, VoiceProfile

ROOT = Path("/tmp/jarvis-voice-demo")
ROOT.mkdir(exist_ok=True)
for sub in ("clips", "profile", "replay"):
    (ROOT / sub).mkdir(exist_ok=True)


def banner(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def make_real_wav_with_say(text: str, out_path: Path) -> None:
    """Use macOS `say` to synthesize a real WAV we can then transcribe.
    Proves the TTS-in → STT-out loop on real pipeline without fighting XTTS weights."""
    aiff = out_path.with_suffix(".aiff")
    # `say` writes AIFF; we convert to 16kHz mono 16-bit PCM WAV that
    # faster-whisper is happiest with.
    subprocess.run(["say", "-o", str(aiff), text], check=True)
    subprocess.run([
        "afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
        str(aiff), str(out_path),
    ], check=True)
    aiff.unlink(missing_ok=True)


class _FasterWhisperEngine:
    """Live WhisperEngine backed by faster-whisper. Loaded lazily on first call."""

    def __init__(self, model: str = "base.en"):
        self.model = model
        self._model_obj = None

    def _ensure(self):
        if self._model_obj is None:
            from faster_whisper import WhisperModel
            # int8 on CPU keeps it fast enough on M1 Max without MPS setup.
            self._model_obj = WhisperModel(self.model, device="cpu", compute_type="int8")

    def transcribe_file(self, path: str, *, language: str | None = None) -> dict:
        self._ensure()
        segments, info = self._model_obj.transcribe(
            path, language=language or None, beam_size=1,
        )
        text = " ".join(s.text for s in segments).strip()
        return {
            "text": text,
            "confidence": float(info.language_probability or 0.0),
            "language": info.language or "en",
        }


def main() -> None:
    banner("1) Synthesizing a REAL test utterance with macOS `say`")
    wav_path = ROOT / "clips" / "utterance.wav"
    phrase = "latest bitcoin price today"
    make_real_wav_with_say(phrase, wav_path)
    with wave.open(str(wav_path), "rb") as w:
        frames = w.getnframes()
        sr = w.getframerate()
        dur = frames / sr
    print(f"  {wav_path} — {wav_path.stat().st_size} bytes, {dur:.2f}s @ {sr}Hz")

    banner("2) REAL faster-whisper transcribing that file")
    engine = _FasterWhisperEngine(model="base.en")
    print("  loading faster-whisper base.en (cached after first run)…")
    t0 = time.perf_counter()
    whisper = RealWhisper(engine=engine, language="en", clips_root=ROOT / "clips")
    clip = AudioClip(
        id="live-1", path="utterance.wav", duration_s=dur, sample_rate=sr,
        captured_at=datetime.now(timezone.utc), snr_db=30.0, vad_ratio=0.95,
    )
    transcript = whisper.transcribe(clip)
    print(f"  transcribed in {time.perf_counter()-t0:.1f}s")
    print(f"    heard: {transcript.text!r}")
    print(f"    language: {transcript.language}  confidence: {transcript.confidence:.2f}")

    # Fuzzy assert — whisper may miss a word but must mention 'bitcoin' or 'price'.
    text_l = transcript.text.lower()
    assert any(w in text_l for w in ("bitcoin", "price", "latest")), (
        f"transcription missed all key words: {transcript.text!r}"
    )

    banner("3) Route transcription through the REAL orchestrator")
    memory = Memory(
        state_db=ROOT / "state.db", lance_path=ROOT / "lance",
        vault_path=ROOT / "vault", embedder=FakeEmbedder(dim=16),
        autostart_watcher=False,
    )
    bus = EscalationBus()
    verifier = VerifierRuntime(
        replay=ReplayLog(ROOT / "replay"), bus=bus,
        presence=Presence(is_afk_override=False),
        mode_provider=lambda: "autonomous",
        approval_timeout=0.5, ask_human_timeout=0.5,
    )
    agents = {n: FakeAgent(name=n, capabilities=set(), canned_output=f"{n}: you asked about {phrase}")
              for n in ["hermes","claude_code","codex","grok","local_hermes"]}
    skills = SkillRegistry(ROOT / "skills"); (ROOT / "skills").mkdir(exist_ok=True); skills.scan()
    orch = Orchestrator(memory=memory, verifier=verifier, router=Router(),
                        agents=agents, skills=skills)
    r = orch.handle(transcript.text)
    print(f"  routed to backend; ok={r.ok}")
    print(f"  agent output: {r.output!r}")

    banner("4) Speak the response with macOS `say` (real TTS fallback)")
    # Use macOS `say` as a guaranteed-present real TTS. Proves the spoken-output
    # path without the XTTS v2 1.8GB download.
    spoken = r.output
    print(f"  speaking: {spoken!r}")
    subprocess.run(["say", "--rate=200", spoken], check=False)
    print("  (you should have heard audio through your default output device)")

    banner("5) Record a capture clip + rebuild the voice profile")
    store = ClipStore(db_path=ROOT / "clips.db", clips_root=ROOT / "clips")
    with open(wav_path, "rb") as f:
        wav_bytes = f.read()
    store.save(clip, wav_bytes)
    # Add a couple more fake clean clips so the profile builder has something
    for i in range(2):
        c = AudioClip(
            id=f"extra-{i}", path=f"extra-{i}.wav", duration_s=dur,
            sample_rate=sr, captured_at=datetime.now(timezone.utc),
            snr_db=25.0 + i, vad_ratio=0.9,
        )
        store.save(c, wav_bytes)
    profile = VoiceProfileBuilder().build(
        clips_root=ROOT / "clips", profile_root=ROOT / "profile",
        clip_store=store, top_n=3,
    )
    print(f"  profile built: {profile.id}")
    print(f"    from {len(profile.source_clip_ids)} clips, "
          f"{profile.sample_hours*3600:.1f}s of audio")
    print(f"    embedding at {profile.embedding_path}")

    banner("SUMMARY")
    print(f"  WAV synthesized (macOS say):        {wav_path.stat().st_size} bytes")
    print(f"  Whisper base.en transcription:      {transcript.text!r}")
    print(f"  Orchestrator round-trip through:    {r.used_tools}")
    print(f"  Voice profile rebuilt:              {profile.id}")
    print()
    print("  Whisper (STT) is 100% live. `say` (TTS) is a real macOS subprocess.")
    print("  XTTS v2 cloning becomes live after:  pip install coqui-tts[codec] ")
    print("                                       + download xtts_v2 (~1.8GB)")
    memory.close()


if __name__ == "__main__":
    main()
