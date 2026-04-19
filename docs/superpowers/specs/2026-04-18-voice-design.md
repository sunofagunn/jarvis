# Voice Layer — Design Spec

**Date:** 2026-04-18
**Parent:** `2026-04-18-jarvis-master-architecture.md`
**Depends on:** orchestrator + memory shipped
**Status:** Draft for user review

## 1. Purpose

Give Jarvis a voice: STT takes mic audio → text → orchestrator, TTS takes agent output → speech in *your* cloned voice. The voice profile reinforces itself from daily usage: every clean utterance captured is ranked by SNR/VAD and the top clips drive a nightly speaker-embedding rebuild, with an optional LoRA fine-tune once ≥ 2 h of material exists.

The whole layer is local — no cloud STT, no cloud TTS.

## 2. Non-goals

- Streaming token-by-token TTS in v1 (return full-utterance WAV; streaming is HUD work).
- Speaker diarization / multi-speaker separation.
- Wake-word detection ("Hey Jarvis") — v1 uses HUD hotkey. Wake word is a v2 polish.
- Re-training the base XTTS v2 model itself. We update speaker embeddings + optional LoRA only.

## 3. Components

```
mic ──► AudioCapture (VAD-chunked) ──► STT ──► transcript
                                                  │
                                                  ▼
                                           Orchestrator.handle
                                                  │
                                                  ▼
                                              AgentResult
                                                  │
                                                  ▼
                 TTS (XTTS v2, cloned voice) ──► speaker ── ► user
                          ▲
                          │
                   VoiceProfile
                   (speaker_embedding.npy, built nightly
                    from top-N clean captured clips)
```

Six modules under `jarvis.voice`:

| Module | Responsibility |
|---|---|
| `models.py` | `AudioClip`, `Transcript`, `VoiceProfile`, `CaptureEvent` |
| `stt.py` | `STT` Protocol + `FakeSTT` + `RealWhisper` (scaffold) |
| `tts.py` | `TTS` Protocol + `FakeTTS` + `RealXTTS` (scaffold) |
| `capture.py` | Mic capture protocol + `FakeMic` + `RealMic` (scaffold); VAD chunking |
| `clips.py` | `ClipStore` — SQLite index + wav files, SNR ranking, VAD score, delete API |
| `reinforce.py` | `VoiceProfileBuilder` — pick top-N clean clips, compute new embedding |
| `loop.py` | `VoiceLoop` — capture → STT → orchestrator → TTS; one round-trip or continuous |

Backing store conventions: `~/.jarvis/voice/clips/*.wav` + metadata row in `~/.jarvis/state.db` (new `voice_clips` table); speaker profile at `~/.jarvis/voice/profile/speaker_embedding.npy`.

## 4. `AudioClip` + models

```python
class AudioClip(BaseModel):
    id: str
    path: str              # relative to the clips root
    duration_s: float
    sample_rate: int
    captured_at: datetime
    snr_db: float | None = None     # signal-to-noise estimate
    vad_ratio: float | None = None  # fraction of frames considered speech
    transcript_id: str | None = None
    kept: bool = True              # user can mark a clip "do not use" from the HUD

class Transcript(BaseModel):
    id: str
    text: str
    language: str = "en"
    clip_id: str | None = None
    confidence: float = 0.0

class VoiceProfile(BaseModel):
    id: str
    built_at: datetime
    source_clip_ids: list[str]
    embedding_path: str
    sample_hours: float
    notes: str = ""

class CaptureEvent(BaseModel):
    kind: Literal["speech_start", "speech_end", "silence", "error"]
    at: datetime
    clip: AudioClip | None = None
    error: str | None = None
```

## 5. STT / TTS protocols

```python
class STT(Protocol):
    def transcribe(self, clip: AudioClip) -> Transcript: ...

class TTS(Protocol):
    def synthesize(self, text: str, *, profile: VoiceProfile | None = None) -> bytes: ...
    # returns WAV bytes; caller routes them to the speaker sink
```

`FakeSTT` returns a canned `Transcript` (used by the loop's tests).
`FakeTTS` returns a deterministic WAV header + N silent frames keyed by text length (used by the loop's tests).

Real implementations:

- `RealWhisper` wraps `faster-whisper` (CPU/Metal-capable on Apple Silicon). Lazy-load. Requires a model name; default `base.en` so first run downloads ~150 MB instead of gigabytes.
- `RealXTTS` wraps `TTS` (Coqui fork) for XTTS v2. Takes a reference embedding from the `VoiceProfile` or raw reference wav; otherwise synthesizes with the default voice. Lazy-loads. If `mlx` port becomes available, prefer it.

Both scaffolds raise actionable `NotImplementedError` unless `JARVIS_LIVE=1` and dependencies are installed — same pattern as every other subsystem.

## 6. Clip store

SQLite table `voice_clips` added to the short-term DB:

```sql
CREATE TABLE IF NOT EXISTS voice_clips (
  id TEXT PRIMARY KEY,
  path TEXT NOT NULL,
  duration_s REAL NOT NULL,
  sample_rate INTEGER NOT NULL,
  captured_at TEXT NOT NULL,
  snr_db REAL,
  vad_ratio REAL,
  transcript_id TEXT,
  kept INTEGER NOT NULL DEFAULT 1
);
```

`ClipStore` API:

```python
class ClipStore:
    def save(self, clip: AudioClip, wav_bytes: bytes) -> None
    def list_kept(self, *, since: datetime | None = None, min_snr_db: float = 10.0,
                  min_vad_ratio: float = 0.6) -> list[AudioClip]
    def top_clean(self, n: int = 30) -> list[AudioClip]
    def mark_deleted(self, clip_id: str) -> None
    def get(self, clip_id: str) -> AudioClip | None
```

Delete sets `kept=0` instead of removing the wav file — user can undo from HUD.

## 7. Reinforcement loop

```python
class VoiceProfileBuilder:
    def build(self, *, clips_root: Path, profile_root: Path,
              clip_store: ClipStore, stt: STT | None = None,
              top_n: int = 30) -> VoiceProfile
```

1. Pull top-N cleanest clips (SNR + VAD threshold).
2. For each clip, optionally run STT to confirm it's a spoken utterance (skip if transcription empty).
3. Concatenate waveforms into one reference (or aggregate speaker embeddings).
4. Write `speaker_embedding.npy` atomically.
5. Return a `VoiceProfile`.

A `jarvis voice rebuild-profile` CLI wraps this. A scheduled runner (systemd-timer / launchd plist / cron; not part of this subsystem — HUD or a launcher config) invokes it nightly.

Graduation path: once `sample_hours >= 2.0`, a follow-up module can LoRA-fine-tune XTTS on the same clips. Out of scope for the first PR.

## 8. `VoiceLoop`

```python
class VoiceLoop:
    def __init__(self, *, mic: Mic, stt: STT, tts: TTS,
                 orchestrator: Orchestrator, clip_store: ClipStore,
                 profile: VoiceProfile | None = None,
                 memory: Memory | None = None):
        ...

    def one_shot(self) -> dict:
        """Capture one utterance, transcribe, run orchestrator, synthesize reply,
        return {"transcript": ..., "agent_result": ..., "wav_out_bytes": ...}."""

    def run_forever(self) -> None:
        """Block in a mic-driven loop. Exits on KeyboardInterrupt."""
```

Each `one_shot` writes:

- Captured clip → `ClipStore`
- Transcript → `voice_clips.transcript_id`
- Orchestrator outcome → `memory.remember(kind="outcome", tags=["voice"])`
- Reply WAV → caller decides (HUD can play it through the default output).

## 9. Isolation & testability

- `FakeMic` yields pre-canned `AudioClip` objects from a list.
- `FakeSTT` returns canned transcripts by clip id.
- `FakeTTS` returns canned bytes.
- `VoiceLoop.one_shot()` tests use the full fake stack against a `FakeAgent`-backed orchestrator.
- `ClipStore` tests hit the real SQLite + real `.wav` files in `tmp_path`.
- `VoiceProfileBuilder.build` is tested against tiny synthetic WAV bytes (silence) and asserts the output file exists + `sample_hours` is correct.
- Real Whisper / XTTS calls are `@pytest.mark.live` and skipped by default.

## 10. Failure modes

- **Mic permission denied** → `RealMic.start()` raises `MicUnavailable`; `VoiceLoop` logs a HUD warning and waits for retry.
- **STT fails** (model load error) → event `{"kind": "error", "error": ...}`; loop continues to next utterance.
- **TTS fails** → fallback to `macOS say` as a graceful degrade (subprocess).
- **ClipStore full** (disk >90%) → stop saving new clips; keep transcribing + synthesizing; HUD warning.
- **VoiceProfile missing** → TTS uses default XTTS voice. No crash.

## 11. Acceptance criteria

- `ClipStore.save()` + `get()` + `list_kept()` round-trip a synthetic WAV on disk.
- `ClipStore.top_clean(n=3)` returns the 3 highest-SNR clips with `vad_ratio >= 0.6`.
- `VoiceProfileBuilder.build()` with 3 synthetic clips produces a `speaker_embedding.npy` at the target path and a `VoiceProfile` whose `sample_hours` equals the sum of clip durations / 3600.
- `VoiceLoop.one_shot()` with Fake mic/STT/TTS and a FakeAgent-backed orchestrator returns a dict containing a non-empty transcript, `agent_result.ok == True`, and TTS output bytes of length > 0. Also writes an outcome fact to memory tagged `"voice"`.
- `mark_deleted("x")` flips `kept=0`; the clip is no longer returned by `list_kept()` or `top_clean()`.
- A HUD-style `get_replay` command still works during a `one_shot()` — i.e., the voice loop doesn't hog the verifier bus.

## 12. Resolved decisions

- **STT default model:** `faster-whisper base.en` on first run (150 MB). User can switch to `medium.en` or `small` via `~/.jarvis/config.yaml`.
- **TTS default:** XTTS v2 via Coqui TTS, speaker embedding from the cloned profile if present.
- **F5-TTS:** deferred. Room to swap in once the Coqui XTTS path is stable and we have ≥ 2 h of training audio.
- **Wake word:** deferred. Use HUD `Cmd+Shift+J` to start a capture in v1.
- **Scheduler:** the nightly rebuild is cron-invoked via `launchd`; not built in this subsystem (lives in a tiny setup script in a follow-up).
- **Voice clip storage consent:** on by default; opt-out per clip via HUD. Clips never leave the machine.
