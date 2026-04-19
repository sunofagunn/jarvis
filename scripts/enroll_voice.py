"""Voice enrollment — record yourself once, clone forever.

Records ~20 seconds of your voice, saves it as the reference for XTTS v2
cloning, runs one synthesis round-trip in your cloned voice to verify.

Usage:
  source .venv-live/bin/activate
  JARVIS_LIVE=1 python scripts/enroll_voice.py            # record live
  JARVIS_LIVE=1 python scripts/enroll_voice.py --from-file /path/to/me.wav
                                                           # use existing file

What it writes:
  ~/.jarvis/voice/profile/reference.wav         (your reference audio)
  ~/.jarvis/voice/profile/speaker_embedding.npy (metadata pointer)
  ~/.jarvis/voice/profile/preview.wav           (a synthesis in YOUR voice)

After this runs, XTTSLiveEngine will use your voice for every synthesis.
"""
from __future__ import annotations
import argparse, os, subprocess, sys, wave, time
from datetime import datetime, timezone
from pathlib import Path

PROMPT_TEXT = """Hello. I am recording my voice for Jarvis. The quick brown fox
jumps over the lazy dog. Five, four, three, two, one. Bangalore is sunny today.
I prefer concise answers. Thank you."""

DEFAULT_SECONDS = 20
SAMPLE_RATE = 16000

HOME = Path.home()
PROFILE_DIR = HOME / ".jarvis" / "voice" / "profile"
PROFILE_DIR.mkdir(parents=True, exist_ok=True)


def record_via_sounddevice(seconds: int) -> bytes:
    import numpy as np
    import sounddevice as sd
    print(f"\n>>> You have 3 seconds. Read the prompt aloud slowly and clearly. <<<\n")
    print(PROMPT_TEXT)
    for i in range(3, 0, -1):
        print(f"  starting in {i}…", end="\r", flush=True)
        time.sleep(1)
    print(f"  RECORDING for {seconds}s… speak now.")
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                   channels=1, dtype="int16")
    sd.wait()
    print("  done.")
    return audio.tobytes()


def record_via_sox(seconds: int) -> bytes:
    """Fallback if sounddevice lacks mic permission: use /usr/bin/sox or rec."""
    out = Path("/tmp/jarvis-enroll.wav")
    for cmd_candidate in (["rec", "-q", "-c", "1", "-r", str(SAMPLE_RATE),
                           "-b", "16", str(out), "trim", "0", str(seconds)],
                          ["sox", "-d", "-q", "-c", "1", "-r", str(SAMPLE_RATE),
                           "-b", "16", str(out), "trim", "0", str(seconds)]):
        try:
            print(f"\n>>> Using {cmd_candidate[0]}. Speak for {seconds}s. <<<\n")
            print(PROMPT_TEXT)
            subprocess.run(cmd_candidate, check=True)
            return out.read_bytes()
        except FileNotFoundError:
            continue
        except subprocess.CalledProcessError as e:
            print(f"  {cmd_candidate[0]} failed: {e}")
            continue
    raise RuntimeError("no mic-capture tool available (sounddevice, rec, sox all failed)")


def wav_from_raw_int16(raw: bytes, out_path: Path, *, rate: int = SAMPLE_RATE) -> None:
    with wave.open(str(out_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(raw)


def resample_to_24k_if_needed(src: Path, dst: Path) -> None:
    """XTTS v2 prefers 24kHz reference. Use afconvert on macOS."""
    subprocess.run([
        "afconvert", "-f", "WAVE", "-d", "LEI16@24000", "-c", "1",
        str(src), str(dst),
    ], check=True)


def build_profile(reference_wav: Path) -> None:
    """Drop the reference wav into PROFILE_DIR and build a pointer embedding."""
    target = PROFILE_DIR / "reference.wav"
    if reference_wav != target:
        resample_to_24k_if_needed(reference_wav, target)

    # Minimal pointer embedding file (XTTSLiveEngine looks for reference.wav
    # next to the .npy anyway; this is just to keep the contract consistent
    # with VoiceProfile.embedding_path).
    import numpy as np
    (PROFILE_DIR / "speaker_embedding.npy").write_bytes(
        np.array([1.0]).astype(np.float32).tobytes()
    )
    print(f"  saved → {target}")
    print(f"  saved → {PROFILE_DIR / 'speaker_embedding.npy'}")


def synthesize_in_your_voice(phrase: str) -> Path:
    """Prove the clone works — synthesize a sentence in your voice."""
    from jarvis.voice.xtts_live import XTTSLiveEngine
    print("\n>>> Loading XTTS v2 (first run downloads ~1.8GB)…")
    eng = XTTSLiveEngine()
    wav_bytes = eng.synthesize_wav(
        phrase,
        speaker_embedding_path=str(PROFILE_DIR / "speaker_embedding.npy"),
        language="en",
    )
    out = PROFILE_DIR / "preview.wav"
    out.write_bytes(wav_bytes)
    print(f"  synthesized → {out} ({len(wav_bytes)} bytes)")
    return out


def play(wav_path: Path) -> None:
    subprocess.run(["afplay", str(wav_path)], check=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-file", type=Path,
                    help="Use an existing WAV/AIFF/MP3 file instead of recording")
    ap.add_argument("--seconds", type=int, default=DEFAULT_SECONDS)
    ap.add_argument("--skip-preview", action="store_true",
                    help="Skip the XTTS synthesis preview (just save reference)")
    args = ap.parse_args()

    if args.from_file:
        if not args.from_file.exists():
            print(f"error: {args.from_file} does not exist", file=sys.stderr)
            return 1
        ref = args.from_file
        print(f"\nUsing existing file: {ref}")
    else:
        try:
            try:
                raw = record_via_sounddevice(args.seconds)
                tmp_wav = Path("/tmp/jarvis-enroll.wav")
                wav_from_raw_int16(raw, tmp_wav)
                ref = tmp_wav
            except Exception as e:
                print(f"  sounddevice failed ({e}); falling back to sox/rec…")
                raw = record_via_sox(args.seconds)
                ref = Path("/tmp/jarvis-enroll.wav")
                if not ref.exists():
                    ref.write_bytes(raw)
        except Exception as e:
            print(f"error: recording failed: {e}", file=sys.stderr)
            print("\nTry again after granting microphone permission:")
            print("  System Settings → Privacy & Security → Microphone → enable for your terminal")
            return 1

    print("\n--- Building voice profile ---")
    build_profile(ref)

    if args.skip_preview:
        print("\nDone. Profile ready at ~/.jarvis/voice/profile/")
        return 0

    print("\n--- Synthesizing a preview in YOUR voice ---")
    os.environ.setdefault("JARVIS_LIVE", "1")
    try:
        preview = synthesize_in_your_voice(
            "Hello. This is Jarvis speaking in your cloned voice. Looking great."
        )
    except Exception as e:
        print(f"  synthesis failed: {e}")
        print(f"  (reference saved — you can retry with --skip-preview to test later)")
        return 2

    print("\n--- Playing preview ---")
    play(preview)
    print("\nDone.")
    print(f"  reference:          {PROFILE_DIR / 'reference.wav'}")
    print(f"  speaker_embedding:  {PROFILE_DIR / 'speaker_embedding.npy'}")
    print(f"  preview:            {PROFILE_DIR / 'preview.wav'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
