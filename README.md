# jarvis

A local, agentic AI assistant. Voice in, plans out, screen + memory in the loop.

Built around a planner / executor split with on-device perception:

- **planner** turns a user goal into an ordered tool plan
- **executor** dispatches tool calls, observes results, and can replan
- **hud** watches the screen via OmniParser V2 (YOLO) and streams live UI elements
- **memory** writes structured notes into Obsidian and embeds them into LanceDB
- **orchestrator** routes between local + remote backends (Hermes, Grok)
- **voice** runs faster-whisper STT and TTS through a HUD bridge

Optimized for Apple Silicon — MLX embeddings + STT keep latency low without
calling out to the cloud unless you ask it to.

## stack

```
python 3.11 · mlx · lancedb · faster-whisper · OmniParser-v2 · browser-use · openai sdk
```

## install

```bash
uv sync
uv sync --extra voice    # whisper + TTS + sounddevice
uv sync --extra mlx      # apple silicon embeddings
uv sync --extra macos    # screen capture via Quartz
```

## run

```bash
# HUD + agentic loop
python scripts/jarvis_live.py

# headless server
python scripts/jarvis_serve.py
```

## status

Personal project, alpha. APIs change without warning. The interesting
bits live in `src/jarvis/{executor,planner,orchestrator,hud,memory,voice}`.

## license

MIT — see [LICENSE](LICENSE).
