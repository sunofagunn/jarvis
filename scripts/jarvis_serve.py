"""Launch Jarvis — full stack + HUD frontend at http://127.0.0.1:4521/

Starts memory + verifier + orchestrator (all 5 real backends) + HUD server.
Open http://127.0.0.1:4521/ in your browser to use the Grok-style UI.

Usage:
  source .venv-live/bin/activate
  JARVIS_LIVE=1 python scripts/jarvis_serve.py

Env vars picked up from ~/.jarvis/.env automatically if present.
"""
from __future__ import annotations
import os, sys
from pathlib import Path


def _load_env_file(path: Path) -> None:
    """Minimal .env loader (no python-dotenv dep)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> int:
    _load_env_file(Path.home() / ".jarvis" / ".env")
    os.environ.setdefault("JARVIS_LIVE", "1")

    from jarvis.memory.facade import Memory
    from jarvis.memory.embeddings import FakeEmbedder
    from jarvis.verifier import (
        EscalationBus, ReplayLog, VerifierRuntime, Presence,
    )
    from jarvis.orchestrator import (
        Orchestrator, Router, SkillRegistry,
    )
    from jarvis.orchestrator.backends.claude_code import ClaudeCodeBackend
    from jarvis.orchestrator.backends.codex import CodexBackend
    from jarvis.orchestrator.backends.grok import GrokBackend
    from jarvis.orchestrator.backends.hermes import HermesBackend
    from jarvis.orchestrator.backends.local_hermes import LocalHermesBackend
    from jarvis.hud import HudBridge, build_app, WsConnections
    import uvicorn

    home = Path.home()
    jarvis_dir = home / ".jarvis"
    jarvis_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("replay", "skills", "voice/profile", "voice/clips", "lance", "vault"):
        (jarvis_dir / sub).mkdir(parents=True, exist_ok=True)

    memory = Memory(
        state_db=jarvis_dir / "state.db",
        lance_path=jarvis_dir / "lance",
        vault_path=jarvis_dir / "vault",
        embedder=FakeEmbedder(dim=32),
        autostart_watcher=True,
    )
    bus = EscalationBus()
    verifier = VerifierRuntime(
        replay=ReplayLog(jarvis_dir / "replay"),
        bus=bus,
        presence=Presence(is_afk_override=False),
        mode_provider=lambda: memory.short.get_kv("mode") or "confirm-everything",
        # Tuned for interactive use: 30 s to click approve, 20 s for ask-human
        # to give up and return a failure row. Much better than the 5 min default
        # — failures show up fast and you can retry without a long wait.
        approval_timeout=30.0,
        ask_human_timeout=20.0,
    )
    # Per the architecture plan, Hermes Agent is the PRIMARY orchestrator.
    # It has persistent sessions, learning loop, built-in skills, and it
    # natively delegates to Claude Code / Codex / OpenCode as tools.
    # The Router sends unrouted prompts to Hermes by default; specialist
    # routes (refactor→Claude Code, browser→Codex, news→Grok) are
    # optimizations that bypass Hermes for clear one-shots.
    agents = {
        "hermes":       HermesBackend(provider="xai", model="grok-4-latest"),  # PRIMARY
        "claude_code":  ClaudeCodeBackend(max_turns=3),      # specialist: repo work
        "codex":        CodexBackend(sandbox="read-only"),   # specialist: browser/desktop
        "grok":         GrokBackend(),                        # specialist: live web
        "local_hermes": LocalHermesBackend(),                # specialist: offline/private
    }
    skills = SkillRegistry(jarvis_dir / "skills"); skills.scan()
    orch = Orchestrator(
        memory=memory, verifier=verifier, router=Router(),
        agents=agents, skills=skills,
    )

    conns = WsConnections()
    bridge = HudBridge(
        bus=bus, memory=memory, verifier=verifier,
        orchestrator=orch, emit=conns.broadcast_event,
    )
    bridge.attach()
    app = build_app(bridge, conns)

    host = os.environ.get("JARVIS_HUD_HOST", "127.0.0.1")
    port = int(os.environ.get("JARVIS_HUD_PORT", "4521"))
    print(f"\n  Jarvis HUD     →  http://{host}:{port}/")
    print(f"  WebSocket API  →  ws://{host}:{port}/ws")
    print(f"  Backends live  →  claude_code, codex, grok (Hermes/local_hermes gated)")
    print(f"  XAI_API_KEY    →  {'set' if os.environ.get('XAI_API_KEY') else 'MISSING'}")
    print(f"  Voice profile  →  "
          f"{'cloned ✓' if (jarvis_dir / 'voice/profile/reference.wav').exists() else 'default (run enroll_voice.py)'}")
    print(f"  Ctrl+C to stop.\n")

    try:
        uvicorn.run(app, host=host, port=port, log_level="warning")
    finally:
        memory.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
