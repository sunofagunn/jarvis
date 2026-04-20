"""Jarvis native Mac app — menu-bar icon + frameless WKWebView window.

Bundles everything into one process:
  • Starts the HUD server on a free port (default 4521)
  • Opens a borderless native macOS window at that URL via pywebview (WKWebView)
  • Adds a menu-bar icon (✦) with Open / Quit

Run from source:
  source .venv-live/bin/activate
  JARVIS_LIVE=1 python app/jarvis_app.py

Package as a real .app bundle (see scripts/build_app.sh):
  source .venv-live/bin/activate
  ./scripts/build_app.sh
"""
from __future__ import annotations
import multiprocessing as mp
import os, signal, socket, sys, threading, time
from pathlib import Path


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _free_port(preferred: int = 4521) -> int:
    """Return `preferred` if free, else the next free port."""
    for p in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return preferred


def _run_server(port: int) -> None:
    """Run the Jarvis HUD server — subprocess target."""
    # Do imports INSIDE the target so multiprocessing fork works cleanly.
    _load_env_file(Path.home() / ".jarvis" / ".env")
    os.environ.setdefault("JARVIS_LIVE", "1")

    from jarvis.memory.facade import Memory
    from jarvis.memory.embeddings import FakeEmbedder
    from jarvis.verifier import (
        EscalationBus, ReplayLog, VerifierRuntime, Presence,
    )
    from jarvis.orchestrator import Orchestrator, Router, SkillRegistry
    from jarvis.orchestrator.backends.claude_code import ClaudeCodeBackend
    from jarvis.orchestrator.backends.codex import CodexBackend
    from jarvis.orchestrator.backends.grok import GrokBackend
    from jarvis.orchestrator.backends.hermes import HermesBackend
    from jarvis.orchestrator.backends.local_hermes import LocalHermesBackend
    from jarvis.executor import MultiStepExecutor, Planner
    from jarvis.control import ControlPlane
    from jarvis.control.adapters.applescript import RealAppleScript
    from jarvis.control.adapters.ax import RealAX
    from jarvis.control.adapters.ax_live import PyObjCAXEngine
    from jarvis.control.adapters.fake import FakeBrowser, FakeOmniParser
    from jarvis.hud import HudBridge, build_app, WsConnections
    import uvicorn

    jd = Path.home() / ".jarvis"
    for sub in ("replay", "skills", "voice/profile", "voice/clips", "lance", "vault"):
        (jd / sub).mkdir(parents=True, exist_ok=True)

    memory = Memory(
        state_db=jd / "state.db", lance_path=jd / "lance",
        vault_path=jd / "vault", embedder=FakeEmbedder(dim=32),
        autostart_watcher=True,
    )
    bus = EscalationBus()
    verifier = VerifierRuntime(
        replay=ReplayLog(jd / "replay"), bus=bus,
        presence=Presence(is_afk_override=False),
        mode_provider=lambda: memory.short.get_kv("mode") or "confirm-everything",
        approval_timeout=30.0, ask_human_timeout=20.0,
    )
    agents = {
        # PRIMARY Hermes with skill suite + toolsets pre-loaded. --yolo lets
        # Hermes act autonomously without its own approval prompts; Jarvis
        # already gates risky work via the verifier/safe-mode layer.
        "hermes": HermesBackend(
            provider="xai", model="grok-4-latest",
            # skills are FEATURE bundles (apple, github, etc.) — not toolsets
            skills=["imessage", "apple-notes", "apple-reminders", "findmy",
                    "obsidian", "mcporter"],
            # toolsets are tool FAMILIES Hermes loads (browser, file, memory…)
            toolsets=["browser", "terminal", "file", "messaging", "vision",
                      "web", "code_execution", "delegation", "todo",
                      "memory", "image_gen", "session_search"],
            yolo=True,
        ),
        # Claude Code with write access to /tmp/jarvis-build/ + approvals
        # skipped (our verifier already gates risky work).
        "claude_code":  ClaudeCodeBackend(
            max_turns=8,
            allow_dirs=["/tmp/jarvis-build"],
            skip_permissions=True,
        ),
        # Codex with workspace-write so it can also create + edit files.
        "codex":        CodexBackend(sandbox="workspace-write"),
        "grok":         GrokBackend(),
        "local_hermes": LocalHermesBackend(),
    }
    skills = SkillRegistry(jd / "skills"); skills.scan()
    orch = Orchestrator(memory=memory, verifier=verifier, router=Router(),
                        agents=agents, skills=skills)

    # Real control plane for the executor's vision + GUI tools
    control = ControlPlane(
        verifier=verifier,
        ax=RealAX(engine=PyObjCAXEngine(depth_limit=2)),
        osa=RealAppleScript(),
        omni=FakeOmniParser(detections=[]),   # upgraded below if real engine available
        browser=FakeBrowser(),
        safe_mode=(memory.short.get_kv("safe_mode") or "true") == "true",
    )
    # Try to load the real OmniParser engine if weights + deps are present.
    # RealOmniParser wraps the engine with the right `.detect(bytes) -> list`
    # surface that the executor expects.
    try:
        from jarvis.control.adapters.omni_live import LocalOmniEngine
        from jarvis.control.adapters.omniparser import RealOmniParser
        control.omni = RealOmniParser(engine=LocalOmniEngine(conf_threshold=0.15))
    except Exception:
        pass  # keep FakeOmniParser

    # Planner uses Grok direct (faster than full Hermes CLI, still JSON-capable).
    # Grok knows the 16 tool names via the planner prompt.
    planner = Planner(planner_agent=agents["grok"])
    executor = MultiStepExecutor(
        orchestrator=orch, control=control, memory=memory,
        planner=planner, omni=control.omni,
    )

    conns = WsConnections()
    bridge = HudBridge(bus=bus, memory=memory, verifier=verifier,
                       orchestrator=orch, executor=executor,
                       emit=conns.broadcast_event)
    bridge.attach()
    app = build_app(bridge, conns)
    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    finally:
        memory.close()


def _wait_for_server(port: int, timeout_s: float = 10.0) -> bool:
    import urllib.request, urllib.error
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=0.5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.2)
    return False


def main() -> int:
    port = _free_port(preferred=int(os.environ.get("JARVIS_HUD_PORT", "4521")))

    # Start HUD server in a subprocess so the main process can run pywebview's
    # Cocoa main loop uninterrupted.
    ctx = mp.get_context("spawn")
    server_proc = ctx.Process(target=_run_server, args=(port,), daemon=True)
    server_proc.start()

    if not _wait_for_server(port, timeout_s=15):
        print(f"[jarvis-app] server didn't come up on port {port}", file=sys.stderr)
        server_proc.terminate()
        return 2

    # Note: cannot add a menu-bar icon (rumps) on the same process as
    # pywebview — both want the Cocoa main thread. Ship the native window
    # alone for v1; menu-bar helper can be a second .app bundle later.

    print(f"[jarvis-app] server up on port {port} — opening native window…")
    import webview
    win = webview.create_window(
        "Jarvis",
        f"http://127.0.0.1:{port}/",
        width=1100, height=740,
        min_size=(720, 480),
        frameless=False,      # True if you want fully borderless; keep OS window chrome for v1
        easy_drag=False,
        background_color="#0b0b0c",
        text_select=True,
    )

    def on_closed():
        server_proc.terminate()
        try:
            server_proc.join(timeout=2)
        except Exception:
            pass
    win.events.closed += on_closed

    # `debug=False`; pywebview uses WKWebView on macOS, which is pure native.
    webview.start(debug=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
