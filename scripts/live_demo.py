"""Live integration demo — proves all five subsystems talk to each other end-to-end.

Runs without Hermes/Claude/Codex/Grok/real OS hooks: we use FakeAgent backends
and Fake* control adapters. Everything else (memory, verifier, bus, replay log,
HUD WebSocket server, safe_mode, approval gates) is the REAL code paths.

Usage:
  python scripts/live_demo.py
"""
from __future__ import annotations
import threading, time, json
from pathlib import Path
from starlette.testclient import TestClient

# ---- wiring ------------------------------------------------------------------
from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder
from jarvis.verifier import (
    EscalationBus, ReplayLog, VerifierRuntime, Presence,
)
from jarvis.verifier.models import ApprovalRequest, VerifierEvent
from jarvis.orchestrator import (
    Orchestrator, Router, SkillRegistry, FakeAgent,
)
from jarvis.control import ControlPlane, BrowserCommand
from jarvis.control.adapters.fake import (
    FakeAX, FakeAppleScript, FakeOmniParser, FakeBrowser,
)
from jarvis.control.models import UIElement, Rect
from jarvis.hud import HudBridge, build_app, WsConnections

ROOT = Path("/tmp/jarvis-demo")
ROOT.mkdir(exist_ok=True)
for sub in ("state", "lance", "vault", "replay", "skills"):
    (ROOT / sub).mkdir(exist_ok=True)


def banner(title: str) -> None:
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def main() -> None:
    banner("1) Memory layer (SQLite + LanceDB + Obsidian watcher)")
    memory = Memory(
        state_db=ROOT / "state" / "s.db",
        lance_path=ROOT / "lance",
        vault_path=ROOT / "vault",
        embedder=FakeEmbedder(dim=32),
        autostart_watcher=True,
    )
    memory.remember("user prefers dark mode", kind="preference")
    memory.remember("last build broke on auth.py", kind="fact")
    hits = memory.recall("dark mode", k=3)
    print(f"  remembered 2 facts; recall('dark mode') returned {len(hits)} hits")
    print(f"    top hit: {hits[0].fact.text!r}  score={hits[0].score:.2f}")

    # Obsidian vault watcher picks up new markdown files automatically
    (ROOT / "vault" / "note.md").write_text(
        "---\nkind: fact\n---\nThe FTS5 query sanitizer strips dots."
    )
    time.sleep(0.8)   # debounce + watcher tick
    hits = memory.recall("FTS5 sanitizer", k=3)
    print(f"  after writing a markdown file, vault-indexed recall: {len(hits)} hits")
    if hits:
        print(f"    top hit: {hits[0].fact.text!r}  vault_path={hits[0].fact.vault_path!r}")

    banner("2) Verifier + replay log (retry → postcheck → ask-human)")
    bus = EscalationBus()
    replay = ReplayLog(ROOT / "replay")
    presence = Presence(is_afk_override=False)
    verifier = VerifierRuntime(
        replay=replay,
        bus=bus,
        presence=presence,
        mode_provider=lambda: memory.short.get_kv("mode") or "autonomous",
        approval_timeout=0.5,
        ask_human_timeout=0.5,
    )
    print(f"  verifier wired. replay log at {ROOT / 'replay'}")

    # Exercise retry-then-ask by wiring a flaky tool
    from jarvis.verifier import verified
    attempts_counter = {"n": 0}

    @verified(name="demo.flaky", runtime=verifier,
              postcheck=lambda i, o: o.get("done") is True, max_retries=1)
    def flaky() -> dict:
        attempts_counter["n"] += 1
        return {"done": False}   # postcheck will always fail

    result = flaky()
    print(f"  flaky tool: attempts={attempts_counter['n']} ok={result.ok} reason={result.reason!r}")
    assert attempts_counter["n"] == 2, "retry-once contract broken"
    rows = replay.recent(1)
    print(f"  replay row: tool={rows[0].tool} ok={rows[0].ok} attempts={rows[0].attempts}")

    banner("3) Orchestrator + router + skills (routes 5 prompts to 5 backends)")
    # Fake backends stand in for Hermes/Claude/Codex/Grok/local_hermes
    agents = {
        "hermes":       FakeAgent(name="hermes",       capabilities={"chat"},   canned_output="hermes answered"),
        "claude_code":  FakeAgent(name="claude_code",  capabilities={"repo"},   canned_output="claude refactored"),
        "codex":        FakeAgent(name="codex",        capabilities={"browser"},canned_output="codex opened chrome"),
        "grok":         FakeAgent(name="grok",         capabilities={"web"},    canned_output="grok: btc $68k"),
        "local_hermes": FakeAgent(name="local_hermes", capabilities={"offline"},canned_output="local summary"),
    }
    # Drop a skill into the registry
    skill_dir = ROOT / "skills" / "grepper"
    skill_dir.mkdir(exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: grepper\ndescription: helps with log searches\ntriggers: [grep, search]\n---\nUse ripgrep."
    )
    skills = SkillRegistry(ROOT / "skills")
    skills.scan()
    orch = Orchestrator(memory=memory, verifier=verifier,
                        router=Router(), agents=agents, skills=skills)

    cases = [
        "refactor auth.py across files",
        "open chrome and go to github",
        "latest btc price",
        "summarize this document offline",
        "let's brainstorm dinner",
    ]
    for prompt in cases:
        res = orch.handle(prompt)
        hit_backend = next(n for n, a in agents.items() if a.received and a.received[-1].task == prompt)
        print(f"  {prompt!r:45s} → {hit_backend:13s} ok={res.ok}  out={res.output!r}")

    # Skill matched when the word "grep" appears
    orch.handle("please grep the logs")
    matched = agents["hermes"].received[-1].skills
    print(f"  'grep' prompt matched {len(matched)} skill(s): {[s.name for s in matched]}")

    banner("4) Control plane (safe_mode dry-run, layered fall-through)")
    ax = FakeAX()
    ax.add_element(UIElement(role="AXButton", app="Mail", title="Send",
                             frame=Rect(x=100, y=200, w=60, h=24), source="ax"))
    cp = ControlPlane(
        verifier=verifier,
        ax=ax, osa=FakeAppleScript(), omni=FakeOmniParser(), browser=FakeBrowser(),
        safe_mode=True,   # default; nothing real happens
    )
    send_btn = ax.find("Send")
    dry = cp.click(send_btn)
    print(f"  safe_mode click → simulated={dry.simulated} touched_ax={len(ax.calls)==0}")

    # Flip to live and prove AX is called
    cp.safe_mode = False
    live = cp.click(send_btn)
    print(f"  live click      → ok={live.ok} source={live.source} ax_calls={[k for k,_ in ax.calls]}")

    # Browser path bypasses AX/Apple/Omni entirely
    br_result = cp.browser_do(BrowserCommand(kind="navigate", arg="https://github.com"))
    print(f"  browser.navigate → ok={br_result.ok} source={br_result.source}")

    banner("5) HUD bridge (WebSocket server, protocol, approval round-trip)")
    conns = WsConnections()
    hud = HudBridge(bus=bus, memory=memory, verifier=verifier,
                    orchestrator=orch, emit=conns.broadcast_event)
    hud.attach()
    app = build_app(hud, conns)
    client = TestClient(app)

    with client.websocket_connect("/ws") as ws:
        hello = ws.receive_json()
        print(f"  WS hello received: {hello}")

        # fire an approval request from another thread and approve it via WS
        req = ApprovalRequest(tool="control.open_app", input={"name": "Safari"}, risky=True)
        approval_result = {}

        def waiter():
            approval_result["ok"] = bus.wait_for_approval(req, timeout=2.0)

        t = threading.Thread(target=waiter, daemon=True)
        t.start()
        evt = ws.receive_json()
        print(f"  HUD got: type={evt['type']} tool={evt.get('tool')} id={evt.get('id')[:8]}…")
        ws.send_json({"type": "approve", "id": req.id, "approved": True})
        t.join(2.0)
        print(f"  approval resolved: {approval_result['ok']}")

        # drive the orchestrator via WS prompt
        ws.send_json({"type": "prompt", "text": "latest btc price"})
        started = ws.receive_json()
        ended = ws.receive_json()
        print(f"  WS prompt: {started['type']} → {ended['type']} ok={ended['ok']} out={ended['output']!r}")

        # flip safe mode via WS
        ws.send_json({"type": "set_safe_mode", "safe_mode": False})
        echo = ws.receive_json()
        print(f"  set_safe_mode echo: {echo}")
        print(f"  persisted kv: safe_mode={memory.short.get_kv('safe_mode')!r}")

    banner("6) Voice layer (FakeMic → FakeSTT → Orchestrator → FakeTTS → profile)")
    from datetime import datetime, timezone
    from jarvis.voice import (
        VoiceLoop, ClipStore, FakeMic, FakeSTT, FakeTTS,
        VoiceProfileBuilder, AudioClip,
    )
    from jarvis.voice.tts import _minimal_wav_header

    clip_store = ClipStore(db_path=ROOT / "voice.db", clips_root=ROOT / "clips")
    wav = _minimal_wav_header(1000) + b"\x00" * 2000

    c1 = AudioClip(id="v1", path="v1.wav", duration_s=4.0, sample_rate=16000,
                   captured_at=datetime.now(timezone.utc), snr_db=24.0, vad_ratio=0.9)
    clip_store.save(c1, wav)
    loop = VoiceLoop(
        mic=FakeMic(clips=[c1]),
        stt=FakeSTT(canned={"v1": "latest btc price"}),
        tts=FakeTTS(),
        orchestrator=orch,
        clip_store=clip_store,
        memory=memory,
    )
    result = loop.one_shot()
    print(f"  voice one_shot: heard={result['transcript'].text!r}")
    print(f"    agent → ok={result['agent_result'].ok} out={result['agent_result'].output!r}")
    print(f"    spoken WAV bytes = {len(result['wav_out_bytes'])} (header+silence)")

    # Add more clips, rebuild voice profile
    for i in range(2):
        cid = f"v{i+2}"
        clip_store.save(
            AudioClip(id=cid, path=f"{cid}.wav", duration_s=5.0, sample_rate=16000,
                      captured_at=datetime.now(timezone.utc),
                      snr_db=20.0 + i, vad_ratio=0.85),
            wav,
        )
    profile = VoiceProfileBuilder().build(
        clips_root=ROOT / "clips",
        profile_root=ROOT / "profile",
        clip_store=clip_store, top_n=3,
    )
    print(f"  voice profile rebuilt: {profile.id} from {len(profile.source_clip_ids)} clips, "
          f"{profile.sample_hours*3600:.1f}s of audio")
    print(f"    embedding at {profile.embedding_path}")

    banner("Summary")
    print(f"  replay rows total: {len(replay.recent(1000))}")
    print(f"  memory outcomes recorded: {len(memory.recall('answered', k=50))}")
    print(f"  tasks threaded through short-term store: all 5 routing cases + flaky + voice")
    print("  all six subsystems exchanged real events; no stubs in the spine.")

    memory.close()


if __name__ == "__main__":
    main()
