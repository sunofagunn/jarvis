# Transparent HUD — Design Spec

**Date:** 2026-04-18
**Parent:** `2026-04-18-jarvis-master-architecture.md`
**Depends on:** memory + verifier + orchestrator + control plane shipped
**Status:** Draft for user review

## 1. Purpose

Give Jarvis a single always-visible surface on your screen that (a) shows what it's doing right now, (b) asks for approval or input when the verifier needs a human, (c) lets you flip safe_mode on/off visibly, and (d) exposes a minimal command bar for quick voice/text input. Transparent, click-through by default, promoted to interactive only when Jarvis needs you.

This is the *visible kill-switch* `safe_mode=False` requires before anyone should flip it.

## 2. Non-goals

- Full settings UI — v1 is the HUD only. A settings app is a later subsystem.
- Multi-monitor placement logic — v1 puts the HUD on the main display. Multi-display positioning is a v2 polish.
- Rendering the full replay log. HUD shows the last 5 entries; a separate viewer opens on demand.

## 3. Architecture

Two processes:

```
┌──────────────────────────── Rust + WebView (Tauri) ────────────────────────────┐
│                                                                                  │
│  Transparent, always-on-top, click-through window (NSWindow.level .screenSaver)  │
│  React + TypeScript frontend                                                     │
│                                                                                  │
│  ws://127.0.0.1:4521  ◄────────────┐                                             │
└─────────────────────────────────────┼────────────────────────────────────────────┘
                                      │  WebSocket
┌─────────────────────────────────────┼────────────────────────────────────────────┐
│                                     │                                            │
│                                     ▼                                            │
│              Python HUD bridge (`jarvis.hud.server`)                             │
│              - starlette WS server on 127.0.0.1:4521                             │
│              - subscribes to EscalationBus → forwards events as JSON             │
│              - accepts user input: approvals, replies, safe_mode toggles         │
│              - forwards back into EscalationBus                                  │
└─────────────────────────────────────────────────────────────────────────────────-┘
```

The Tauri app is just a thin chrome; all state lives in the Python bridge. If Python dies, HUD shows "disconnected" and auto-reconnects.

## 4. What the HUD displays

Fixed 320×480 panel, bottom-right by default (configurable). Sections top-to-bottom:

1. **Header strip** — mic status (idle/listening/speaking) · current task slug · latency dot
2. **Now doing** — the action Jarvis is about to take or just took (1–2 lines, truncated)
3. **Approval slot** — when an `ApprovalRequest` is pending: title, tool, input preview, [Approve] [Deny] [Ask…] buttons
4. **Ask-human slot** — when a `VerifierEvent(kind="ask_human")` is pending: message, text input, [Send] button
5. **Safe mode strip** — big toggle: `SAFE` (orange) ↔ `LIVE` (red). Flipping to `LIVE` requires a 3-second hold.
6. **Last 5 replay rows** — collapsed list, click to expand
7. **Command bar** — single-line input, `Enter` submits a prompt directly into the orchestrator

The panel is 95% opaque when interactive, fades to 35% opacity after 4 s idle.

## 5. Interaction model

- **Click-through by default.** Mouse passes through the HUD to the app behind it. The HUD listens for `Cmd+Shift+J` to enter interactive mode; pressing `Esc` or clicking outside exits back to click-through.
- When an approval or ask-human event fires, the HUD flashes (brief high-opacity pulse) and forces interactive mode for 30 s — the user must click or dismiss.
- Keyboard-first: `Cmd+Shift+J` → focus, `Tab` / arrows to navigate sections, `Cmd+Enter` to approve/send, `Cmd+.` to deny.

## 6. Bridge protocol (WebSocket)

All messages are JSON; schema defined in Pydantic on both sides.

**Server → Client (events):**

```json
{"type": "task_started", "task_id": "t_42", "prompt": "refactor auth.py"}
{"type": "tool_call", "name": "control.click", "input": {...}, "ok": true, "attempts": 1}
{"type": "approval_request", "id": "ap_1", "tool": "control.click", "input": {...}}
{"type": "ask_human", "id": "ev_1", "message": "click failed after 2 attempts"}
{"type": "mode_changed", "mode": "autonomous"}
{"type": "safe_mode_changed", "safe_mode": false}
{"type": "replay_tail", "rows": [...]}
```

**Client → Server (commands):**

```json
{"type": "approve", "id": "ap_1", "approved": true}
{"type": "reply", "id": "ev_1", "payload": {"ok": true, "text": "use #submit-btn"}}
{"type": "set_mode", "mode": "confirm-everything"}
{"type": "set_safe_mode", "safe_mode": false}
{"type": "prompt", "text": "open chrome"}
{"type": "get_replay", "n": 5}
```

The bridge forwards approvals/replies/mode changes to the `EscalationBus` / `Memory.short.set_kv`, and forwards `prompt` messages to the orchestrator.

## 7. Python bridge (`jarvis.hud`)

Three modules:

| Module | Responsibility |
|---|---|
| `server.py` | Starlette WebSocket server on `127.0.0.1:4521`; per-connection message loop |
| `protocol.py` | Pydantic models for every event/command; validation + discriminator |
| `bridge.py` | Wires server ↔ EscalationBus + Orchestrator + Memory; the public surface |

The Tauri app connects to `ws://127.0.0.1:4521` on startup. The bridge can run headless (no Tauri) for tests and CI; fakes just speak the protocol directly.

## 8. Tauri frontend

Minimal footprint: Rust `main.rs` that opens a transparent borderless click-through window pointing at `dist/index.html`, plus a small React app:

```
tauri/
├── Cargo.toml
├── src-tauri/
│   ├── Cargo.toml
│   ├── tauri.conf.json         # window: transparent, always-on-top, level=screenSaver, decorations=false
│   └── src/main.rs             # set window level + ignore_cursor_events by default; IPC command to toggle
└── ui/
    ├── package.json            # vite + react + tailwind
    ├── index.html
    └── src/
        ├── main.tsx
        ├── App.tsx
        ├── components/
        │   ├── Header.tsx
        │   ├── NowDoing.tsx
        │   ├── Approval.tsx
        │   ├── AskHuman.tsx
        │   ├── SafeMode.tsx
        │   ├── ReplayTail.tsx
        │   └── CommandBar.tsx
        └── ws.ts               # typed client for the bridge protocol
```

Build: `cd tauri && npm install && npm run tauri dev` in development; `npm run tauri build` produces a signed `.app` bundle.

## 9. Isolation & testability

**Bridge tests** (Python-only, 100% headless):

- `test_protocol.py` — Pydantic round-trips for every message type
- `test_server.py` — a `httpx`/`starlette.testclient` spins the WS server in-process; assert event forwarding and command handling against stub EscalationBus + stub Orchestrator
- `test_bridge_integration.py` — end-to-end: approval request appears on WS, client replies, bus records the approval

**Frontend tests** — Vitest unit tests on components; Playwright e2e test that opens a local Tauri build, posts a fake WS event, asserts the UI renders it. **Out of scope for Python test suite** — covered in `tauri/ui/` with its own CI step. The Python subagents don't touch this layer in v1.

## 10. Failure modes

- **WS port in use** → bridge tries 4521, then 4522–4525, writes chosen port to `~/.jarvis/hud.port`. Tauri reads that file before connecting.
- **Client disconnects mid-approval** → approval remains in EscalationBus waiting for any channel (HUD *or* iPhone ntfy) to resolve it. Verifier timeout still applies.
- **Bridge crashes** → verifier events queue in EscalationBus; next subscriber resumes. Tauri shows "reconnecting" overlay.
- **Tauri app not installed** → headless operation is first-class; all commands still work via `jarvis hud` CLI that prints approvals to stdout and reads replies from stdin.

## 11. Acceptance criteria

- Bridge's `/ws` endpoint accepts a connection and emits `{"type":"hello","version":1}` within 200 ms.
- `ApprovalRequest` on the bus → exactly one `approval_request` WS message forwarded; client `approve` reply resolves the bus event.
- `VerifierEvent(kind="ask_human")` → exactly one `ask_human` WS message; `reply` command resolves the bus event with the provided payload.
- `set_safe_mode` command over WS writes `"safe_mode"` kv in the Memory short-term store.
- `prompt` command triggers `Orchestrator.handle(...)` exactly once and returns a `task_started` event followed by a `task_ended` event when it returns.
- A round-trip over the WS (connect → send approve → receive ack) completes in < 100 ms on loopback.

## 12. Resolved decisions

- **Tech:** Tauri + React frontend, Python + Starlette bridge over WebSocket. Tauri because we want a native-window transparent overlay with click-through, which Electron handles worse on macOS. React because it's the quickest path and later HUD iterations benefit from the component ecosystem.
- **Port:** 4521 default, file-published fallback if unavailable.
- **Auth:** loopback only (no token) in v1. If the user ever wants remote HUD (e.g., from iPad on the same Wi-Fi), we add a token. Not now.
- **First PR scope:** Python bridge + headless CLI fallback + Python tests. Tauri frontend scaffold exists but its TS/Rust work is called out as a follow-up "HUD-UI" mini-subsystem — keeps the Python test suite green and the subagent dispatch tractable.
