# src/jarvis/hud/server.py
from __future__ import annotations
import asyncio, json, os, threading
from pathlib import Path
from typing import Callable
from starlette.applications import Starlette
from starlette.responses import JSONResponse, FileResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect
from jarvis.hud.protocol import Event

STATIC_DIR = Path(__file__).parent / "static"

class WsConnections:
    """Tracks active WS connections and broadcasts events from any thread."""
    def __init__(self):
        self._conns: list["ClientChannel"] = []
        self._lock = threading.Lock()

    def add(self, ch: "ClientChannel") -> None:
        with self._lock:
            self._conns.append(ch)

    def remove(self, ch: "ClientChannel") -> None:
        with self._lock:
            try:
                self._conns.remove(ch)
            except ValueError:
                pass

    def broadcast_event(self, evt: Event) -> None:
        data = evt.model_dump_json()
        with self._lock:
            targets = list(self._conns)
        for t in targets:
            t.push_nowait(data)

class ClientChannel:
    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.queue: asyncio.Queue[str] = asyncio.Queue()

    def push_nowait(self, data: str) -> None:
        # thread-safe put into an asyncio queue owned by `loop`
        self.loop.call_soon_threadsafe(self.queue.put_nowait, data)

def build_app(bridge, conns: WsConnections) -> Starlette:
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        loop = asyncio.get_running_loop()
        ch = ClientChannel(loop)
        conns.add(ch)
        # send hello immediately
        from jarvis.hud.protocol import Hello
        await ws.send_text(Hello().model_dump_json())

        async def sender():
            try:
                while True:
                    msg = await ch.queue.get()
                    await ws.send_text(msg)
            except Exception:
                return

        send_task = asyncio.create_task(sender())
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    bridge.handle_command(raw)
                except Exception as e:
                    await ws.send_text(json.dumps({"type":"error","reason":str(e)}))
        except WebSocketDisconnect:
            pass
        finally:
            send_task.cancel()
            conns.remove(ch)

    async def index(request):
        idx = STATIC_DIR / "index.html"
        if idx.exists():
            return FileResponse(str(idx))
        return Response("HUD frontend not built.", status_code=404)

    async def voice_status(request):
        profile_dir = Path(os.path.expanduser("~/.jarvis/voice/profile"))
        ref = profile_dir / "reference.wav"
        emb = profile_dir / "speaker_embedding.npy"
        return JSONResponse({
            "cloned": ref.exists() and emb.exists(),
            "reference_path": str(ref) if ref.exists() else None,
            "embedding_path": str(emb) if emb.exists() else None,
        })

    routes = [
        Route("/", index),
        Route("/api/voice-status", voice_status),
        WebSocketRoute("/ws", ws_endpoint),
    ]
    if STATIC_DIR.exists():
        routes.insert(1, Mount("/static", app=StaticFiles(directory=str(STATIC_DIR))))
    return Starlette(routes=routes)

def serve(bridge, host: str = "127.0.0.1", port: int = 4521) -> None:
    """Blocking; run inside a thread or asyncio.run directly."""
    import uvicorn
    conns = WsConnections()
    # re-attach bridge emit to broadcast
    bridge.emit = conns.broadcast_event
    if not bridge._attached:
        bridge.attach()
    app = build_app(bridge, conns)
    uvicorn.run(app, host=host, port=port, log_level="warning")
