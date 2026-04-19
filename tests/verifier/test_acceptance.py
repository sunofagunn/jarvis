import time, httpx
from jarvis.verifier import (
    verified, VerifierRuntime, EscalationBus, NtfyClient, Presence, ReplayLog,
)

def test_ask_human_escalates_to_ntfy_when_afk(tmp_path):
    posts = []
    def handler(req: httpx.Request) -> httpx.Response:
        posts.append(req.content.decode())
        return httpx.Response(200)
    transport = httpx.MockTransport(handler)
    ntfy = NtfyClient(base_url="https://ntfy.example", topic="j-test", transport=transport)

    bus = EscalationBus()
    # subscriber forwards ask_human events to ntfy when AFK
    presence = Presence(is_afk_override=True)
    def forward(ev):
        if ev.kind == "ask_human" and presence.is_afk(0):
            ntfy.post(ev.message, title="Jarvis needs you")
    bus.subscribe(forward)

    rt = VerifierRuntime(
        replay=ReplayLog(tmp_path / "r"),
        bus=bus, presence=presence,
        mode_provider=lambda: "autonomous",
        ask_human_timeout=0.2, approval_timeout=0.2,
    )

    @verified(name="flaky", runtime=rt, postcheck=lambda i, o: False, max_retries=1)
    def f():
        return {"x": 1}

    r = f()
    assert r.ok is False
    assert len(posts) == 1 and "flaky failed" in posts[0]

def test_full_suite_undoable_path(tmp_path):
    bus = EscalationBus()
    rt = VerifierRuntime(
        replay=ReplayLog(tmp_path / "r"),
        bus=bus, presence=Presence(is_afk_override=False),
        mode_provider=lambda: "autonomous",
    )
    state = {"created": False}
    def undo(inp, out):
        state["created"] = False
        return {"undone": True}
    @verified(name="create", runtime=rt, postcheck=lambda i, o: True, undo=undo)
    def create():
        state["created"] = True
        return {"id": 1}
    create()
    row = rt.replay.undo_last()
    assert row and row.tool == "create"
