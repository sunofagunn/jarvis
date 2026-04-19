import threading, time
import httpx
from jarvis.verifier.escalation import EscalationBus, NtfyClient
from jarvis.verifier.models import VerifierEvent, ApprovalRequest

def test_bus_publish_subscribe_roundtrip():
    bus = EscalationBus()
    got = []
    bus.subscribe(got.append)
    bus.publish(VerifierEvent(kind="warning", message="hi", payload={}))
    time.sleep(0.05)
    assert len(got) == 1 and got[0].message == "hi"

def test_bus_awaits_reply():
    bus = EscalationBus()
    ev = VerifierEvent(kind="ask_human", message="?", payload={})
    def respond():
        time.sleep(0.05)
        bus.reply(ev.id, {"answer": "yes"})
    threading.Thread(target=respond).start()
    reply = bus.wait_for_reply(ev.id, timeout=1.0)
    assert reply == {"answer": "yes"}

def test_bus_reply_timeout_returns_none():
    bus = EscalationBus()
    ev = VerifierEvent(kind="ask_human", message="?", payload={})
    reply = bus.wait_for_reply(ev.id, timeout=0.1)
    assert reply is None

def test_approval_publish_and_resolve():
    bus = EscalationBus()
    req = ApprovalRequest(tool="x", input={}, risky=True)
    def approver():
        time.sleep(0.05)
        bus.resolve_approval(req.id, approved=True)
    threading.Thread(target=approver).start()
    ok = bus.wait_for_approval(req, timeout=1.0)
    assert ok is True

def test_ntfy_post_uses_topic():
    calls = []
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((str(request.url), request.content.decode()))
        return httpx.Response(200)
    transport = httpx.MockTransport(handler)
    client = NtfyClient(base_url="https://ntfy.example", topic="jarvis-test",
                        transport=transport)
    client.post("hello", title="t")
    assert calls and "jarvis-test" in calls[0][0] and "hello" in calls[0][1]
