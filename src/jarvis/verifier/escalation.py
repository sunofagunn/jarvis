from __future__ import annotations
import threading
from typing import Callable
import httpx
from jarvis.verifier.models import VerifierEvent, ApprovalRequest

Subscriber = Callable[[VerifierEvent], None]

class EscalationBus:
    def __init__(self):
        self._subs: list[Subscriber] = []
        self._lock = threading.Lock()
        self._replies: dict[str, dict] = {}
        self._reply_events: dict[str, threading.Event] = {}
        self._approvals: dict[str, bool] = {}
        self._approval_events: dict[str, threading.Event] = {}

    def subscribe(self, fn: Subscriber) -> None:
        with self._lock:
            self._subs.append(fn)

    def publish(self, event: VerifierEvent) -> None:
        with self._lock:
            subs = list(self._subs)
        for s in subs:
            try:
                s(event)
            except Exception:
                pass

    # ask_human replies
    def wait_for_reply(self, event_id: str, timeout: float) -> dict | None:
        ev = self._reply_events.setdefault(event_id, threading.Event())
        if ev.wait(timeout):
            return self._replies.pop(event_id, None)
        return None

    def reply(self, event_id: str, payload: dict) -> None:
        self._replies[event_id] = payload
        self._reply_events.setdefault(event_id, threading.Event()).set()

    # approvals
    def publish_approval(self, req: ApprovalRequest) -> None:
        self.publish(VerifierEvent(
            id=req.id, kind="approval",
            message=f"approve {req.tool}?", payload=req.model_dump(mode="json"),
        ))

    def wait_for_approval(self, req: ApprovalRequest, timeout: float) -> bool:
        ev = self._approval_events.setdefault(req.id, threading.Event())
        self.publish_approval(req)
        if ev.wait(timeout):
            return self._approvals.pop(req.id, False)
        return False

    def resolve_approval(self, request_id: str, approved: bool) -> None:
        self._approvals[request_id] = approved
        self._approval_events.setdefault(request_id, threading.Event()).set()


class NtfyClient:
    def __init__(self, base_url: str, topic: str, *, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.topic = topic
        self._client = httpx.Client(base_url=self.base_url, transport=transport, timeout=5.0)

    def post(self, body: str, *, title: str = "Jarvis") -> None:
        url = f"{self.base_url}/{self.topic}"
        self._client.post(url, content=body.encode(), headers={"Title": title})

    def close(self) -> None:
        self._client.close()
