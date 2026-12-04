"""Lightweight asyncio broadcast hub for server-sent events over WebSocket.

Consumers call subscribe() to get a queue, then read from it.
Producers call emit() from anywhere — sync or async — to fan out to all
connected clients. The hub is intentionally simple: no persistence, no
delivery guarantees, fire-and-forget.

Event shape:
  {"type": "<domain>.<event>", "ts": "<iso8601>", ...payload}

Reserved event type namespaces:
  research.*   — deep research lifecycle (started, in_progress, completed, error, cancelled)
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

_subscribers: set[asyncio.Queue] = set()


def subscribe() -> asyncio.Queue:
    q: asyncio.Queue = asyncio.Queue()
    _subscribers.add(q)
    return q


def unsubscribe(q: asyncio.Queue) -> None:
    _subscribers.discard(q)


def emit(event_type: str, **payload) -> None:
    """Broadcast an event to all connected subscribers (non-blocking)."""
    event = {"type": event_type, "ts": datetime.now(UTC).isoformat(timespec="seconds"), **payload}
    for q in list(_subscribers):
        q.put_nowait(event)
