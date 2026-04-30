"""Lightweight in-process session analytics (frustration / repeats)."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque


@dataclass
class SessionStats:
    messages: Deque[str] = field(default_factory=lambda: deque(maxlen=32))


_sessions: dict[str, SessionStats] = defaultdict(SessionStats)


def record_message(thread_id: str, text: str) -> None:
    _sessions[thread_id].messages.append(text.strip().lower())


def recent_messages(thread_id: str, n: int = 8) -> list[str]:
    s = _sessions[thread_id]
    return list(s.messages)[-n:]
