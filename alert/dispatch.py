"""Alert dispatch with an allow-list guard.

The guard is the security bridge: an alert may only ever be sent to an explicitly
allow-listed channel. Any attempt to dispatch to an unlisted channel is blocked and
audited — never sent. This is deliberately unit-tested (see tests/test_alert.py) so
the guarantee is demonstrable, not just claimed.
"""
from __future__ import annotations
from typing import Callable
from .audit import audit_log

# The ONLY channels an alert may be delivered to.
ALLOWED_CHANNELS = frozenset({"email", "webhook", "sms"})


class ChannelNotAllowed(Exception):
    """Raised when dispatch is attempted to a non-allow-listed channel."""


def dispatch(channel: str, message: str, sender: Callable[[str, str], bool] | None = None) -> dict:
    """Attempt to deliver `message` via `channel`.

    Returns an audit record. Blocks (raises ChannelNotAllowed) and audits if the
    channel is not allow-listed. `sender` is injected so tests never send anything
    real; in production you wire a real email/webhook/SMS client here.
    """
    if channel not in ALLOWED_CHANNELS:
        rec = audit_log(action="dispatch", channel=channel, allowed=False, delivered=False,
                        detail="blocked: channel not allow-listed")
        raise ChannelNotAllowed(f"channel {channel!r} is not allow-listed")

    delivered = True
    if sender is not None:
        delivered = bool(sender(channel, message))
    return audit_log(action="dispatch", channel=channel, allowed=True, delivered=delivered,
                     detail=message[:200])
