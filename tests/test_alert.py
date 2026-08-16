"""Alert tests — these PROVE the security guard, not just describe it."""
import os
import pytest

from alert.rules import AlertThresholds, evaluate, AlertStatus
from alert.dispatch import dispatch, ChannelNotAllowed, ALLOWED_CHANNELS


def test_thresholds_reject_bad_config():
    with pytest.raises(ValueError):
        AlertThresholds(low_m=5.0, high_m=1.0)  # high must exceed low


def test_evaluate_classifies():
    thr = AlertThresholds(low_m=1.0, high_m=4.0)
    assert evaluate(0.5, thr) is AlertStatus.LOW
    assert evaluate(2.0, thr) is AlertStatus.OK
    assert evaluate(4.5, thr) is AlertStatus.HIGH


def test_dispatch_allows_listed_channel(tmp_path):
    os.environ["LWL_AUDIT_PATH"] = str(tmp_path / "audit.log")
    sent = {}

    def sender(ch, msg):
        sent[ch] = msg
        return True

    rec = dispatch("email", "level HIGH 4.5m", sender=sender)
    assert rec["allowed"] is True and rec["delivered"] is True
    assert sent["email"].startswith("level HIGH")


def test_dispatch_blocks_unlisted_channel(tmp_path):
    os.environ["LWL_AUDIT_PATH"] = str(tmp_path / "audit.log")
    leaked = {"called": False}

    def sender(ch, msg):
        leaked["called"] = True
        return True

    # 'telegram' is NOT in the allow-list -> must be blocked and sender never called
    assert "telegram" not in ALLOWED_CHANNELS
    with pytest.raises(ChannelNotAllowed):
        dispatch("telegram", "should never send", sender=sender)
    assert leaked["called"] is False

    # and the block was audited
    with open(os.environ["LWL_AUDIT_PATH"], encoding="utf-8") as fh:
        log = fh.read()
    assert '"allowed": false' in log and '"delivered": false' in log
