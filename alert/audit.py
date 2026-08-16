"""Structured, append-only audit log for every dispatch decision."""
from __future__ import annotations
import json
import os
from datetime import datetime, timezone

def _audit_path() -> str:
    # read at call time so tests / deployments can point it wherever they like
    return os.environ.get("LWL_AUDIT_PATH", "audit.log")


def audit_log(**fields) -> dict:
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fields}
    try:
        with open(_audit_path(), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    except OSError:
        pass  # never let auditing crash the alert path
    return rec
