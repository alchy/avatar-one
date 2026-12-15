"""Jednotná orchestrace workflow (`avatar_one.sdk.workflow`) a události pro C++ GUI (`ithaca-job-events/1`)."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field


@dataclass
class Review:
    """Výsledek QA brány jednoho kroku."""

    verdict: str  # "ok" | "check" | "reject"
    metrics: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


def emit_event(stage: str, status: str, progress: float = 0.0, detail: str = "", metrics: dict | None = None) -> dict:
    """Vypíše JSONL událost `ithaca-job-events/1` na stdout (čte C++ GUI nad `ithaca-lib`)."""
    ev = {
        "schema": "ithaca-job-events/1",
        "ts": round(time.time(), 3),
        "stage": stage,
        "status": status,
        "progress": round(float(progress), 4),
        "detail": detail,
        "metrics": metrics or {},
    }
    print(json.dumps(ev, ensure_ascii=False), file=sys.stdout, flush=True)
    return ev
