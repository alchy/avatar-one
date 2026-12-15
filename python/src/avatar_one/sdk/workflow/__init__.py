"""Jednotná orchestrace workflow (`avatar_one.sdk.workflow`) a události pro C++ GUI (`ithaca-job-events/1`)."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from typing import Callable

from .targets import TARGETS, MetricSpec, evaluate_metrics, rate_metric


@dataclass
class Review:
    """Výsledek QA brány jednoho kroku."""

    verdict: str  # "ok" | "check" | "reject"
    metrics: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


@dataclass
class Stage:
    """Jeden krok sjednoceného DAG pipeline."""

    id: str
    title: str
    fn: Callable[[dict], Review]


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


class Pipeline:
    """Deterministický běh kroků s jednotným hlášením `ithaca-job-events/1` a QA bránou."""

    def __init__(self, stages: list[Stage]):
        self.stages = stages

    def run(self, ctx: dict, stop_on_reject: bool = True) -> dict[str, Review]:
        results: dict[str, Review] = {}
        n = max(len(self.stages), 1)
        for i, stg in enumerate(self.stages):
            emit_event(stg.id, "running", i / n, stg.title)
            try:
                rev = stg.fn(ctx)
            except Exception as exc:
                rev = Review("reject", reasons=[str(exc)])
                results[stg.id] = rev
                emit_event(stg.id, "error", (i + 1) / n, str(exc))
                if stop_on_reject:
                    break
                continue
            results[stg.id] = rev
            emit_event(stg.id, rev.verdict, (i + 1) / n, "; ".join(rev.reasons), rev.metrics)
            if stop_on_reject and rev.verdict == "reject":
                break
        return results
