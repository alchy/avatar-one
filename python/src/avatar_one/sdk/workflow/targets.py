"""Jediný registr cílových metrik a QA brána pro `avatar-one` (`sdk.workflow.targets`)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    unit: str
    target: float
    warn: float
    higher_is_better: bool = False


TARGETS: dict[str, MetricSpec] = {
    # Legacy spacetime/1 QA metriky
    "kp_pct": MetricSpec("kp_pct", "2D chyba bodů", "% H", 2.0, 3.0),
    "head_kp_pct": MetricSpec("head_kp_pct", "2D chyba hlavy", "% H", 1.5, 2.5),
    "iou_cap": MetricSpec("iou_cap", "IoU siluety", "", 0.76, 0.70, higher_is_better=True),
    "anat": MetricSpec("anat", "Anatomická porušení", "rad²", 0.01, 0.02),
    "col_mm": MetricSpec("col_mm", "Kolize kapslí", "mm", 1.0, 5.0),
    "wrist_p90": MetricSpec("wrist_p90", "Zápěstí rychlost p90", "m/s", 3.5, 7.0),
    "wrist_acc_p90": MetricSpec("wrist_acc_p90", "Zápěstí zrychlení p90", "m/s²", 15.0, 22.5),
    "arm_flips": MetricSpec("arm_flips", "Přeskoky paže v hloubce", "×", 0.0, 2.0),
    "com_acc_p95": MetricSpec("com_acc_p95", "Těžiště zrychlení p95", "m/s²", 3.0, 6.0),
    "com_teeth": MetricSpec("com_teeth", "Zuby těžiště", "×", 0.0, 2.0),
    "head_acc_p90": MetricSpec("head_acc_p90", "Hlava zrychlení p90", "m/s²", 3.0, 6.0),
    "atlas_p95_deg": MetricSpec("atlas_p95_deg", "Kývnutí atlasu p95", "°", 15.0, 22.5),
    "neck_bend_p95_deg": MetricSpec("neck_bend_p95_deg", "Úklon krku p95", "°", 15.0, 22.5),
    "foot_slide_cm": MetricSpec("foot_slide_cm", "Skluz chodidel", "cm/s", 5.0, 10.0),
    "head_outline_mm": MetricSpec("head_outline_mm", "Obrys 3D hlavy", "mm", 5.0, 10.0),
    # Kanonické metriky `evaluate_motion_clip` (`ithaca-motion-metrics/1`)
    "iou": MetricSpec("iou", "IoU siluety", "", 0.74, 0.68, higher_is_better=True),
    "precniva_pct": MetricSpec("precniva_pct", "Přečnívání siluety", "%", 8.0, 14.0),
    "nedoplni_pct": MetricSpec("nedoplni_pct", "Nedoplnění siluety", "%", 22.0, 28.0),
    "skluz_ms": MetricSpec("skluz_ms", "Skluz oporného chodidla", "m/s", 0.06, 0.14),
    "spin_stoj_100": MetricSpec("spin_stoj_100", "Rotace stojících chodidel", "/100", 12.0, 25.0),
    "otoc_bez_kroku_100": MetricSpec("otoc_bez_kroku_100", "Otočky bez kroku", "/100", 1.0, 3.0),
    "skoky_100": MetricSpec("skoky_100", "Skoky kloubů", "/100", 0.5, 2.0),
    "kp2d_med_px": MetricSpec("kp2d_med_px", "2D mediánová chyba bodů", "px", 15.0, 25.0),
}


def _finite_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        val = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def rate_metric(key: str, value: float | None) -> str:
    """Hodnocení jedné metriky: `ok` | `warn` | `bad` | `info`."""
    spec = TARGETS.get(key)
    val = _finite_float(value)
    if spec is None or val is None:
        return "info"
    if spec.higher_is_better:
        if val >= spec.target:
            return "ok"
        return "warn" if val >= spec.warn else "bad"
    if val <= spec.target:
        return "ok"
    return "warn" if val <= spec.warn else "bad"


def evaluate_metrics(metrics: Mapping[str, object]) -> tuple[str, list[str]]:
    """Vyhodnotí slovník metrik proti `TARGETS` -> (`ok` | `check` | `reject`, důvody)."""
    bad: list[str] = []
    warn: list[str] = []
    for k, v in metrics.items():
        if k not in TARGETS:
            continue
        val = _finite_float(v)
        if val is None:
            continue
        r = rate_metric(k, val)
        if r == "bad":
            bad.append(f"{k}={val:.3g}")
        elif r == "warn":
            warn.append(f"{k}={val:.3g}")
    kp_val = _finite_float(metrics.get("kp_pct"))
    if len(bad) >= 3 or (kp_val is not None and kp_val > 4.0):
        return "reject", bad + warn
    if bad or warn:
        return "check", bad + warn
    return "ok", []


def evaluate_benchmark_suite(clip_metrics: Mapping[str, Mapping[str, object]]) -> dict:
    """Agreguje QA verdikty (`ok` | `check` | `reject`), průměrné `iou`, `skluz_ms` a důvody přes sadu klipů."""
    counts = {"ok": 0, "check": 0, "reject": 0}
    clips_out: dict[str, dict[str, object]] = {}
    metric_vals: dict[str, list[float]] = {}

    for clip_id, metrics in clip_metrics.items():
        verdict, reasons = evaluate_metrics(metrics)
        counts[verdict] += 1
        clips_out[clip_id] = {"verdict": verdict, "reasons": reasons}
        for k, v in metrics.items():
            if k not in TARGETS:
                continue
            val = _finite_float(v)
            if val is not None:
                metric_vals.setdefault(k, []).append(val)

    if counts["reject"] > 0:
        overall = "reject"
    elif counts["check"] > 0:
        overall = "check"
    else:
        overall = "ok"

    means = {k: round(sum(vs) / len(vs), 4) for k, vs in metric_vals.items() if vs}
    return {
        "verdict": overall,
        "n_clips": len(clip_metrics),
        "counts": counts,
        "mean_iou": means.get("iou"),
        "mean_skluz_ms": means.get("skluz_ms"),
        "means": means,
        "clips": clips_out,
    }


__all__ = [
    "TARGETS",
    "MetricSpec",
    "evaluate_benchmark_suite",
    "evaluate_metrics",
    "rate_metric",
]
