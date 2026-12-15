"""Jediný registr cílových metrik a QA brána pro `avatar-one` (`sdk.workflow.targets`)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    unit: str
    target: float
    warn: float
    higher_is_better: bool = False


TARGETS: dict[str, MetricSpec] = {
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
}


def rate_metric(key: str, value: float | None) -> str:
    """Hodnocení jedné metriky: `ok` | `warn` | `bad` | `info`."""
    spec = TARGETS.get(key)
    if spec is None or value is None:
        return "info"
    if spec.higher_is_better:
        if value >= spec.target:
            return "ok"
        return "warn" if value >= spec.warn else "bad"
    if value <= spec.target:
        return "ok"
    return "warn" if value <= spec.warn else "bad"


def evaluate_metrics(metrics: dict[str, float]) -> tuple[str, list[str]]:
    """Vyhodnotí slovník metrik proti `TARGETS` -> (`ok` | `check` | `reject`, důvody)."""
    bad, warn = [], []
    for k, v in metrics.items():
        if k not in TARGETS or v is None:
            continue
        r = rate_metric(k, float(v))
        if r == "bad":
            bad.append(f"{k}={v:.3g}")
        elif r == "warn":
            warn.append(f"{k}={v:.3g}")
    if len(bad) >= 3 or (metrics.get("kp_pct") is not None and float(metrics["kp_pct"]) > 4.0):
        return "reject", bad + warn
    if bad or warn:
        return "check", bad + warn
    return "ok", []
