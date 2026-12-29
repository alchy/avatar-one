"""Typované aplikační služby L5 (`avatar_one.sdk.workflow.services`) bez závislosti na `argparse`."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ServiceResult:
    """Typovaný výsledek aplikační služby (`exit_code == 0` znamená úspěch)."""

    exit_code: int
    stage: str
    detail: str = ""
    out_path: pathlib.Path | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.exit_code == 0


def _opt_path(val: pathlib.Path | str | None) -> pathlib.Path | None:
    if val is None:
        return None
    s = str(val).strip()
    return pathlib.Path(s) if s else None


from .body_service import (  # noqa: E402
    BakeBodyConfig,
    FitBodyConfig,
    run_bake_body,
    run_fit_body,
)
from .export_service import (  # noqa: E402
    ExportGlbConfig,
    ExportVideoConfig,
    ImportVideoConfig,
    run_export_glb,
    run_export_video,
    run_import_video,
)
from .fit_service import (  # noqa: E402
    FitMotionConfig,
    run_fit_motion,
)
from .head_service import (  # noqa: E402
    FitHeadConfig,
    FitHeadStitchConfig,
    RenderHeadConfig,
    run_fit_head,
    run_fit_head_stitch,
    run_render_head,
)
from .metrics_service import (  # noqa: E402
    MotionMetricsConfig,
    run_motion_metrics,
)
from .nn_service import (  # noqa: E402
    GenMotionConfig,
    InferNnConfig,
    TrainMuscleRlConfig,
    TrainNnConfig,
    run_gen_motion,
    run_infer_nn,
    run_train_muscle_rl,
    run_train_nn,
)
from .runtime_service import (  # noqa: E402
    ExportPreviewConfig,
    RunBehaviorConfig,
    RuntimeDemoConfig,
    ScanClipsConfig,
    run_behavior_program,
    run_export_preview,
    run_runtime_demo,
    run_scan_clips,
)

__all__ = [
    "BakeBodyConfig",
    "ExportGlbConfig",
    "ExportPreviewConfig",
    "ExportVideoConfig",
    "FitBodyConfig",
    "FitHeadConfig",
    "FitHeadStitchConfig",
    "FitMotionConfig",
    "GenMotionConfig",
    "ImportVideoConfig",
    "InferNnConfig",
    "MotionMetricsConfig",
    "RenderHeadConfig",
    "RunBehaviorConfig",
    "RuntimeDemoConfig",
    "ScanClipsConfig",
    "ServiceResult",
    "TrainMuscleRlConfig",
    "TrainNnConfig",
    "run_bake_body",
    "run_behavior_program",
    "run_export_glb",
    "run_export_preview",
    "run_export_video",
    "run_fit_body",
    "run_fit_head",
    "run_fit_head_stitch",
    "run_fit_motion",
    "run_gen_motion",
    "run_import_video",
    "run_infer_nn",
    "run_motion_metrics",
    "run_render_head",
    "run_runtime_demo",
    "run_scan_clips",
    "run_train_muscle_rl",
    "run_train_nn",
]
