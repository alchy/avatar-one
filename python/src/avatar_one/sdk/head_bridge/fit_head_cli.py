"""Tenký CLI wrapper pro C++ `avatar-fit-head-editor` (`./run-gui-head.sh`) -> `run_fit_head_stitch`."""

from __future__ import annotations

import argparse
import importlib

from avatar_one.sdk.core.paths import REPO_ROOT


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fit head bank onto body rest mesh for avatar-fit-head-editor")
    ap.add_argument("--bank-dir", type=str, default="")
    ap.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "data" / "derived" / "head_fit_editor"))
    ap.add_argument("--params-json", type=str, default="")
    ap.add_argument("--scale-override", type=float, default=1.0)
    ap.add_argument("--neck-y-offset-mm", type=float, default=0.0)
    ap.add_argument("--save-fitted", type=str, default="")
    ap.add_argument(
        "--body-source",
        choices=("auto", "final", "base"),
        default="auto",
        help="auto/final = default_body_rig.npz (pokud existuje), base = původní base_rig.npz",
    )
    args = ap.parse_args(argv)

    head_svc = importlib.import_module("avatar_one.sdk.workflow.services.head_service")
    cfg = head_svc.FitHeadStitchConfig(
        bank_dir=args.bank_dir or None,
        out_dir=args.out_dir or None,
        params_json=args.params_json or None,
        scale_override=float(args.scale_override),
        neck_y_offset_mm=float(args.neck_y_offset_mm),
        save_fitted=args.save_fitted or "",
        body_source=args.body_source,
        repo=REPO_ROOT,
    )
    return int(head_svc.run_fit_head_stitch(cfg).exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
