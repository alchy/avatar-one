"""CLI vstupní bod `python -m avatar_one.sdk.workflow` (volá i C++ editor `avatar-one-gui`).

Všechny těžké importy (numpy, torch, cv2) jsou líné uvnitř příkazů, aby `--version` a `list-actions`
fungovaly okamžitě i pod holým systémovým Pythonem.
"""

from __future__ import annotations

import argparse
import pathlib

from avatar_one.sdk import VERSION
from avatar_one.sdk.core.paths import REPO_ROOT
from avatar_one.sdk.workflow.cli_export import (
    _cmd_export_glb,
    _cmd_export_video,
    _cmd_import_video,
)
from avatar_one.sdk.workflow.cli_fit import (
    _cmd_bake_body,
    _cmd_fit_body,
    _cmd_fit_motion,
)
from avatar_one.sdk.workflow.cli_head import (
    _cmd_fit_head,
    _cmd_fit_head_stitch,
    _cmd_render_head,
)
from avatar_one.sdk.workflow.cli_helpers import (  # noqa: F401
    _build_cameras_and_kp2d,
    _default_template,
    _load_clip_from_arrays_npz,
    _make_demo_clip,
)
from avatar_one.sdk.workflow.cli_metrics import _cmd_motion_metrics
from avatar_one.sdk.workflow.cli_nn import (
    _cmd_gen_motion,
    _cmd_infer_nn,
    _cmd_train_muscle_rl,
    _cmd_train_nn,
)
from avatar_one.sdk.workflow.cli_runtime import (
    EDITOR_ACTIONS,  # noqa: F401
    _cmd_demo_tour,
    _cmd_export_preview,
    _cmd_list_actions,
    _cmd_list_avatars,
    _cmd_run_behavior,
    _cmd_runtime_demo,
    _cmd_scan_clips,
)

REPO = REPO_ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=f"avatar-one SDK workflow CLI (v{VERSION})")
    ap.add_argument("--version", action="store_true", help="Vypíše verzi SDK")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("list-actions", help="Vypíše JSON seznam všech podporovaných akcí editoru")

    p_la = sub.add_parser("list-avatars", help="Vypíše JSON seznam všech per-subject projektů v data/avatars/")
    p_la.add_argument("--root", type=str, default="", help="Volitelná kořenová složka repozitáře")

    p_sc = sub.add_parser("scan-clips", help="Najde dostupné reálné .arrays.npz klipy a videa")
    p_sc.add_argument("--root", type=str, default="", help="Volitelná kořenová složka k prohledání")
    p_sc.add_argument("--out", type=str, default="", help="Volitelná cesta k uložení clips_index.json")

    p_ep = sub.add_parser("export-preview", help="Vyexportuje 3D trajektorii 25 kloubů, kapslí těla a video overlay do preview_frames.json")
    p_ep.add_argument("--arrays", type=str, default="", help="Cesta k .arrays.npz")
    p_ep.add_argument("--video", type=str, default="", help="Volitelná cesta k reálnému videu pro overlay s konturou")
    p_ep.add_argument("--avatar", type=str, default="", help="Volitelný název (avatar_100/101/102) nebo cesta k zapečené UV textuře těla")
    p_ep.add_argument("--program", type=str, default="", help="Volitelný scénář chování JSON")
    p_ep.add_argument("--avatar-id", type=str, default="", help="Volitelné ID subjektu (izolovaný projekt v data/avatars/<id>)")
    p_ep.add_argument("--head-bank", type=str, default="", help="Volitelná cesta k bance hlavy (HEAD-IMPORTER.md, výchozí assets/default_head)")
    p_ep.add_argument("--with-mirror", action="store_true", help="Spojí originální klip a jeho zrcadlovou kopii (orig + mirror) do jedné smyčky")
    p_ep.add_argument("--out", type=str, default="", help="Výstupní JSON (výchozí preview_frames.json)")

    p_fm = sub.add_parser("fit-motion", help="Časoprostorový fit pohybu (spacetime/1)")
    p_fm.add_argument("--arrays", type=str, default="", help="Cesta ke vstupnímu .arrays.npz")
    p_fm.add_argument("--warm-start", type=str, default="", help="Volitelný FitNet .nn.npz warm-start")
    p_fm.add_argument("--fit-proportions", action="store_true", help="Optimalizovat sdílené proporce postavy")
    p_fm.add_argument("--max-iters", type=int, default=15)
    p_fm.add_argument("--max-tilt-rate", type=float, default=20.0, help="Max rychlost náklonu trupu (°/s, výchozí 20)")
    p_fm.add_argument("--no-auto-tilt-rate", action="store_true", help="Vypnout adaptivní úpravu limitu náklonu podle dynamiky videa")
    p_fm.add_argument("--in-place", action="store_true", help="Atomicky aktualizuje zdrojový .arrays.npz")
    p_fm.add_argument("--no-physics", action="store_true", help="Přeskočí fyzikální post-refiner (self-collision + footprint)")
    p_fm.add_argument("--no-preview", action="store_true", help="Přeskočí generování preview_frames.json")
    p_fm.add_argument("--out", type=str, default="")

    p_fb = sub.add_parser("fit-body", help="Fit uniformní škály / 3D tvaru postavy + extrakce knihovny gest")
    p_fb.add_argument("--arrays", type=str, default="", help="Cesta ke vstupnímu .arrays.npz")
    p_fb.add_argument("--avatar-id", type=str, default="", help="Volitelné ID subjektu (izolovaný projekt v data/avatars/<id>)")
    p_fb.add_argument("--out-dir", type=str, default="")

    p_nn = sub.add_parser("train-nn", help="Kumulativní učení FitNet z spacetime/1 klipů (teacher + replay)")
    p_nn.add_argument("--arrays", nargs="*", default=[], help="Jeden nebo více .arrays.npz klipů")
    p_nn.add_argument("--all", action="store_true", help="Trénuj kumulativně na všech dostupných klipech z clips_index.json")
    p_nn.add_argument("--no-replay", action="store_true", help="Bez replay starších klipů při tréninku na --arrays")
    p_nn.add_argument("--scratch", action="store_true", help="Začít od nuly místo navázání na poslední checkpoint")
    p_nn.add_argument("--steps", type=int, default=20)
    p_nn.add_argument("--lr", type=float, default=3e-4)
    p_nn.add_argument("--ckpt-in", type=str, default="", help="Volitelný vstupní checkpoint pro doučení")
    p_nn.add_argument("--out", type=str, default="")

    p_in = sub.add_parser("infer-nn", help="Rychlá predikce FitNet + refine.py -> preview_frames.json")
    p_in.add_argument("--arrays", type=str, default="", help="Cesta k .arrays.npz")
    p_in.add_argument("--video", type=str, default="", help="Volitelná cesta k videu pro DQS overlay")
    p_in.add_argument("--body-shape", type=str, default="", help="Volitelná cesta k body_shape.json")
    p_in.add_argument("--ckpt", type=str, default="", help="Volitelná cesta k .pt checkpointu FitNet")
    p_in.add_argument("--refine", type=int, default=35, help="Kroky refine.py (0 = surový FitNet)")
    p_in.add_argument("--avatar", type=str, default="", help="Volitelný název (avatar_100/101/102) nebo cesta k UV textuře těla")
    p_in.add_argument("--head-bank", type=str, default="", help="Volitelná cesta k bance hlavy (HEAD-IMPORTER.md / fitted_head)")
    p_in.add_argument("--out", type=str, default="", help="Výstupní preview_frames.json")
    p_in.add_argument("--progress-every", type=int, default=2, help="Interval živého náhledu iterací (kroky)")
    p_in.add_argument("--no-live-preview", action="store_true", help="Vypnout průběžné ukládání live_iter.png/json")

    p_hd = sub.add_parser("fit-head", help="Multi-view fit 3D hlavy (+ volitelný 4K UV bake)")
    p_hd.add_argument("--meta-dir", type=str, default="")
    p_hd.add_argument("--video", type=str, default="")
    p_hd.add_argument("--template-mesh", type=str, default="")
    p_hd.add_argument("--max-views", type=int, default=8)
    p_hd.add_argument("--bake-res", type=int, default=1024)
    p_hd.add_argument("--avatar-id", type=str, default="", help="Volitelné ID subjektu (izolovaný projekt v data/avatars/<id>)")
    p_hd.add_argument("--out-dir", type=str, default="")

    p_rh = sub.add_parser("render-head", help="Aplikuje C2 mimiku + gaze na 3D hlavu a vyrenderuje pixel-level head_render.png")
    p_rh.add_argument("--mesh", type=str, default="")
    p_rh.add_argument("--texture", type=str, default="")
    p_rh.add_argument("--jaw-open", type=float, default=0.0)
    p_rh.add_argument("--smile", type=float, default=0.15)
    p_rh.add_argument("--brow-raise", type=float, default=0.0)
    p_rh.add_argument("--blink", type=float, default=0.0)
    p_rh.add_argument("--gaze-yaw", type=float, default=0.0)
    p_rh.add_argument("--gaze-pitch", type=float, default=0.0)
    p_rh.add_argument("--size", type=int, default=512)
    p_rh.add_argument("--out", type=str, default="")

    p_hs = sub.add_parser("fit-head-stitch", help="Hermite C1 + meridian spline přišití banky hlavy na tělový rig (ITHM v1)")
    p_hs.add_argument("--bank-dir", type=str, default="")
    p_hs.add_argument("--out-dir", type=str, default="")
    p_hs.add_argument("--params-json", type=str, default="")
    p_hs.add_argument("--scale-override", type=float, default=1.0)
    p_hs.add_argument("--neck-y-offset-mm", type=float, default=0.0)
    p_hs.add_argument("--save-fitted", type=str, default="")
    p_hs.add_argument("--body-source", choices=("auto", "final", "base"), default="auto")

    p_bh = sub.add_parser("run-behavior", help="Spustí programovatelný scénář chování a výrazů (ithaca-behavior/1)")
    p_bh.add_argument("--program", type=str, default="", help="Cesta k JSON scénáři chování")
    p_bh.add_argument("--clip", type=str, default="", help="Volitelný podkladový MotionClip (.arrays.npz)")
    p_bh.add_argument("--fps", type=float, default=30.0)
    p_bh.add_argument("--out", type=str, default="")

    p_rt = sub.add_parser("runtime-demo", help="Vertikální průřez: MotionClip + AvatarIntent -> RT tělo + mimika")
    p_rt.add_argument("--clip", type=str, default="", help="Volitelná cesta k .arrays.npz")
    p_rt.add_argument("--intent", type=str, default="", help="Volitelná cesta k AvatarIntent JSON")
    p_rt.add_argument("--frames", type=int, default=45)
    p_rt.add_argument("--fps", type=float, default=30.0)

    p_iv = sub.add_parser("import-video", help="Importuje a volitelně samostatně extrahuje nové zdrojové video (.mp4/.mov)")
    p_iv.add_argument("--video", type=str, required=True, help="Cesta k video souboru")
    p_iv.add_argument("--extract", action="store_true", help="Spustí samostatnou extrakci 2D bodů a kamery do .arrays.npz")
    p_iv.add_argument("--start-frame", type=int, default=0)
    p_iv.add_argument("--max-frames", type=int, default=90)
    p_iv.add_argument("--stride", type=int, default=1)
    p_iv.add_argument("--fov", type=float, default=0.0, help="Volitelné FOV kamery ve stupních (0 = automaticky)")
    p_iv.add_argument("--out", type=str, default="", help="Volitelná cesta k výstupnímu clips_index.json")

    p_glb = sub.add_parser("export-glb", help="Exportuje 3D avatara (tělo + volitelně přišitá detailní hlava + UV) do glTF 2.0 .glb")
    p_glb.add_argument("--avatar", type=str, default="", help="Název (avatar_100/101/102) nebo cesta k UV textuře těla")
    p_glb.add_argument("--shape", type=str, default="", help="Volitelná cesta k body_shape.json")
    p_glb.add_argument("--head-npz", type=str, default="", help="Volitelná cesta k head_deformed.npz pro přišití hlavy")
    p_glb.add_argument("--head-texture", type=str, default="", help="Volitelná cesta k UV textuře hlavy")
    p_glb.add_argument("--graft-head", action="store_true", help="Automaticky přišije detailní 3D hlavu z editoru na krk těla")
    p_glb.add_argument("--no-graft", action="store_true", help="Vloží hlavu bez řezu/přišití krku")
    p_glb.add_argument("--avatar-id", type=str, default="", help="Volitelné ID subjektu (izolovaný projekt v data/avatars/<id>)")
    p_glb.add_argument("--out", type=str, default="", help="Výstupní .glb soubor")

    p_bb = sub.add_parser("bake-body", help="Zapeče 360° 1K/2K UV texturu a bump mapu 3D těla (default_body_rig.npz / base_rig.npz)")
    p_bb.add_argument("--arrays", type=str, default="", help="Cesta k turnaround .arrays.npz")
    p_bb.add_argument("--video", type=str, default="", help="Volitelná cesta ke zdrojovému videu")
    p_bb.add_argument("--resolution", type=int, default=1024)
    p_bb.add_argument("--views", type=int, default=14)
    p_bb.add_argument("--avatar-id", type=str, default="", help="Volitelné ID subjektu (izolovaný projekt v data/avatars/<id>)")
    p_bb.add_argument("--out", type=str, default="")

    p_ev = sub.add_parser("export-video", help="Vyrenderuje a uloží MP4 video 3D UV avatara (studio nebo 1:1 split s předlohou)")
    p_ev.add_argument("--arrays", type=str, default="", help="Cesta k .arrays.npz")
    p_ev.add_argument("--avatar", type=str, default="", help="Název (avatar_100/101/102) nebo cesta k UV textuře")
    p_ev.add_argument("--mode", type=str, default="studio", choices=["studio", "split"], help="studio | split (vlevo video, vpravo 3D UV avatar)")
    p_ev.add_argument("--yaw", type=float, default=0.0, help="Rotace kamery kolem avatara ve stupních")
    p_ev.add_argument("--out", type=str, default="", help="Výstupní .mp4 soubor")

    p_gm = sub.add_parser("gen-motion", help="Neurální generátor bezkolizního 3D pohybu z controls (MotionControlNet)")
    p_gm.add_argument("--ckpt", type=str, default="", help="Volitelná cesta k motion_gen.pt")
    p_gm.add_argument("--train-arrays", nargs="*", default=[], help="Volitelné .arrays.npz klipy pro kumulativní doučení")
    p_gm.add_argument("--train-all", action="store_true", help="Kumulativně douč MotionControlNet na všech dostupných klipech")
    p_gm.add_argument("--scratch", action="store_true", help="Začít MotionControlNet od nuly místo navázání na checkpoint")
    p_gm.add_argument("--train-steps", type=int, default=120)
    p_gm.add_argument("--walk-speed", type=float, default=0.9, help="Rychlost chůze (m/s)")
    p_gm.add_argument("--turn-rate", type=float, default=0.0, help="Rychlost otáčení (rad/s)")
    p_gm.add_argument("--arm-l", type=float, default=0.0, help="Zvednutí levé paže (-1..1)")
    p_gm.add_argument("--arm-r", type=float, default=0.0, help="Zvednutí pravé paže (-1..1)")
    p_gm.add_argument("--frames", type=int, default=60)
    p_gm.add_argument("--fps", type=float, default=30.0)
    p_gm.add_argument("--polish", type=int, default=15, help="Kroky fyzikálního polish (Self-Collision + Footprint)")
    p_gm.add_argument("--avatar", type=str, default="", help="Volitelný 3D UV avatar (avatar_100/101/102)")
    p_gm.add_argument("--out", type=str, default="")

    p_dt = sub.add_parser("demo-tour", help="Živá automatická demonstrace běžícího avatar-one-gui přes Control API")
    p_dt.add_argument("--pause", type=float, default=1.8, help="Pauza mezi kroky demonstrace (s)")

    p_mr = sub.add_parser("train-muscle-rl", help="Fyzikální simulace chůze s pseudo-svalstvem + Reinforcement Learning")
    p_mr.add_argument("--arrays", type=str, required=True, help="Referenční .arrays.npz klip chůze")
    p_mr.add_argument("--episodes", type=int, default=80, help="Počet RL trénovacích epizod")
    p_mr.add_argument("--steps", type=int, default=120, help="Počet simulačních kroků (např. 120 = 4 s chůze)")
    p_mr.add_argument("--lr", type=float, default=8e-3)
    p_mr.add_argument("--out", type=str, default="", help="Výstupní preview_frames.json")

    p_mm = sub.add_parser("motion-metrics", help="Objektivní metriky kvality pohybu a siluety pro .arrays.npz")
    p_mm.add_argument("--arrays", type=str, default="", help="Cesta k .arrays.npz segmentu")
    p_mm.add_argument("--ckpt", type=str, default="", help="Volitelná cesta k .pt checkpointu FitNet")
    p_mm.add_argument("--refine-steps", "--refine", dest="refine_steps", type=int, default=35,
                      help="Kroky refine_segment při FitNet inferenci (výchozí 35)")
    p_mm.add_argument("--silhouette-steps", type=int, default=0,
                      help="Kroky siluetového dotažení tvaru/pózy (výchozí 0)")
    p_mm.add_argument("--existing", action="store_true",
                      help="Vyhodnotit uložený pohyb z .arrays.npz místo spuštění infer_on_arrays")
    p_mm.add_argument("--mode", type=str, default="infer", choices=["infer", "existing"],
                      help="Režim zdroje pohybu: infer (FitNet) nebo existing (uložený klip)")
    p_mm.add_argument("--video", type=str, default="", help="Volitelná cesta ke zdrojovému videu")
    p_mm.add_argument("--no-masks", action="store_true", help="Přeskočit siluetové metriky proti keši masek")
    p_mm.add_argument("--out", type=str, default="", help="Volitelná cesta k výstupnímu JSON souboru")

    args = ap.parse_args()
    if args.version:
        print(f"avatar-one sdk {VERSION}")
        return
    dispatch = {
        "list-actions": _cmd_list_actions,
        "list-avatars": _cmd_list_avatars,
        "scan-clips": _cmd_scan_clips,
        "export-preview": _cmd_export_preview,
        "fit-motion": _cmd_fit_motion,
        "fit-body": _cmd_fit_body,
        "train-nn": _cmd_train_nn,
        "infer-nn": _cmd_infer_nn,
        "fit-head": _cmd_fit_head,
        "render-head": _cmd_render_head,
        "fit-head-stitch": _cmd_fit_head_stitch,
        "run-behavior": _cmd_run_behavior,
        "runtime-demo": _cmd_runtime_demo,
        "import-video": _cmd_import_video,
        "export-glb": _cmd_export_glb,
        "bake-body": _cmd_bake_body,
        "export-video": _cmd_export_video,
        "gen-motion": _cmd_gen_motion,
        "train-muscle-rl": _cmd_train_muscle_rl,
        "motion-metrics": _cmd_motion_metrics,
        "demo-tour": _cmd_demo_tour,
    }
    if args.cmd in dispatch:
        raise SystemExit(dispatch[args.cmd](args))
    ap.print_help()


if __name__ == "__main__":
    main()
