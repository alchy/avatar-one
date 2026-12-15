"""Neurální warm-start a modely (`avatar_one.sdk.nn`) – vlastník `avatar4`.

Plánované moduly (viz `docs/ARCHITECTURE.md`):
  - `model.py`: FitNet (`build_model`, `load_checkpoint`, `viterbi`, `fuse_shape`)
  - `kin.py` + `mesh.py`: diferencovatelná torch FK + DQS nad `avatar_one.sdk.core.Template`
  - `refine.py`: čisté funkce (`clean_detections`, `solve_root_ls`, `refine_segment`, `refine_shape_silhouette`)
  - `infer.py`: `predict_clip(...) -> MotionClip` (+ volitelný ONNX runtime)
  - `train.py` + `losses.py`: učení M1/M2 včetně `--teacher` ze `spacetime/1`
"""
