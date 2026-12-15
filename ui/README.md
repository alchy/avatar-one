# `ui/` – Nativní C++ GUI nad `ithaca-lib` (vlastník `avatar-head`)

Tenká nativní prezentační vrstva (žádné přímé ImGui, SDL ani OpenGL — jen veřejná rozhraní `ithaca::gui`, `ithaca::view`, `ithaca::process`), která provolává jednotné Python SDK (`python -m avatar_one.sdk.workflow`) a čte NDJSON události **`ithaca-job-events/1`** i **`ithaca-avatar-intent/1`** (od `avatar-brain`).

## Struktura
- `ui/include/avatar_one/job_event.h`, `ui/src/job_event.cpp`: parser NDJSON `ithaca-job-events/1` a `ithaca-avatar-intent/1` + `WorkflowState`.
- `ui/include/avatar_one/workflow_runner.h`, `ui/src/workflow_runner.cpp`: neblokující spouštěč `python -m avatar_one.sdk.workflow` nad `ithaca::process::Process` (s automatickým `PYTHONPATH=<repo>/python/src` a auto-detekcí `.venv/bin/python`).
- `ui/include/avatar_one/editor_controls.h`, `ui/src/editor_controls.cpp`: živý stav ovladače mimiky (`jaw_open`, `smile`, `brow_raise`, `blink`, `gaze_yaw`, `gaze_pitch`), tělesných gest (`nod`, `shake`, `shrug`, `tilt`, `open_hands`) a export do `ithaca-behavior/1` JSON.
- `ui/include/avatar_one/preview_3d.h`, `ui/src/preview_3d.cpp`: živý 3D drátový náhled postavy + detail obličeje (oči, duhovky, obočí, čelist/ústa) nad `ithaca::view::Canvas`.
- `ui/include/avatar_one/avatar_one_app.h`, `ui/src/avatar_one_app.cpp`, `ui/src/main.cpp`: jednotný editor `avatar-one-gui` nad `ithaca::view::IApp` (5 záložek: `Workflow`, `Motion & Body`, `Train NN`, `Head & 4K Tex`, `Behavior & Gestures`, tlačítka pro `fit-motion`, `fit-body`, `train-nn`, `fit-head`, `run-behavior`, `list-actions`, `runtime-demo`).
- `ui/tests/test_avatar_one_ui.cpp`: headless doctest/CTest testy parseru, živého volání `avatar_one.sdk.workflow` (`--version`, `runtime-demo`) a `FaceGestureState`.

## Sestavení a testy
```bash
cmake -S ui -B ui/build -G Ninja
cmake --build ui/build
ctest --test-dir ui/build --output-on-failure
```
