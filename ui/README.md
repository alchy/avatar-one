# `ui/` – Nativní C++ GUI nad `ithaca-lib` (vlastník `avatar-head`)

Tenká nativní prezentační vrstva (žádné přímé ImGui, SDL ani OpenGL — jen veřejná rozhraní `ithaca::gui`, `ithaca::view`, `ithaca::process`), která provolává jednotné Python SDK (`python -m avatar_one.sdk.workflow`) a čte NDJSON události **`ithaca-job-events/1`** i **`ithaca-avatar-intent/1`** (od `avatar-brain`).

## Struktura
- `ui/include/avatar_one/job_event.h`, `ui/src/job_event.cpp`: parser NDJSON `ithaca-job-events/1` a `ithaca-avatar-intent/1` + `WorkflowState`.
- `ui/include/avatar_one/workflow_runner.h`, `ui/src/workflow_runner.cpp`: neblokující spouštěč `python -m avatar_one.sdk.workflow` nad `ithaca::process::Process` (s automatickým `PYTHONPATH=<repo>/python/src`).
- `ui/include/avatar_one/avatar_one_app.h`, `ui/src/avatar_one_app.cpp`, `ui/src/main.cpp`: tenké okno `avatar-one-gui` nad `ithaca::view::IApp`.
- `ui/tests/test_avatar_one_ui.cpp`: headless doctest/CTest testy parseru i živého volání `avatar_one.sdk.workflow --version`.

## Sestavení a testy
```bash
cmake -S ui -B ui/build -G Ninja
cmake --build ui/build
ctest --test-dir ui/build --output-on-failure
```
