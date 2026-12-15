# avatar-one

Sjednocené SDK, fitovací workflow a nativní C++ editor (**`avatar-one-gui`**) pro tvorbu a věrnou animaci 3D avatara z běžných videí.

Spojuje čistá, ověřená jádra ze 4 projektů bez vazby na staré repozitáře:
- **Tělo, pohyb, proporce, gesta a orchestrace (`avatar3`)**: `sdk/core`, `sdk/fit/spacetime.py` (`spacetime/1` + sdílené proporce), `sdk/runtime` (`AvatarRuntime`, `BehaviorProgram`, extrakce gest), `sdk/workflow`.
- **Neurální FitNet a učení (`avatar4`)**: `sdk/nn` (`FitNet`, `Kin`, `Mesh` DQS, `refine.py`, `train_on_clips` destilace z `spacetime/1`, `HeadHelperNet`).
- **3D hlava, 4K UV textura a C++ editor (`avatar-head`)**: `sdk/core/head_bank.py`, `sdk/fit/head` (multi-view C2 Wendland LM+SDF), `sdk/fit/texture` (4K direct UV bake), `ui/` (`avatar-one-gui` nad `ithaca-lib`).
- **Konverzační mozek a záměry (`avatar-brain`)**: `sdk/events` (`AvatarIntent/1` + `AvatarPerception/1` NDJSON bridge).

## Spuštění editoru `avatar-one-gui`

```bash
# 1. Build C++ editoru (vyžaduje ithaca-lib vedle repa)
cmake -S ui -B build/ui -G Ninja
cmake --build build/ui -j 4

# 2. Spuštění editoru
./build/ui/avatar-one-gui
```

Editor má **5 záložek** a **živý 3D náhled kostry + obličeje** (`ithaca::view::Canvas`):
1. **Workflow** — přehled SDK akcí (`list-actions`, `--version`), živý stav kroků a NDJSON log.
2. **Motion & Body** — časoprostorový fit pohybu (`fit-motion`) + optimalizace proporcí postavy a extrakce knihovny gest (`fit-body`).
3. **Train NN** — destilace neuronové sítě `FitNet` z napasovaných klipů (`train-nn` -> `train_on_clips`) se živým průběhem loss.
4. **Head & 4K Tex** — multi-view C2 fit 3D tvaru hlavy nad sdíleným `HeadPoseTrack` + volitelný 4K direct UV bake (`fit-head`).
5. **Behavior & Gestures** — programovatelné scénáře chování a výrazů (`run-behavior`, formát `ithaca-behavior/1`, ukázka `examples/behaviors/studio_welcome.json`), interaktivní spouštěče gest (`nod`, `shake`, `shrug`, `tilt`, `open_hands`), posuvníky mimiky (`jaw_open`, `smile`, `brow_raise`, `blink`, `gaze_yaw`, `gaze_pitch`) a živý `runtime-demo` nad `AvatarIntent/1`.

## CLI rozhraní SDK

```bash
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow list-actions
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow fit-motion --max-iters 15
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow fit-body
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow train-nn --steps 20
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow fit-head
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow run-behavior --program examples/behaviors/studio_welcome.json
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow runtime-demo --frames 60
```

## Ověření (testy)

```bash
# Python SDK (25 testů)
ITHACA_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=python/src .venv/bin/pytest python/tests -v

# C++ editor + živé integrační testy (CTest)
ctest --test-dir build/ui --output-on-failure
```

## Architektura

Viz [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
