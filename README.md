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

Editor má **5krokové studio workflow** a **živý 3D viewport** (`ithaca::view::Canvas`) s auto-reloadem a Control API (`ctl.ndjson` -> `ctl_state.json`):
1. **1. Import & Analyze** — import videí (nativní výběr souboru / `import-video`), automatická klasifikace použitelných segmentů (`body_motion`, `face_head`, `gesture`) a multi-select klipů pro trénování.
2. **2. Body & Motion** — časoprostorový fit pohybu (`fit-motion` s `spacetime/1` + `a4_refined` warm-startem + DIS flow), 3D fit tvaru těla proti čisté kontuře (`fit-body` / `fit_dqs_body_shape`), zapečení 360° 2K UV textury celého těla (`bake-body`, 91.7 % pokrytí) a **1:1 Video Compare** (`Yaw=0, Pitch=0, Treadmill=OFF`, přesná shoda pozice, měřítka a směru chůze s videem).
3. **3. Head & Mimic** — multi-view C2 fit 3D tvaru hlavy nad sdíleným `HeadPoseTrack` + direct UV bake (`fit-head`) s 3cestným náhledem (`3D Render Front+3/4 | 4K UV | 3D Points`).
4. **4. Train NN** — destilace neuronové sítě `FitNet` ze zaškrtnutých klipů (`train-nn` -> `train_on_clips`), 0-jump inference (`infer-nn` s auto-loadem `m2s.pt`) a 1klikové porovnání `Compare: spacetime/1`.
5. **5. 3D Studio** — nekonečný běžecký pás (`Treadmill: ON`) s mřížkou podlahy a zelenými indikátory ukotvení nohou (`contact_feet`), přehledná 2sloupcová matice posuvníků (chůze, ruce, mimika), plynulý 0.45 s přechod mezi klipy, spouštěče gest (`nod`, `shake`, `shrug`, `tilt`, `open_hands`) a multi-cue programátor chování (`run-behavior`, formát `ithaca-behavior/1`, ukázka `examples/behaviors/studio_welcome.json`).

## CLI rozhraní SDK

```bash
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow list-actions
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow scan-clips
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow import-video --video /cesta/k/videu.mp4
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow fit-motion --arrays <segment.arrays.npz> --in-place
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow fit-body --arrays <segment.arrays.npz>
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow bake-body --arrays <turnaround.arrays.npz> --views 24 --resolution 2048
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow export-preview --arrays <segment.arrays.npz>
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow train-nn --steps 20
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow infer-nn --arrays <segment.arrays.npz>
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow fit-head
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow run-behavior --program examples/behaviors/studio_welcome.json
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow runtime-demo --frames 60
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow demo-tour
```

## Ověření (testy)

```bash
# Python SDK (44 testů)
ITHACA_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=python/src .venv/bin/pytest python/tests -v

# C++ editor + živé integrační testy (CTest, 12/12 doctest)
ctest --test-dir build/ui --output-on-failure
```

## Dokumentace a výsledky

- Architektura: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Přehled výsledků (před -> po, metriky, 360° UV avatar): [docs/MORNING_REPORT.md](docs/MORNING_REPORT.md)
