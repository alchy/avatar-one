# `ui/` — Nativní 60fps C++17 GUI nad `ithaca-lib`

Tenká nativní prezentační vrstva v C++17 postavená výhradně nad veřejnými rozhraními sdílené knihovny **`ithaca-lib`** (žádné přímé volání ImGui, SDL ani nízkoúrovňového OpenGL mimo kontrakty `ithaca::gui`, `ithaca::view` a `ithaca::view3d`). Spouští jednotné Python SDK (`python -m avatar_one.sdk.workflow`), parsuje proudové NDJSON události **`ithaca-job-events/1`** i **`ithaca-avatar-intent/1`** a vykresluje animované 3D UV avatary v reálném čase.

---

## Sestavení a testy (`build/ui`)

Kořenovým adresářem sestavení je vždy **`build/ui`** v kořeni repozitáře (používají jej i spouštěče `./run-gui.sh` a `./run-gui-head.sh`):

```bash
cmake -S ui -B build/ui -G Ninja && cmake --build build/ui && ctest --test-dir build/ui --output-on-failure
```

Křížový překlad všech C++ cílů (`avatar-one-gui.exe`, `avatar-fit-head-editor.exe`, `test_avatar_one_ui.exe`, `test_avatar_one_embedded.exe`) pro **Windows x86_64** přes `MinGW-w64` a hostitelský `ithaca_font_embed_host`:

```bash
./run-gui.sh --cross-windows
```

### Dohledání `ithaca-lib` (`ui/cmake/FindIthacaLibDir.cmake`)
CMake modul automaticky vyhledá platný zdrojový strom `ithaca-lib` (`CMakeLists.txt` + `include/ithaca/core/version.h`) v tomto pořadí:
1. `-DITHACA_LIB_DIR=<cesta>` předaná do `cmake`,
2. proměnná prostředí `$ITHACA_LIB_DIR`,
3. sesterská složka `../ithaca-lib` vedle repozitáře `avatar-one` (vůči `ui/cmake/` cesta `../../../ithaca-lib`),
4. `~/Projects/ithaca-lib` (`%USERPROFILE%/Projects/ithaca-lib` na Windows).

### Linkované cíle `ithaca-lib`
- Headless jádro `avatar_one_ui_core`: `ithaca::core`, `ithaca::io`, `ithaca::process`.
- Sdílená vrstva pohledů `avatar_one_ui_views` (`AvatarOneApp`, `HeadFitEditorApp`): `ithaca::gui_core`, `ithaca::view`, `ithaca::view3d_core`, `ithaca::render_api` (**0 symbolů SDL3 / OpenGL** — připraveno pro hostování jak v okně, tak přes `ithaca::gui::EmbeddedView` nad Metal / Direct3D 11).
- Samostatné okenní spouštěče (`avatar-one-gui`, `avatar-fit-head-editor`): `avatar_one_ui_views`, `ithaca::gui`, `ithaca::view3d`.
- Testy (`test_avatar_one_ui`, `test_avatar_one_embedded`): `ithaca::3p_doctest`, `ithaca::gui_embedded`.

---

## Spustitelné aplikace

1. **`./build/ui/avatar-one-gui`** (spouštěč `./run-gui.sh [--rebuild]`, volitelně `--no-head` nebo `AVATAR_ONE_HEAD=0`):
   - Hlavní 6záložkové studio: **`1. Video`**, **`2. Contours`**, **`3. Motion Fit`**, **`4. Head & UV`**, **`5. Train & RL`**, **`6. 3D Studio`**.
   - 4 režimy 3D zobrazení (`ViewMode`): **`Wireframe`**, **`Textured Avatar`**, **`Contour`** (synchronizované 1:1 srovnání a 32-řezový obrys se zdrojovým videem) a **`Just Meshes`**.
   - Automatická detekce neaktuální diskové cache klipů pomocí 64bit otisku `pipeline_hash` a živé sledování iterací `infer-nn`.
2. **`./build/ui/avatar-fit-head-editor`** (spouštěč `./run-gui-head.sh [--rebuild]`):
   - Samostatné 60fps OpenGL 3D studio pro interaktivní tvarování vnitřního opěrného válce krku (*mandrel*) a topologické C1/C2 B-spline a meridiánové přišití banky 3D hlavy (`HeadBank/1`) na krk anatomického těla (`default_body_rig.npz`).

---

## Přehled komponent (`ui/include/avatar_one/` a `ui/src/`)

### 1. Headless knihovna `avatar_one_ui_core`
- **`job_event.{h,cpp}` & `contracts.h`:** parser NDJSON proudu `ithaca-job-events/1` a `ithaca-avatar-intent/1`, stavový automat `WorkflowState` a konstanty všech datových schémat `ithaca-*/1`.
- **`workflow_runner.{h,cpp}`:** neblokující i synchronní spouštěč podprocesů `python -m avatar_one.sdk.workflow` nad `ithaca::process::Process` (automatická detekce `AVATAR_ONE_PYTHON` -> `<repo>/.venv/bin/python` -> `python3` a nastavení `PYTHONPATH=<repo>/python/src`).
- **`mesh_clip.{h,cpp}`:** binární čtečka animovaných 3D UV sítí formátu **`ITHM` v1** (`MeshClip`: `preview_mesh.bin` + `preview_mesh.json`, treadmill centrování v rovině XZ) a mimických blendshapů **`ITHB` v1** (`HeadExprBlendshapes`: 60fps aplikace `jaw`, `smile`, `brow`, `blink` s per-frame rotací hlavy), plus vícevrstvý worker loader `loadSceneMeshBundle` (tělo + 4 pomocné vrstvy: hlava, oči, rohovka, vlasy + 4K color/bump textury).
- **`editor_ctl.{h,cpp}`:** bez-závislostní NDJSON Control API (`data/derived/editor/ctl.ndjson` -> `ctl_state.json`) s file-tail čtením, bezpečným bufferováním neukončených řádků (partial-line buffering do příchodu `\n`) a detekcí zkrácení souboru.
- **`editor_controls.{h,cpp}`:** živý stav mimiky, kamery, běžeckého pásu, tělesných gest (`nod`, `shake`, `shrug`, `tilt`, `open_hands`) a export multi-cue scénářů `ithaca-behavior/1`.
- **`head_bank_registry.{h,cpp}`:** automatické dohledávání a validace lokální `assets/default_head` i externích bank hlav (`AVATAR_ONE_HEAD_BANKS_DIR` -> `AVATAR_BANKS_DIR` -> `~/AvatarBanks`, filtr `status == "final"` a `fitted_heads/<id>/fitted_head.json`).
- **`pipeline_hash.{h,cpp}`:** `computePipelineFingerprint()` — deterministický 64bit FNV-1a otisk 10 klíčových Python modulů pipeline, aktivní kostry (`AVATAR_ONE_SKELETON`), tělového rigu (`AVATAR_ONE_BODY`), 64KB head+tail bloků `fitnet_teacher.pt` (`AVATAR_ONE_FITNET_CKPT`) a příznaku `AVATAR_ONE_NONUNIFORM_SHAPE`, 1:1 bitově shodný s Pythonem.
- **`preview_data.{h,cpp}` & `preview_data_loader.cpp`:** načítání `ithaca-clips/1`, `ithaca-preview/1`, `ithaca-gesture-lib/1`, `ithaca-head-summary/1`, 3D diagnostiky postoje, stop chodidel a plynulého 0.45s smoothstep prolínání klipů (`PlaybackState`).

### 2. GUI vrstvy `avatar-one-gui` a `avatar-fit-head-editor`
- **`scene_viewport_3d.{h,cpp}` & `scene_viewport_3d_overlays.cpp`:** hardwarově akcelerovaný 3D viewport nad `ithaca::view3d::Viewport` s asynchronním načítáním `SceneMeshBundle` přes `std::future` mimo hlavní GUI vlákno, přepínáním stylů 4 `ViewMode`, presety kamery (`Full`, `Upper`, `Face`) a 3D analytickými překryvy (trajektorie, stopy chodidel, skluz).
- **`live_preview_watcher.{h,cpp}`:** sledování `live_iter.json` / `live_iter.png` během běhu `infer-nn` a vykreslování živého panelu konvergence.
- **`avatar_one_app.{h,cpp}`, `avatar_one_app_ui.cpp`, `avatar_one_app_jobs.cpp`, `avatar_one_app_monitor.cpp`, `editor_panels.{h,cpp}`, `editor_panels_studio.cpp`, `head_module.cpp`, `preview_3d.{h,cpp}`, `main.cpp`:** životní cyklus okna, 6krokový stepper, fronta přepočtu cache, panely jednotlivých kroků, monitor úloh a 2D/3D fallback kanvas.
- **`head_fit_app.{h,cpp}`, `head_fit_deform.cpp`, `head_fit_panels.cpp`:** 60fps real-time deformace krku přes vnitřní mandrel válec, Laplacian/meridiánové vyhlazení, presety detailní kamery krku (`Front`, `Side`, `Back`, `Full Body`) a spouštění `fit-head-stitch`.

---

## Technická pravidla a invarianty C++ UI

- **Neblokující `FramePacing` na macOS (`swap_interval = 0`):** obě aplikace nastavují `spec.swap_interval = 0` a řídí snímkovou frekvenci přes `services_.setFramePacing({0, max_fps})` (`60 fps` při aktivní interakci/přehrávání/výpočtu, `20 fps` v klidu na pozadí). Nikdy se nepoužívá `swap_interval = 1`, protože zakryté OpenGL okno na macOS jinak uvízne v `CGLFlushDrawable`.
- **Striktní anti-monolit limit `<= 650` řádků:** každý `.cpp` a `.h` soubor v `ui/src/`, `ui/include/` i `ui/tests/` musí mít nejvýše **650 řádků** (0 výjimek, automaticky hlídáno testem `test_cpp_ui_anti_monolith_line_limits` v `python/tests/test_architecture.py`).

---

## Testovací sada CTest / doctest (20 `TEST_CASE` ve 2 binárkách)

1. **`build/ui/test_avatar_one_ui` (18 `TEST_CASE`, headless jádro):**
   - **`ui/tests/test_avatar_one_ui.cpp` (14 `TEST_CASE`):** parsování `ithaca-job-events/1` a `ithaca-avatar-intent/1`, živé volání `WorkflowRunner` (`--version`, `runtime-demo`, `list-actions`, `run-behavior`, `scan-clips` + `export-preview`), animace `FaceGestureState` a export `ithaca-behavior/1`, filtry katalogu klipů a 0.45s motion blending, `EditorCtl` tailing, čtení `ITHM` v1 v `MeshClip`, validace schémat a křížová shoda C++ vs. Python `pipeline_hash` vč. >128KB chunkingu checkpointu.
   - **`ui/tests/test_avatar_one_ui_extra.cpp` (4 `TEST_CASE`):** bufferování neúplných NDJSON řádků v `EditorCtl`, discovery a priorita bank v `HeadBankRegistry` (`AVATAR_ONE_HEAD_BANKS_DIR` -> `AVATAR_BANKS_DIR`, `status="final"`, `fitted_heads`), citlivost a C++/Python parita `pipeline_hash` na `AVATAR_ONE_NONUNIFORM_SHAPE` a `AVATAR_ONE_FITNET_CKPT`, a kontrola konstant kontraktů v `contracts.h`.
2. **`build/ui/test_avatar_one_embedded` (2 `TEST_CASE`, offscreen `EmbeddedView` Metal / D3D11 bez SDL3 a OpenGL):**
   - **`ui/tests/test_avatar_one_embedded.cpp`:** hostování reálného `AvatarOneApp` v `ithaca::gui::EmbeddedView` (offscreen `NSView*` + Metal na macOS, `HWND` + Direct3D 11 na Windows), vstřikování kliknutí myší, `captureFrame()` RGBA8 snímek, dynamická změna rozměru a Retina `2.0x` DPI, paralelní izolace 2 souběžných instancí v jednom procesu (`ScopedGuiContext`) a verifikace nulových GPU leaků (`textures == 0 && targets == 0`) po `detach()`.
