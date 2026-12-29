# avatar-one (`ithaca-sdk/1.1.0`)

Sjednocená platforma pro rekonstrukci, fitování, texturování a 60fps real-time animaci 3D avatara z běžných monokulárních i multi-view videí.

Spojuje:
- **Striktně acyklické Python SDK (vrstvy L0–L5, `avatar_one.sdk`)** — dopředná kinematika a procedurální swing-twist DQS mesh, percepce a verzované siluetové masky (`outline.npz`), fyzikální ztráty s inverzní dynamikou kloubního úsilí, analytické i neuronové Gen 3 3D řešiče s kinematickými omezeními ve stylu Kimodo, 3D hlava (OpenXR 68 / ARKit 52 mimika, 4-zónová kraniální 3D vlasová vrstva s FTL-XPBD fyzikou, C2 šev krku), L1 SH odsvícení UV textur a syntéza detailních bump/normálových map, 60fps real-time `AvatarRuntime` s gesty horní poloviny těla a export do 2-primitivního glTF 2.0 `.glb` / `.mp4`.
- **Nativní 60fps C++17 GUI nad `ithaca-lib` (`ui/`)** — bez-okenní sdílená vrstva pohledů **`avatar_one_ui_views`** nad `ithaca::gui_core` (0 symbolů SDL3/OpenGL) pohánějící samostatná desktopová studia **`avatar-one-gui`** a **`avatar-fit-head-editor`**, nativní pluginové hostování nad **Metal / Direct3D 11** přes **`ithaca::gui::EmbeddedView`** (`test_avatar_one_embedded`) i křížové sestavení **macOS → Windows x86_64** (`./run-gui.sh --cross-windows`).
- **Web Studio (`avatar_one.web`)** — lokální prohlížečový orchestrátor a HTTP API (`http://127.0.0.1:8766`) s interaktivním 3D viewportem kapslí, kostry, úsilí a živého sledování pohledu očí kurzorem myši (`viewer3d.py`).

---

## Klíčové doménové invarianty

- **Kanonická kostra (`templates/species/human-rig.json`):** 19 segmentů, 40 DOF, 25 klíčových bodů (`id="human-ragdoll-avatar"`, `sha8=de41f944`), zapečená 1:1 s geometrií a váhami DQS těla s paritou kloubů mezi `Kin` a `Mesh.k` **`< 0.1 mm`**.
- **Kanonické anatomické tělo (`data/derived/avatar/_base/default_body_rig.npz`):** 59 929-vrcholová trojúhelníková DQS síť (`n_body = 45 617` vrcholů těla s odhaleným anatomickým krkem + hlava, doprovázená binárními `ITHM` v1 meshi `default_body.bin` a `default_head.bin`) + verzovaný referenční celotělový mesh `avatar_mesh_full_body/avatar_mesh_full_body_v1.obj` a procedurální GNM-style swing-twist DQS (`swing_twist.py`) bránící kolapsu objemu kloubů.
- **Striktně uniformní škálování meshe avatara ve výchozím režimu:** `bone = 1.0`, `girth = 1.0` — mesh avatara podléhá napříč celým pipeline pouze celkové uniformní škále a kloubové póze. Neuniformní deformace proporcí/obvodů je striktně opt-in přes `AVATAR_ONE_NONUNIFORM_SHAPE=1`.
- **Neuronové, kinematické a analytické řešiče:**
  - **`FitNet` Gen 1–2 a Gen 3 `STJointFitNet`** (`fitnet_teacher.pt`, aliasy `gen3` / `gen3_m1` / `gen3_m2` v `paths.py`) s živými 2D kanály obrysu a pohybového toku `tok_u/tok_v` (`model_sttr.py`) + celosekvenční `T`-snímkové siluetové a oční usazení (`refine_stages/`: `silhouette.py`, `head_eye_seating.py`, `segment.py`), ochrana čistého krku proti vlasům, `yaw_explore.py`, `foot_turn_anchors.py`, `balloon_fit.py` a kinematická omezení ve stylu Kimodo (`motion_constraints.py`: 2D minimum-jerk waypointy, anti-skate ukotvení stojné nohy a 3D IK koncových efektorů).
  - **Analytický časoprostorový řešič `spacetime/1`** (Levenberg-Marquardt s analytickým `SO(3)` Jacobiánem, SDF siluetou, DIS optickým tokem, kontakty chodidel, kolizními kapslemi včetně rukou `hand_l`/`hand_r` a Newton-Eulerovou inverzní dynamikou kloubního úsilí `joint_effort.py`).
  - **3D hlava, vlasy, UV bake, gesta a export:** OpenXR 68 (`XR_FB_face_tracking2`) & ARKit 52 mapování mimiky (`openxr_expr.py`), 4-zónové kraniální 3D vlasové pásy s FTL-XPBD fyzikou do `ITHM` v1 (`hair_layer.py` -> `hair_mesh_bin`), úsporný binární `ITHM` v1 (`include_normals=False` výchozí úspora ~50 % disku), C2 Wendland 3D hlava a B-spline šev krku, L1 SH odsvícení UV albeda a syntéza víceúrovňových bump/normálových map (`delight.py`), 60fps Handcraft-style gesta horní poloviny těla (`hand_gestures.py`) a 2-primitivní `"Body"` + `"Head"` **glTF 2.0 (`.glb`)** s PBR `normalTexture` a obličejovými morph targety (`glb.py`).

---

## Přehled vrstev (L0–L5 + Web + C++ UI)

Detailní diagram, kontrakty a AST invarianty viz [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Vrstva | Balíčky / adresáře | Klíčové moduly a odpovědnosti |
|---|---|---|
| **L0 Core** | `sdk/core/`, `sdk/contracts.py`, `sdk/events/` | `camera.py` (sladění rozlišení a ohniska z `video.json`), `paths.py` (Gen 3 `STJointFitNet` aliasy a discovery assetů), `body_assets.py`, `dqs_raster.py`, `species.py`, `kinematics.py`, `motion.py` (`MotionClip/1`), `rotation.py`, `bspline.py`. |
| **L1 Body & Head** | `sdk/body/`, `sdk/head/` | Kanonický 59 929-vrcholový `default_body_rig.npz` (`human-rig.json`, uniformní škála), `swing_twist.py` (GNM-style swing-twist DQS), `openxr_expr.py` (OpenXR 68 & ARKit 52), `hair_layer.py` (4-zónové 3D vlasy + FTL-XPBD -> `ITHM` v1 `hair_mesh_bin`), úsporný `ithm.py` (`include_normals=False`), C2 šev krku (`fourier_graft.py`, `neck_stitch.py`, `rig_uv.py`). |
| **L2 Perception & Physics** | `sdk/perception/`, `sdk/physics/` | `masks.py` (řídký/hustý `outline.npz` + sladění škály, `MASK_CACHE_VER=2`), `video.py`; `capsules.py` (tělo + kapsle rukou `hand_l`/`hand_r`), `joint_effort.py` (Newton-Euler kloubní momenty a regionální svalové úsilí), `footprints.py`, `flow.py`, `balance.py`, `contour_slices.py`. |
| **L3 NN, Fit & Head Bridge** | `sdk/nn/`, `sdk/fit/`, `sdk/head_bridge/` | Gen 3 `model_sttr.py` (`tok_u/tok_v`), celosekvenční `T`-snímkové siluetové a oční usazení (`silhouette.py`, `head_eye_seating.py`, `segment.py`), `motion_constraints.py` (Kimodo waypointy, anti-skate pinning, 3D IK), `spacetime_stages/`, `delight.py` (L1 SH odsvícení albeda + bump/normal mapy), `body_bake_stages/`, `metrics/`, `head_bridge/` (bridge + `fit_head_cli.py`). |
| **L4 Runtime & Export** | `sdk/runtime/`, `sdk/export/` | `AvatarRuntime`, `behavior.py`, `hand_gestures.py` (60fps Handcraft-style gesta horní poloviny těla a zápěstí), `preview_stages/` (`ithaca-preview/1`, `pipeline_hash`); `glb.py` (2-primitivní `"Body"` + `"Head"` glTF 2.0 `.glb` s PBR `normalTexture` a obličejovými morph targety). |
| **L5 Workflow, Web & C++ UI** | `sdk/workflow/`, `avatar_one/web/`, `ui/` | 9 typovaných služeb (`sdk/workflow/services/`), 6 tenkých CLI adaptérů (21 příkazů); Web Studio `:8766` s 3D eye-gaze viewportem (`viewer3d.py`); C++ `avatar_one_ui_views` nad `ithaca::gui_core` (0 SDL3/OpenGL symbolů) pro samostatná 60fps okna, Metal/D3D11 `EmbeddedView` i Windows x86_64 cross-build. |

---

## Rychlý start a spouštěče

### 1. Hlavní nativní 60fps 3D editor (`avatar-one-gui`) a Windows cross-build

```bash
./run-gui.sh                  # automaticky nakonfiguruje/sestaví build/ui při změně C++ zdrojáků a spustí GUI
./run-gui.sh --rebuild        # vynutí čistý přebuild cíle avatar-one-gui
./run-gui.sh --cross-windows  # křížově přeloží Windows x86_64 binárky (.exe) v build/ui-win64 přes MinGW-w64
```

- **6 záložek pipeline:** `1. Video`, `2. Contours`, `3. Motion Fit`, `4. Head & UV`, `5. Train & RL`, `6. 3D Studio`.
- **4 režimy 3D pohledu (`ViewMode`):** `Wireframe`, `Textured Avatar`, `Contour` (1:1 srovnání a 32-řezový obrysový panel se zdrojovým videem), `Just Meshes`.
- **Pluginové hostování (`EmbeddedView`):** sdílená knihovna pohledů `avatar_one_ui_views` nad `ithaca::gui_core` (0 symbolů SDL3/OpenGL) umožňuje nativní vložení do cizích aplikací a testů nad Metal (macOS) i Direct3D 11 (Windows) přes `ithaca::gui::EmbeddedView`.
- **Živé NDJSON Control API:** příkazy zapisované do `data/derived/editor/ctl.ndjson` (`tab`, `select_clip`, `view_mode`, `set`, `gesture`, `action`, `screenshot`, `quit`) a stavový snímek v `data/derived/editor/ctl_state.json`.

### 2. Nativní 60fps editor krku a přišití 3D hlavy (`avatar-fit-head-editor`)

```bash
./run-gui-head.sh            # spustí real-time studio vnitřního válce (mandrel) a C2 B-spline švu krku
./run-gui-head.sh --rebuild  # vynutí přebuild cíle avatar-fit-head-editor
```

### 3. Web Studio (`http://127.0.0.1:8766`)

```bash
./avatar-one-web.sh start --open   # spustí Web Studio na pozadí a otevře prohlížeč (vč. 3D eye-gaze viewportu)
./avatar-one-web.sh status         # ověří stav serveru (/, /api/status, /api/preview-3d, /api/avatar.glb)
./avatar-one-web.sh restart        # restartuje server
./avatar-one-web.sh stop           # zastaví server
```

---

## CLI rozhraní SDK (všech 21 příkazů)

Spouštění přes nainstalovaný vstupní bod `avatar-one <příkaz>` nebo přímo z repozitáře přes `.venv/bin/python -m avatar_one.sdk.workflow <příkaz>` (`PYTHONPATH=python/src`):

| Příkaz | Popis a klíčové volby |
|---|---|
| `list-actions` | Vypíše JSON katalog podporovaných akcí editoru (`ithaca-actions/1`). |
| `list-avatars` | Vypíše JSON seznam izolovaných per-subject projektů v `data/avatars/` (`--root`). |
| `scan-clips` | Vyhledá a klasifikuje dostupné `.arrays.npz` klipy a videa do `ithaca-clips/1` (`--root`, `--out`). |
| `import-video` | Importuje video (`.mp4`/`.mov`/`.mkv`) a volitelně extrahuje 2D klouby a kameru (`--video`, `--extract`, `--max-frames`, `--fov`). |
| `export-preview` | Vygeneruje `ithaca-preview/1` JSON, `ITHM` v1 3D mesh, 2D/3D video overlaye a 32-řezové panely (`--arrays`, `--video`, `--avatar`, `--head-bank`, `--with-mirror`, `--out`). |
| `fit-motion` | Časoprostorový analytický fit pohybu `spacetime/1` + fyzikální post-refiner (`--arrays`, `--warm-start`, `--fit-proportions`, `--max-iters`, `--in-place`, `--out`). |
| `fit-body` | Odhad celkové uniformní škály (resp. 3D tvaru při `AVATAR_ONE_NONUNIFORM_SHAPE=1`) a extrakce knihovny gest (`--arrays`, `--avatar-id`, `--out-dir`). |
| `bake-body` | Multi-view 360° 1K/2K UV pečení textury s L1 SH odsvícením albeda a bump/normálovými mapami nad `default_body_rig.npz` / `base_rig.npz` (`--arrays`, `--video`, `--views`, `--resolution`, `--avatar-id`). |
| `infer-nn` | Rychlá predikce `FitNet` / Gen 3 `STJointFitNet` + celosekvenční vícefázové `refine.py` s živým náhledem iterací (`--arrays`, `--video`, `--ckpt`, `--refine`, `--avatar`, `--head-bank`, `--out`). |
| `train-nn` | Kumulativní učení a destilace `FitNet` z klipů s fyzikálním warm-upem a replay bufferem (`--arrays`, `--all`, `--steps`, `--lr`, `--ckpt-in`, `--scratch`, `--out`). |
| `fit-head` | Multi-view C2 Wendland LM+SDF fit 3D tvaru hlavy a přímý UV bake (`--meta-dir`, `--video`, `--max-views`, `--bake-res`, `--avatar-id`, `--out-dir`). |
| `fit-head-stitch` | Topologické C1/C2 B-spline a meridiánové přišití banky hlavy na krk těla do `ITHM` v1 (`--bank-dir`, `--params-json`, `--scale-override`, `--neck-y-offset-mm`, `--save-fitted`, `--body-source`). |
| `render-head` | Aplikuje C2 mimiku a pohled očí na 3D hlavu a vyrenderuje pixel-level náhled (`--mesh`, `--texture`, `--jaw-open`, `--smile`, `--brow-raise`, `--blink`, `--gaze-yaw`, `--gaze-pitch`, `--out`). |
| `run-behavior` | Přehraje skriptovaný scénář chování, gest horní poloviny těla a mimiky `ithaca-behavior/1` (`--program`, `--clip`, `--fps`, `--out`). |
| `runtime-demo` | Vertikální test 90fps `AvatarRuntime`: `MotionClip/1` + `AvatarIntent/1` -> tělo + mimika (`--clip`, `--intent`, `--frames`, `--fps`). |
| `gen-motion` | Syntéza bezkolizního 3D pohybu z řídicích parametrů přes `MotionControlNet` (+ podpora kinematických omezení) (`--walk-speed`, `--turn-rate`, `--arm-l`, `--arm-r`, `--frames`, `--polish`, `--train-all`). |
| `train-muscle-rl` | Fyzikální simulace chůze s 20 pseudo-svaly a Reinforcement Learningem (`--arrays`, `--episodes`, `--steps`, `--lr`, `--out`). |
| `motion-metrics` | Objektivní metriky kvality pohybu a siluety `ithaca-motion-metrics/1` vč. provenience kostry (`--arrays`, `--ckpt`, `--refine-steps`, `--mode infer|existing`, `--out`). |
| `export-glb` | Samostatný export 2-primitivního `"Body"` + `"Head"` 3D avatara do glTF 2.0 `.glb` (PBR `normalTexture`, morph targety, bez Blenderu) (`--avatar`, `--graft-head`, `--avatar-id`, `--out`). |
| `export-video` | Render MP4 videa 3D UV avatara v režimu `studio` nebo 1:1 `split` se zdrojovým videem (`--arrays`, `--avatar`, `--mode`, `--yaw`, `--out`). |
| `demo-tour` | Automatizovaná živá prohlídka běžícího `avatar-one-gui` přes NDJSON Control API (`--pause`). |

Ukázka:

```bash
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow scan-clips
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow infer-nn --arrays <klip.arrays.npz> --ckpt gen3 --refine 35
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow motion-metrics --arrays <klip.arrays.npz> --existing
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow export-glb --avatar avatar_100 --graft-head --out out/avatar.glb
```

---

## Proměnné prostředí (`AVATAR_ONE_*` a `ITHACA_*`)

| Proměnná | Výchozí chování | Význam |
|---|---|---|
| `AVATAR_ONE_SKELETON` | `rig` (`human-rig.json`) | Výběr šablony kostry (`rig` -> `templates/species/human-rig.json`, `ragdoll` -> `human-ragdoll.json`, nebo cesta k `.json`); zahrnuto v `pipeline_hash`. |
| `AVATAR_ONE_BODY` | finální tělo (`default_body_rig.npz`) | Nastavení `base` (nebo `old`/`0`/`off`) přepne pipeline na legacy 20 191-vrcholový quad rig `base_rig.npz`; zahrnuto v `pipeline_hash`. |
| `AVATAR_ONE_BODY_RIG` / `AVATAR_ONE_BASE_RIG` | lokální `data/derived/avatar/_base/` | Volitelné explicitní přepsání cesty k `default_body_rig.npz` resp. `base_rig.npz`. |
| `AVATAR_ONE_NONUNIFORM_SHAPE` | `0` (vypnuto, striktně uniformní škála) | Nastavení `1` (`true`/`yes`/`on`) povolí neuniformní deformaci `bone_vec` a `girth_vec`; mění `pipeline_hash` v Pythonu i C++. |
| `AVATAR_ONE_FITNET_CKPT` | `fitnet_teacher.pt` -> `m9_gen3_m1_sttr-cnn-d0.25-fy0.3.pt` -> `m9_gen3_m2_core_anat.pt` | Explicitní cesta, název nebo Gen 3 alias (`gen3`, `gen3_m1`, `gen3_m2`) `.pt` checkpointu `FitNet` / `STJointFitNet`; zahrnuto v `pipeline_hash`. |
| `AVATAR_ONE_MOTION_GEN_CKPT` | `data/models/motion_gen.pt` | Explicitní cesta k checkpointu `MotionControlNet` pro `gen-motion`. |
| `AVATAR_ONE_U2NET_ONNX` | `data/models/u2net_human_seg.onnx` | Explicitní cesta k ONNX segmentačnímu modelu `u2net_human_seg.onnx`. |
| `AVATAR_ONE_DATA_DIR` | `<repo>/data` | Přesměrování kořenové datové složky (`derived/`, `models/`, `masks/`, `raw/`). |
| `AVATAR_ONE_HEAD_BANKS_DIR` | `AVATAR_BANKS_DIR` -> `~/AvatarBanks` | Kořenová složka externích bank 3D hlav (`status="final"`). |
| `AVATAR_ONE_HEAD_TEMPLATE` | `assets/default_head/head.obj` | Volitelná cesta k šablonovému `.obj` meshi hlavy. |
| `AVATAR_ONE_HEAD` | `1` (povoleno) | Nastavení `0` (nebo CLI přepínač `--no-head`) spustí `avatar-one-gui` v režimu bez modulu 3D hlavy. |
| `AVATAR_ONE_PYTHON` | `<repo>/.venv/bin/python` -> `python3` | Explicitní cesta k Python interpretu spouštěnému z C++ `WorkflowRunner`. |
| `AVATAR_ONE_CACHE_MAX_MB` | `1024` (MB) | Maximální velikost diskové cache náhledů `data/derived/editor/cache/` (`<= 0` limit vypne). |
| `AVATAR_ONE_BG_PREWARM` | `0` (pouze na vyžádání) | Počet klipů na pozadí (`<N>` nebo `all`), které C++ GUI automaticky předpočítá po startu. |
| `AVATAR_ONE_DISABLE_SIBLING_FALLBACK` | `0` (read-only fallback povolen) | Nastavení `1` zakáže read-only dohledávání videí, masek a metadat v sesterských pracovních složkách. |
| `AVATAR_ONE_EXTERNAL_META_DIRS` / `MASK_DIRS` / `VIDEO_DIRS` / `WARM_START_DIRS` | prázdné | Seznamy dodatečných čtecích složek (oddělené `:`) pro `.arrays.npz`, `masks.npz`, zdrojová videa a `.nn.npz`. |
| `AVATAR_ONE_PORT` | `8766` | HTTP port pro `./avatar-one-web.sh`. |
| `ITHACA_THREADS` | `4` ve spouštěčích | Limit pracovních vláken pro numerické řešiče, PyTorch a OpenMP. |
| `ITHACA_LIB_DIR` | `../ithaca-lib` -> `~/Projects/ithaca-lib` | Cesta ke zdrojovému stromu sdílené C++ knihovny `ithaca-lib` při CMake konfiguraci `ui/`. |

---

## Sestavení a testy

```bash
# 1. Python SDK a architektonické testy
pytest -q python/tests

# 2. Sestavení C++17 GUI (avatar_one_ui_views, avatar-one-gui, avatar-fit-head-editor) a CTest sada
#    (test_avatar_one_ui + offscreen Metal/D3D11 test_avatar_one_embedded)
cmake -S ui -B build/ui -G Ninja && cmake --build build/ui && ctest --test-dir build/ui --output-on-failure

# 3. Křížový překlad Windows x86_64 z macOS (MinGW-w64)
./run-gui.sh --cross-windows
```

---

## Dokumentace

- Vrstvová architektura L0–L5 a invarianty: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Nativní C++17 GUI nad `ithaca-lib` (`avatar_one_ui_views` & `EmbeddedView`): [ui/README.md](ui/README.md)
- Archivní milníkový report z `2026-12-16`: [docs/MORNING_REPORT.md](docs/MORNING_REPORT.md)
