# avatar-one (`ithaca-sdk/1.1.0`)

Sjednocená platforma pro rekonstrukci, fitování, texturování a 60fps real-time animaci 3D avatara z běžných monokulárních i multi-view videí.

Spojuje:
- **Striktně acyklické Python SDK (vrstvy L0–L5, `avatar_one.sdk`)** — dopředná kinematika a DQS mesh, percepce a verzované siluetové masky, fyzikální ztráty, analytické i neuronové 3D řešiče, C2 3D hlava s bezešvým přišitím krku, UV pečení textury, real-time `AvatarRuntime` a export do `.glb` / `.mp4`.
- **Nativní 60fps OpenGL C++17 GUI nad `ithaca-lib` (`ui/`)** — hlavní 6záložkové studio **`avatar-one-gui`** a specializovaný editor krku/hlavy **`avatar-fit-head-editor`**.
- **Web Studio (`avatar_one.web`)** — lokální prohlížečové rozhraní a HTTP API pro správu úloh a klipů (`http://127.0.0.1:8766`).

---

## Klíčové doménové invarianty

- **Kanonická kostra (`templates/species/human-rig.json`):** 19 segmentů, 40 DOF, 25 klíčových bodů (`id="human-ragdoll-avatar"`, `sha8=de41f944`), zapečená 1:1 s geometrií a váhami DQS těla s paritou kloubů mezi `Kin` a `Mesh.k` **`< 0.1 mm`**.
- **Kanonické anatomické tělo (`data/derived/avatar/_base/default_body_rig.npz`):** 59 929-vrcholová trojúhelníková DQS síť (`n_body = 45 617` vrcholů těla s odhaleným anatomickým krkem + hlava, doprovázená binárními `ITHM` v1 meshi `default_body.bin` a `default_head.bin`) + verzovaný referenční celotělový mesh `avatar_mesh_full_body/avatar_mesh_full_body_v1.obj`.
- **Striktně uniformní škálování meshe avatara ve výchozím režimu:** `bone = 1.0`, `girth = 1.0` — mesh avatara podléhá napříč celým pipeline pouze celkové uniformní škále a kloubové póze. Neuniformní deformace proporcí/obvodů je striktně opt-in přes `AVATAR_ONE_NONUNIFORM_SHAPE=1`.
- **Neuronové a analytické řešiče:**
  - **`FitNet` Gen 1–2 a Gen 3 `STJointFitNet`** (`fitnet_teacher.pt`, `m9_gen3_m2_core_anat.pt`) + vícefázové IK a siluetové doladění (`refine_stages/`: usazení hlavy a 3D očí, ochrana čistého krku proti vlasům, průzkum yaw větví `yaw_explore.py`, kotvy otoček chodidel H1–H7 / C10 `foot_turn_anchors.py`, objemový `balloon_fit.py`).
  - **Analytický časoprostorový řešič `spacetime/1`** (Levenberg-Marquardt s analytickým `SO(3)` Jacobiánem, SDF siluetou, DIS optickým tokem, kontakty chodidel a fyzikálním dohlazením bez samo-kolizí).
  - **3D hlava, šev krku, UV bake a export:** multi-view C2 Wendland 3D fit hlavy a mimických bází (`ITHB` v1), bezešvý Hermite / C2 B-spline šev krku, multi-view UV pečení textury těla i hlavy a export do standardního **glTF 2.0 (`.glb`)** a **`.mp4`**.

---

## Rychlý start a spouštěče

### 1. Hlavní nativní 60fps 3D editor (`avatar-one-gui`)

```bash
./run-gui.sh            # automaticky nakonfiguruje/sestaví build/ui při změně C++ zdrojáků a spustí GUI
./run-gui.sh --rebuild  # vynutí čistý přebuild cíle avatar-one-gui
```

- **6 záložek pipeline:** `1. Video`, `2. Contours`, `3. Motion Fit`, `4. Head & UV`, `5. Train & RL`, `6. 3D Studio`.
- **4 režimy 3D pohledu (`ViewMode`):** `Wireframe`, `Textured Avatar`, `Contour` (1:1 srovnání a 32-řezový obrysový panel se zdrojovým videem), `Just Meshes`.
- **Živé NDJSON Control API:** příkazy zapisované do `data/derived/editor/ctl.ndjson` (`tab`, `select_clip`, `view_mode`, `set`, `gesture`, `action`, `screenshot`, `quit`) a stavový snímek v `data/derived/editor/ctl_state.json`.

### 2. Nativní 60fps editor krku a přišití 3D hlavy (`avatar-fit-head-editor`)

```bash
./run-gui-head.sh            # spustí real-time studio vnitřního válce (mandrel) a C2 B-spline švu krku
./run-gui-head.sh --rebuild  # vynutí přebuild cíle avatar-fit-head-editor
```

### 3. Web Studio (`http://127.0.0.1:8766`)

```bash
./avatar-one-web.sh start --open   # spustí Web Studio na pozadí a otevře prohlížeč
./avatar-one-web.sh status         # ověří stav serveru (/ a /api/status)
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
| `bake-body` | Multi-view 360° 1K/2K UV pečení textury a bump mapy 3D těla nad `default_body_rig.npz` / `base_rig.npz` (`--arrays`, `--video`, `--views`, `--resolution`, `--avatar-id`). |
| `infer-nn` | Rychlá predikce `FitNet` / `STJointFitNet` + vícefázové `refine.py` s živým náhledem iterací (`--arrays`, `--video`, `--ckpt`, `--refine`, `--avatar`, `--head-bank`, `--out`). |
| `train-nn` | Kumulativní učení a destilace `FitNet` z klipů s fyzikálním warm-upem a replay bufferem (`--arrays`, `--all`, `--steps`, `--lr`, `--ckpt-in`, `--scratch`, `--out`). |
| `fit-head` | Multi-view C2 Wendland LM+SDF fit 3D tvaru hlavy a přímý UV bake (`--meta-dir`, `--video`, `--max-views`, `--bake-res`, `--avatar-id`, `--out-dir`). |
| `fit-head-stitch` | Topologické C1/C2 B-spline a meridiánové přišití banky hlavy na krk těla do `ITHM` v1 (`--bank-dir`, `--params-json`, `--scale-override`, `--neck-y-offset-mm`, `--save-fitted`, `--body-source`). |
| `render-head` | Aplikuje C2 mimiku a pohled očí na 3D hlavu a vyrenderuje pixel-level náhled (`--mesh`, `--texture`, `--jaw-open`, `--smile`, `--brow-raise`, `--blink`, `--gaze-yaw`, `--gaze-pitch`, `--out`). |
| `run-behavior` | Přehraje skriptovaný scénář chování, gest a mimiky `ithaca-behavior/1` (`--program`, `--clip`, `--fps`, `--out`). |
| `runtime-demo` | Vertikální test 90fps `AvatarRuntime`: `MotionClip/1` + `AvatarIntent/1` -> tělo + mimika (`--clip`, `--intent`, `--frames`, `--fps`). |
| `gen-motion` | Syntéza bezkolizního 3D pohybu z řídicích parametrů přes `MotionControlNet` (`--walk-speed`, `--turn-rate`, `--arm-l`, `--arm-r`, `--frames`, `--polish`, `--train-all`). |
| `train-muscle-rl` | Fyzikální simulace chůze s 20 pseudo-svaly a Reinforcement Learningem (`--arrays`, `--episodes`, `--steps`, `--lr`, `--out`). |
| `motion-metrics` | Objektivní metriky kvality pohybu a siluety `ithaca-motion-metrics/1` vč. provenience kostry (`--arrays`, `--ckpt`, `--refine-steps`, `--mode infer|existing`, `--out`). |
| `export-glb` | Samostatný export otexturovaného 3D avatara (vč. volitelně přišité 3D hlavy) do glTF 2.0 `.glb` bez závislosti na Blenderu (`--avatar`, `--graft-head`, `--avatar-id`, `--out`). |
| `export-video` | Render MP4 videa 3D UV avatara v režimu `studio` nebo 1:1 `split` se zdrojovým videem (`--arrays`, `--avatar`, `--mode`, `--yaw`, `--out`). |
| `demo-tour` | Automatizovaná živá prohlídka běžícího `avatar-one-gui` přes NDJSON Control API (`--pause`). |

Ukázka:

```bash
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow scan-clips
PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow infer-nn --arrays <klip.arrays.npz> --refine 35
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
| `AVATAR_ONE_FITNET_CKPT` | `fitnet_teacher.pt` -> `m9_gen3_m2_core_anat.pt` | Explicitní cesta nebo název `.pt` checkpointu `FitNet` / `STJointFitNet`; zahrnuto v `pipeline_hash`. |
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

# 2. Sestavení C++17 GUI (avatar-one-gui + avatar-fit-head-editor) a CTest / doctest sada
cmake -S ui -B build/ui -G Ninja && cmake --build build/ui && ctest --test-dir build/ui --output-on-failure
```

---

## Dokumentace

- Vrstvová architektura L0–L5 a invarianty: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Nativní C++17 GUI nad `ithaca-lib`: [ui/README.md](ui/README.md)
- Archivní milníkový report z `2026-12-16`: [docs/MORNING_REPORT.md](docs/MORNING_REPORT.md)
