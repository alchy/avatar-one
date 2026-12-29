> [!NOTE]
> **Archivní milníkový záznam (`2026-12-16`):** Tento dokument je historický snímek z prvotního sjednocovacího sprintu a je ponechán beze změny pro kontext vývoje (odráží tehdejší 5záložkové UI, quad `base_rig.npz` a 44 testů). Aktuální dokumentaci verze **`ithaca-sdk/1.1.0`** (kanonické 59 929-vrcholové tělo `default_body_rig.npz`, kostra `human-rig.json`, 6záložkové 60fps C++17 GUI `avatar-one-gui` + `avatar-fit-head-editor`, 21 CLI příkazů a kompletní sada Python/CTest testů) najdete v [../README.md](../README.md), [ARCHITECTURE.md](ARCHITECTURE.md) a [../ui/README.md](../ui/README.md).

# Ranní přehled nočního sprintu `avatar-one` (2026-12-16)

Sjednocený repozitář **`https://github.com/alchy/avatar-one.git`** (`main`) a nativní C++ editor **`./build/ui/avatar-one-gui`** jsou kompletně sestavené, otestované a pushnuté.

## 1. Jak rovnou spustit editor

```bash
cd /Users/j/Projects/avatar-one
./build/ui/avatar-one-gui
```

- **Ovládání přes Control API (automatická demonstrace):**
  ```bash
  PYTHONPATH=python/src .venv/bin/python -m avatar_one.sdk.workflow demo-tour --pause 1.8
  ```

## 2. Co je hotovo v `avatar-one-gui` (5-krokové studio, čistá matice UI, 0 překryvů)

1. **`1. Import & Analyze`**:
   - Nativní dialog **`Import Video`** (`.mp4/.mov/.mkv/.avi`) + automatické skenování a klasifikace 68 reálných klipů podle povahy (`All | Body | Head | Gesture`, `quality_score`, `locomotion_m`, `head_yaw_span_deg`) + multi-select `[x]`/`[ ]`.
2. **`2. Body & Motion`**:
   - **`Fit Motion (spacetime)`**: časoprostorový řešič `spacetime/1` s přesnou extrinzikou kamery (`R_cw, t_cw`), DIS optickým tokem a `a4_refined m2s` warm-startem.
   - **`Fit Body Shape`**: diferencovatelný fit 3D tvaru 5061-vrcholového DQS meshe (`9` obvodů `girth` + `12` délek `bone`) proti 2D SDF Přesného obrysu videa + automatická extrakce knihovny gest.
   - **`Bake Body UV`**: skutečné multi-view zapékání 1K UV textury celého 20 191-vrcholového 3D těla (`base_rig.npz`, `80 512` UV rohů) z turnaround videa.
   - **4 režimy zobrazení** (výchozí 1:1 kamera `Yaw=0, Pitch=0, Treadmill=OFF` pro přímé srovnání pozice i pohybu s videem):
     - **`Ragdoll`** (objemové 3D tělo + 25 kloubů),
     - **`Outline`** (čistá 2D/3D kontura),
     - **`Texture`** (**100 % námi generovaný 3D UV avatar** přehrávající libovolný pohyb na 3D mřížce z naší zapečené `body_texture_uv.png`, 0 pixelů ze zdrojového videa!),
     - **`Video`** (synchronizovaný 1:1 split: horní 3D avatar + spodní reálné video s modrým GT spline obrysem, zeleným DQS 3D meshem a živým `IoU %` + `kp err px`).
3. **`3. Head & Mimic`**:
   - Skutečný multi-view C2 Wendland fit 3D tvaru hlavy + přímé UV pečení textury (`fit-head`), 3-cestný prohlížeč **`3D Render (Front + 3/4 Profile) | 4K UV | 3D Points`**.
4. **`4. Train NN`**:
   - Destilace FitNetu (`train-nn` -> `train_on_clips`) nad zaškrtnutými klipy + **`Infer FitNet -> 3D`** (automaticky načítá natrénovaný `m2s.pt` s `body_shape.json` v 1:1 world kameře) + **`Compare: spacetime/1`**.
5. **`5. 3D Studio`**:
   - **Nekonečný pás (`Treadmill: ON`)** s běžící podlahovou mřížkou podle `root_vel_xz * walk_speed`, **zelené kroužky ukotvení chodidel (`contact_feet`)**, čistá 2-sloupcová matice sliderů (`Walk speed`, `Arm L/R lift`, `Arm spread`, `Jaw`, `Smile`, `Brow`), gesta (`nod/shake/shrug/tilt/open_hands`), multi-cue Behavior editor (`ithaca-behavior/1`) a **0.45 s smoothstep Motion Blending** při přechodu na jakékoli jiné video.

## 3. Číselné výsledky před → po

### Hromadný přepočet 23/23 hlavních segmentů (`spacetime/1` + `a4_refined m2s` + DIS tok)
| Video (segmenty) | Chyba 2D klíčových bodů před → po |
|---|---|
| `001-walk` (6 segmentů) | `1.7–3.8 px` → **`1.2–3.4 px`** (např. `480-540`: `7.3 → 2.5 px`, `225-300`: `1.7 → 1.2 px`) |
| `002-sit-interior` (2 segmenty) | `2.3–2.9 px` → **`2.0–2.8 px`** |
| `006-taichi` (2 segmenty) | `1.9–2.6 px` → **`1.6–2.3 px`** |
| `010-pose` (5 segmentů) | `5.8–7.9 px` → **`4.0–5.8 px`** |
| `011-model-intro` (1 segment) | `5.9 px` → **`4.7 px`** |
| `100-shortclip-pose-model` (2 segmenty) | `13.2–13.3 px` → **`10.9–11.2 px`** |
| `101-shortclip-pose-mode` (2 segmenty) | `12.2–14.6 px` → **`12.4–12.7 px`** |
| `102-shorclip-pose-model` (1 segment) | `21.2 px` → **`17.7 px`** |
| `c34L1` (catwalk) | `25.3 px` → **`9.4 px`** (**2.7× zlepšení**) |
| `c43L11` (catwalk) | `10.2 px` → **`7.8 px`** |

### Fit 3D tvaru DQS těla proti Přesnému obrysu (`sdk/fit/body_shape.py`)
| Video | DQS IoU před → po | Chyba obrysu před → po |
|---|---|---|
| `100-shortclip-pose-model` | `76.4 %` → **`82.2 %`** (+5.8 pp) | `13.3` → **`9.5 px`** |
| `101-shortclip-pose-mode` | `75.0 %` → **`80.4 %`** (+5.4 pp) | `10.1` → **`7.7 px`** |
| `102-shorclip-pose-model` | `71.6 %` → **`79.2 %`** (+7.6 pp) | `9.9` → **`7.2 px`** |
| `011-model-intro` | `76.7 %` → **`76.7 %`** | **`3.8 px`** |
| `010-pose` | `68.6 %` → **`76.0 %`** (+7.4 pp) | `4.0` → **`3.0 px`** |
| `c43L11` (catwalk) | **`83.1 %`** | **`7.9 px`** |
| `001-walk` | `31.0 %` → **`46.1 %`** (+15.1 pp) | `19.7` → **`14.3 px`** |

### 3D UV texturování & 3D hlava
- **Interaktivní 60fps OpenGL 3D UV avatar (`ui/src/mesh_clip.cpp`, `ithaca::view3d`)**: binární exportér `ITHM` v1 (`preview_mesh.bin`, 25 213 vrcholů / 40 256 trojúhelníků) + 100 % neprůhledné OpenGL `Shading::TexturedLit`, plný orbit myší i `Camera Yaw/Pitch`, kamera `3.50 m`, živá **Mapa chůze** (tyrkysová L / oranžová R stopa + červené varování skluzu) a tlačítka **`Gen Neural`**, **`Export MP4`**, **`Save Shot`**, **`Apply Mimic -> 3D`** a **`Av: 100 / 101 / 102`**.
- **Fyzikální kvalita pohybu (`sdk/fit/physics_losses.py`)**: diferencovatelný **Self-Collision Loss** (všechny nesousedící páry kapslí trupu a končetin) + **Mapa chůze / Footprint Loss** (`slip_mm`, `linearity_mm`, `crossing_mm`) + `refine_clip_physics` zapojený do `fit-motion` (na všech 6/6 segmentech `001-walk` srazil kolize z `20.7–54.0 mm` na **`0.0 mm`** a skluz z `13.6 mm` na **`1.9–3.5 mm`** za 0.95 s CPU) + **IK Foot-Locking** a stavový automat `idle ↔ walk ↔ gesture` v `AvatarRuntime`.
- **Neurální generátor pohybu z controls (`sdk/nn/motion_gen.py`, `avatar4`)**: `MotionControlNet` učený z více `spacetime/1` klipů s `capsule_self_collision_torch` + `footprint_map_loss_torch`, ovládaný přes `(walk_speed, turn_rate, arm_l, arm_r)` (`loss 0.933 → 0.361`, `coll=0.0 mm`, CLI `gen-motion` i tlačítko `Gen Neural` v `5. 3D Studio`).
- **3-vrstvá segmentace popředí (`sdk/nn/masks.py`, `avatar4`)**: `cache → ONNX u2net_human_seg (97.2 % IoU) → OpenCV` napojená do `fit_dqs_body_shape` -> fit těla funguje i na ne-studiových videích (`002-sit-interior` obrys `7.7 → 5.6 px`, `006-taichi` `7.3 → 6.6 px`, `001-walk` `6.7 → 6.3 px`; 10/10 hlavních videí má předpočítaný 3D tvar).
- **Fotorealistická 3D hlava s očima a C2 mimikou (`sdk/fit/head/head_render.py`, `expression.py`, `avatar-head`)**: pixel-level UV rasterizace + 3D oční bulvy s pohledem + C2 Wendland mimika (`0` flipů), CLI `render-head` + tlačítko `Apply Mimic -> 3D`.
- **3D tělo (`sdk/fit/texture/body_bake.py`)**: 24-pohledový 360° multi-segment 2K UV bake — **`102`: `95.9 %`**, **`100`: `95.4 %`**, **`101`: `91.7 %`** + `export-video` (`Export MP4`, studio i 1:1 split-screen).

## 4. Testy a ověření
- **Python `pytest`**: **44/44 PASSED** (vč. `test_physics_losses.py`, `test_body_shape.py`, `test_body_bake.py`, `test_behavior_workflow.py`, `test_sdk_nn.py`, `test_head_sdk.py`, `test_runtime.py`, `test_sdk.py`).
- **C++ build (`cmake --build build/ui -j 4`)**: **0 varování**.
- **C++ `ctest`**: **1/1 PASSED (12/12 doctest)**.
- **Vizuální kontrola screenshoty přes Control API**: `shot_v8_final_studio.png`, `shot_gl_0coll_walkmap.png`, `shot_neural_trained_gl.png`, `shot_v7_slate_walk.png`, `head_render.png` (všechny v `data/derived/editor/`).
