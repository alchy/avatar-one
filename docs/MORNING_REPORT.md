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
- **3D tělo (`sdk/fit/texture/body_bake.py`)**: 24-pohledový 360° multi-segment 2K UV bake přes všechny segmenty turnaround videí — **`102-shorclip-pose-model`: `95.9 %` pokrytí** (`avatars/avatar_102.png`, 17 s), **`100-shortclip-pose-model`: `95.4 %` pokrytí** (`avatars/avatar_100.png`, 26 s) a **`101-shortclip-pose-mode`: `91.7 %` pokrytí** (`avatars/avatar_101.png`, 31 s). Přepínatelné 1 klikem přímo v UI (`Av: 100 / 101 / 102` v horní liště i `5. 3D Studio`) i přes CLI `export-preview --avatar`; 100 % námi generovaný 3D UV render libovolného pohybu s **3-bodovým studiovým osvětlením, měkkým kontaktním stínem na 3D podlaze a auto-framingem dráhy chůze** (`001-walk` na zapečeném 3D avataru, 60 snímků za **~2 s** = 30 fps CPU).
- **3D hlava (`sdk/fit/head/turnaround_fit.py`, `avatar-head`)**: multi-view C2 fit na `102` za **6.5 s**, **0 flipů**, holdout SDF `30.3 → 11.5 px` (−62 %), UV pokrytí **`93.2 %`**, 2-pohledový 3D stínovaný + otexturovaný render (`head_render.png`).
- **FitNet (`avatar4`)**: `m2s.pt` potvrzen jako nejsilnější produkční checkpoint po vyhodnocení noční destilace `m2s2` na 3 holdout videích (**`0` otoček**, **`0` předozad**, **`0` míhání opory** na 8/8 stáních, IoU `0.725 / 0.641 / 0.730`). Zároveň `avatar4` nezávisle potvrdil zlepšení našeho batch refitu `spacetime/1` na svých metrikách (`101` IoU **`0.748`**, `001-walk` IoU **`0.705`** / 0 otoček, `c43L11` IoU **`0.734`**). Živé srovnání v editoru (`480-540`): `FitNet m2s` (`IoU 66.6 %, kp 5.7 px`) vs `spacetime/1` (`IoU 74.6 %, kp 2.3 px`).

## 4. Testy a ověření
- **Python `pytest`**: **36/36 PASSED** (vč. `test_body_shape.py`, `test_body_bake.py`, `test_behavior_workflow.py`, `test_sdk_nn.py` vč. `fit_body_shape_to_silhouette`, `test_head_sdk.py`, `test_runtime.py`, `test_sdk.py`).
- **C++ build (`cmake --build build/ui -j 4`)**: **0 varování**.
- **C++ `ctest`**: **1/1 PASSED (11/11 doctest)**.
- **Vizuální kontrola screenshoty přes Control API**: `shot_v7_body_av.png`, `shot_v7_studio_av.png`, `shot_studio_3pt_walk.png`, `shot_avatar100_walk.png`, `shot_avatar102_walk.png`, `shot_infer_nn_compare.png` (všechny v `data/derived/editor/`).
