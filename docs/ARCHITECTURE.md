# Architektura `avatar-one` (`ithaca-sdk/1.1.0`)

Doménově vrstvený základ pro automatizovaný 3D fit těla, pohybu, hlavy, mimiky a UV textury z monokulárních i multi-view videí, real-time řízení avatara, Web Studio a nativní 60fps C++17 GUI nad `ithaca-lib`.

## 1. Sdílené konvence (platí pro všechny vrstvy L0–L5 bez výjimky)

- **Jednotky:** metry (`m`), radiány (`rad`), sekundy (`s`).
- **Světový souřadný systém (tělo i hlava 1:1 shodně):** pravotočivý rám `+X` anatomicky vlevo, `+Y` nahoru, `+Z` dopředu.
- **Kamera:** OpenCV pinhole (`+x` vpravo, `+y` dolů, `+z` dopředu), vnitřní a vnější parametry `(fx, fy, cx, cy, R_cw, t_cw)`.
- **Rotace:** 3D rotační vektor (`rad`) v datových kontraktech (`MotionClip/1`, `HeadBank/1`), 6D spojitá reprezentace a `SO(3)` matice uvnitř řešičů a neuronových sítí.
- **Kanonická šablona kostry:** `templates/species/human-rig.json` (`id="human-ragdoll-avatar"`, `sha8=de41f944`, 19 segmentů, 40 DOF, 25 klíčových bodů) — zapečená 1:1 s geometrií a váhami DQS rigu, takže odchylka kloubů mezi `Kin` a `Mesh.k` je `<= 0.1 mm`. Přepínání pro regresní porovnání zajišťuje `AVATAR_ONE_SKELETON=rig|ragdoll` (výchozí `rig`).
- **Lokální finální anatomické tělo:** `data/derived/avatar/_base/default_body_rig.npz` (59 929-vrcholová trojúhelníková DQS síť `V/T/W/UV` + coarse varianta a `n_body = 45 617` s odhaleným anatomickým krkem, doprovázená binárními `ITHM` v1 meshi `default_body.bin` a `default_head.bin`) + verzovaný referenční celotělový mesh `avatar_mesh_full_body/avatar_mesh_full_body_v1.obj`. Finální tělo `default_body_rig.npz` je výchozí pro celý pipeline včetně fitu pohybu, NN inference, UV pečení textury těla (`bake-body`), topologického přišití hlavy (`fit-head-stitch` / `head_stitch_service.py`), exportu `.glb` i náhledů. Volba `AVATAR_ONE_BODY=base` slouží výhradně jako přepínač zpětné kompatibility na starší 20 191-vrcholový quad rig (`base_rig.npz`).
- **Kontakty chodidel:** `contact_pts` tvaru `(T, 4)` v pořadí `[heel_l, toe_l, heel_r, toe_r]`, `contact_feet` tvaru `(T, 2)` v pořadí `[L, R]`.

---

## 2. Striktně acyklická vrstvová architektura (L0–L5)

Závislosti směřují výhradně shora dolů (`L5 -> L4 -> L3 -> L2 -> L1 -> L0`). Zpětné importy do vyšší vrstvy ani cykly mezi paralelními doménami (`perception <-> physics`, `fit <-> nn`, `fit/head <-> fit/texture`) nejsou povoleny; mezi doménami v L1 je zakázán směr `L1_body -> L1_head`, zatímco jednosměrná závislost `L1_head -> L1_body` (např. `sdk/head/rig_uv.py` pro sjednocené načtení DQS rigu a UV souřadnic) je explicitně povolena tak, jak je zakresleno v acyklickém grafu níže. Všechna pravidla automaticky vynucuje AST test `python/tests/test_architecture.py`.

```mermaid
flowchart TD
    L5["L5 Aplikace: sdk/workflow/ (CLI + services/), web/ Studio, ui/ C++ GUI"]
    L4_rt["L4 Runtime: sdk/runtime/ (preview + preview_stages/, behavior)"]
    L4_ex["L4 Export: sdk/export/ (glb)"]
    L3_fit["L3 Fit: sdk/fit/ (spacetime_stages/, body_shape, head/, texture/body_bake_stages/, metrics/)"]
    L3_nn["L3 NN & Refine: sdk/nn/ (FitNet, refine_stages/, yaw_explore, foot_turn_anchors, balloon_fit, train, infer, motion_gen)"]
    L2_perc["L2 Perception: sdk/perception/ (video, masks MASK_CACHE_VER=2)"]
    L2_phys["L2 Physics: sdk/physics/ (capsules, footprints, flow, balance, contour_slices)"]
    L1_body["L1 Body: sdk/body/ (Kin, Mesh, KinematicModel, assets)"]
    L1_head["L1 Head: sdk/head/ (basis, expression, ITHM v1, neck_stitch, fourier_graft, direct_bake, rig_uv)"]
    L0["L0 Core: sdk/core/ + contracts + events (math/rotation, camera, bspline, MotionClip/1, HeadBank/1, paths.py, body_assets.py)"]

    L5 --> L4_rt
    L5 --> L4_ex
    L5 --> L3_fit
    L5 --> L3_nn
    L4_rt --> L3_fit
    L4_rt --> L2_phys
    L4_rt --> L2_perc
    L4_rt --> L1_body
    L4_rt --> L1_head
    L4_ex --> L1_body
    L4_ex --> L1_head
    L3_fit --> L2_phys
    L3_fit --> L2_perc
    L3_fit --> L1_head
    L3_fit --> L1_body
    L3_nn --> L2_phys
    L3_nn --> L2_perc
    L3_nn --> L1_body
    L2_phys --> L1_body
    L2_perc --> L0
    L1_body --> L0
    L1_head --> L1_body
    L1_head --> L0
```

### Přehled vrstev a doménových modulů

#### L0 — `sdk/core/`, `sdk/contracts.py`, `sdk/events/`
Základní matematika, datové kontrakty a jediný resolver cest bez závislosti na vyšších vrstvách:
- **Geometrie a křivky:** `rotation.py`, `frame.py`, `camera.py`, `bspline.py`, `kinematics.py`, `anatomy.py`, `collision.py`, `dqs_raster.py`, `species.py` (`Template`, `template_sha8`).
- **Datové kontrakty a události:** `motion.py` (`MotionClip/1`), `head_bank.py` (`HeadBank/1`), `sdk/contracts.py` (`ithaca-preview/1`, `ithaca-clips/1`, `ithaca-job-events/1`), `sdk/events/` (`AvatarIntent/1`, `AvatarPerception/1`).
- **Jednotná správa cest a assetů:** `paths.py` (jediný modul v celém SDK řešící `REPO_ROOT`, proměnné prostředí `AVATAR_ONE_*` a volitelné read-only fallbacky) a `body_assets.py` (lokální dohledání `default_body_rig.npz` / `base_rig.npz` a deterministické `resolve_pipeline_skeleton_and_rig`).

#### L1 — `sdk/body/` a `sdk/head/`
Kanonická reprezentace lidského těla a 3D hlavy:
- **`sdk/body/`:**
  - `kin.py` — jediná kanonická dopředná kinematika `Kin` (PyTorch + NumPy konverze `pelvis_to_root` a `root_to_pelvis` zapouzdřující kořenový posun pánve),
  - `mesh.py` a `mesh_silhouette.py` — dvouformátový DQS `Mesh` (podporuje trojúhelníkový `default_body_rig.npz` i quad `base_rig.npz`, hrubé i plné rozlišení a diferenciabilní siluetu),
  - `kinematic_model.py` (`KinematicModel` s analytickým `SO(3)` Jacobiánem a kapslemi), `constants.py` (`allow_nonuniform_body_shape`, `sanitize_body_shape`), `assets.py`.
- **`sdk/head/`:**
  - `bank.py`, `contract.py`, `loader.py` — načítání a inspekce `HeadBank/1` a `HeadPack`,
  - `basis.py` (Wendland C2 deformační báze), `expression.py` (mimika, víčka, pohled), `scale_fit.py` (objemový a siluetový odhad měřítka hlavy),
  - `ithm.py` — binární I/O formátu `ITHM` v1 a tónové sjednocení pleti s tělem,
  - `fourier_graft.py`, `spline_cut.py`, `meridian_fairing.py`, `neck_stitch.py`, `pack_graft.py`, `stitch_metrics.py` — Fourierovo napojení a C2 B-spline šev krku s bezešvou triangulací pásu přímo na `default_body_rig.npz` (i legacy `base_rig.npz`),
  - `direct_bake.py`, `rig_uv.py` — přímé UV pečení textury hlavy a jednosměrný adaptér `L1_head -> L1_body` pro sjednocené načítání geometrie a UV souřadnic tělového rigu.

#### L2 — `sdk/perception/` a `sdk/physics/`
Extrakce pozorování z videa a fyzikálně-geometrické ztráty:
- **`sdk/perception/`:**
  - `video.py` — extrakce segmentů videa, mapování 133->25 klíčových bodů, čištění 2D teleportů a odhad fokální délky kamery,
  - `masks.py` — segmentace popředí (cache / ONNX `u2net_human_seg` / GrabCut fallback), filtrování odpojených komponent podle pózy, doplnění chybějících končetin a verzovaná cache masek (`MASK_CACHE_VER = 2`).
- **`sdk/physics/`:**
  - `capsules.py` — analytické vzdálenosti segmentů a penalizace samo-kolizí kapslí těla (NumPy i PyTorch),
  - `footprints.py` — detekce opěrných stop L/R chodidel, měření skluzu (`slip_mm`) a linearity kroku,
  - `flow.py` — optický tok DIS v kloubech a mřížková detekce klidu (`stillness`) pro potlačení falešného chvění,
  - `balance.py` — projekce těžiště (CoM), boční stabilita, párování hlava–chodidla–pánev–ramena a 3D diagnostika postoje,
  - `contour_slices.py` — SDF siluety a 32-řezové obrysové ztráty podle částí těla (`losses.py` sjednocuje exporty).

#### L3 — `sdk/fit/` a `sdk/nn/`
Optimalizační řešiče, neuronové sítě a hodnoticí metriky (bez vzájemných importů `fit <-> nn`):
- **`sdk/fit/`:**
  - `spacetime.py` + `spacetime_stages/` — časoprostorový Levenberg-Marquardt řešič pohybu (analytický Jacobián FK, řídké pásové bloky, SDF siluety, DIS tok, kontakty chodidel, PCA mocap prior, Viterbi),
  - `physics_refine.py` — fyzikální dohlazení klipu a adaptivní 3D IRLS spline kloubů,
  - `body_shape.py` — odhad celkové uniformní škály (resp. proporcí `bone_vec` a obvodů `girth_vec` při `AVATAR_ONE_NONUNIFORM_SHAPE=1`) ze siluet s izolací per-video tvaru,
  - `fit/head/` — multi-view LM+SDF fit tvaru 3D hlavy a mimických bází nad sdílenou kamerou a 6-DOF `head_pose(t)`,
  - `fit/texture/` (`body_bake.py` + `body_bake_stages/`, `bake_masks.py`, `preview_layers.py`) — multi-frame UV pečení textury a bump mapy těla nativně nad `default_body_rig.npz` (i `base_rig.npz`) a export animovaného `ITHM` v1 meshe,
  - `fit/metrics/` (`motion_quality.py`, `silhouette_metrics.py`) — objektivní metriky kvality pohybu a siluety včetně kryptografické provenience kostry (`skeleton_id`, `skeleton_sha8`, `body_rig`).
- **`sdk/nn/`:**
  - `model.py` (`FitNet`), `model_sttr.py` (Generace 3 `STJointFitNet` se Spatial Joint Transformerem + CoordConv ResCNN + 2-krokovou IEF hlavou), `losses.py`, `train.py` (učení se zahřívací fází fyzikálních ztrát a teacher destilací), `infer.py` (rychlá predikce `MotionClip/1`, ve výchozím režimu s uzamčenou uniformní škálou meshe `lock_shape=True`),
  - `refine.py` + `refine_stages/` — vícefázové IK a siluetové doladění výstupu `FitNet` (včetně usazení hlavy/3D očí `head_eye_seating.py` a zachování čistého krku meshe proti vlasům), doplněné o `yaw_explore.py` (průzkum větví otočení), `foot_turn_anchors.py` (kotvy otoček chodidel H1–H7 / C10 a limity úhlové rychlosti/zrychlení pánve), `balloon_fit.py` (objemové nafouknutí do siluety), `anchor_propagate.py` a `lr_flow_disambig.py` (rozlišení L/R končetin z optického toku),
  - `motion_gen.py` a `muscle_rl.py` — generování pohybu (`MotionControlNet`) a svalové RL řízení chůze po dráze CoM,
  - `live_preview.py`, `head_helper.py`.

#### L4 — `sdk/runtime/` a `sdk/export/`
Real-time běhové prostředí, generování náhledů a export 3D assetů:
- **`sdk/runtime/`:**
  - `__init__.py` (`AvatarRuntime`, `FaceState`, `apply_foot_locking`) — 90-fps smyčka kombinující lokomoci z `MotionClip/1`, IK ukotvení chodidel, plynulé přechody stavů, visemy řeči a záměry `AvatarIntent/1`,
  - `behavior.py` — skriptovatelné programy chování a časové osy záměrů (`ithaca-behavior/1`),
  - `preview.py` + `preview_stages/` (`assets_hash.py`, `render_2d3d.py`, `render_panels.py`, `diagnostics.py`, `exporter.py`) — export `ithaca-preview/1` JSON, 2D/3D video overlayů, tříbarevného 32-řezového obrysového panelu s pozicí očí (`render_panels.py`), adaptivních 3D spline trajektorií, `ITHM` v1 / `ITHB` v1 binárních meshů a 64bit FNV-1a otisku `compute_pipeline_fingerprint`.
- **`sdk/export/`:**
  - `glb.py` — samostatný export sjednoceného otexturovaného DQS avatara (včetně volitelně přišité 3D hlavy) do standardního binárního glTF 2.0 / `.glb`. Modul dodržuje striktní hranici `L4_export -> L1/L0` (importuje pouze `sdk.body` a `sdk.head`, se zákazem zpětných importů do `sdk.workflow` i `web` vynuceným v `test_no_backward_layer_imports`).

#### L5 — `sdk/workflow/`, `web/` a `ui/`
Tenká aplikační a prezentační vrstva volající služby nižších vrstev (bez importů `sdk/workflow -> web`):
- **`sdk/workflow/services/` (9 typovaných aplikačních služeb bez závislosti na `argparse`, každá `<= 350` řádků):**
  - `fit_service.py` (`run_fit_motion`),
  - `body_service.py` (`run_fit_body`, `run_bake_body`),
  - `export_service.py` (`run_import_video`, `run_export_glb`, `run_export_video`),
  - `nn_service.py` (`run_train_nn`, `run_infer_nn`),
  - `motion_gen_service.py` (`run_gen_motion`, `run_train_muscle_rl`),
  - `head_service.py` (`run_fit_head`, `run_render_head`, delegace `run_fit_head_stitch`),
  - `head_stitch_service.py` (`FitHeadStitchConfig`, topologické přišití hlavy na `default_body_rig.npz` / `base_rig.npz`),
  - `runtime_service.py` (`run_scan_clips`, `run_export_preview`, `run_behavior_program`, `run_runtime_demo`),
  - `metrics_service.py` (`run_motion_metrics`), sjednocené návratovým typem `ServiceResult` a proudem událostí `ithaca-job-events/1`.
- **`sdk/workflow/` tenké CLI adaptéry:** `python -m avatar_one.sdk.workflow` rozdělené do **6 tenkých CLI adaptérů** (`cli_fit.py`, `cli_nn.py`, `cli_head.py`, `cli_export.py`, `cli_runtime.py`, `cli_metrics.py` — s vynuceným limitem `<= 220` řádků pro tenké adaptéry a `<= 380` řádků pro celý `sdk/workflow/`), doplněné o `cli_helpers.py`, `project.py`, `targets.py` a `editor_api.py`.
- **Zpětně kompatibilní re-export shimy (`LEGACY_SHIM_MODULES`):** historické moduly (`sdk.nn.{kin,mesh,masks}`, `sdk.fit.{contour_slices,physics_flow,physics_geometry,physics_losses}`, `sdk.fit.head.{basis,expression,graft}`, `sdk.fit.texture.direct_bake`, `sdk.head_bridge.{contract,graft,loader,scale_fit,spline_stitch}`, `sdk.extract{.video}`) jsou zachovány pouze jako tenké veřejné re-exporty pro externí skripty; žádný produkční modul uvnitř `avatar_one` je nesmí importovat (`test_no_internal_shim_imports_in_production_code`).
- **`web/`:** HTTP server, správa úloh a modulární Web Studio (`server.py`, `jobs.py`, `data.py`, `ui.py`, `ui_styles.py`, `ui_scripts.py`; každý soubor `<= 350` řádků, `ui.py <= 280` řádků).
- **`ui/`:** Nativní 60fps C++17 GUI nad `ithaca-lib` (`avatar-one-gui`, `avatar-fit-head-editor`, asynchronní OpenGL 3D `SceneViewport3D`, `MeshClip` `ITHM`/`ITHB` v1 čtečka, `EditorCtl`, `LivePreviewWatcher`, `HeadBankRegistry`, `WorkflowRunner`, `pipeline_hash.cpp`), kde každý `.cpp` / `.h` soubor podléhá striktnímu limitu `<= 650` řádků.

---

## 3. Datový tok zpracování klipu a tvorby avatara

```mermaid
flowchart LR
    V["Vstupní video (.mp4 / .mov)"] --> P["L2 sdk.perception\nextract_video_segment + masks (MASK_CACHE_VER=2)"]
    P --> A["*.arrays.npz + masks.npz\n(2D klouby, kamera, siluety)"]

    A --> INF["L3 sdk.nn.infer + refine_stages/\n(FitNet/STJointFitNet + yaw_explore + foot_turn_anchors + balloon_fit)"]
    A --> ST["L3 sdk.fit.spacetime_stages/\n(časoprostorový LM + SDF + DIS tok)"]
    A --> BS["L3 sdk.fit.body_shape\n(uniformní škála / opt-in proporce)"]

    INF --> MC["L0 MotionClip/1\n(kanonická kostra human-rig.json)"]
    ST --> MC

    MC --> MET["L3 sdk.fit.metrics\n(ithaca-motion-metrics/1 + skeleton_sha8)"]
    MC --> TR["L3 sdk.nn.train\n(fyzikální warm-up + teacher)"]
    MC --> FH["L3 sdk.fit.head + L1 sdk.head\n(HeadBank/1 + C2 spline šev krku na default_body_rig.npz)"]
    MC --> BT["L3 sdk.fit.texture.body_bake_stages/\n(UV textura + bump + ITHM v1)"]
    BS --> BT
    FH --> BT

    MC --> PR["L4 sdk.runtime.preview_stages/\n(ithaca-preview/1 + render_panels + preview_mesh.bin)"]
    BT --> PR
    BT --> GLB["L4 sdk.export.glb\n(avatar.glb)"]
    PR --> UI["L5 C++ ui/ & web/ Studio\n(60fps OpenGL 3D přehrávač + 32 řezů)"]
```

---

## 4. Architektonické invarianty (vynucované automatickými testy)

1. **0 cyklických či zpětných importů mezi vrstvami (`test_no_backward_layer_imports`):** žádný modul v `L0..L4` (včetně `sdk/export` a `sdk/workflow` vůči `web`) nesmí importovat vyšší vrstvu ani zakázanou sousední doménu (`fit <-> nn`, `fit/head <-> fit/texture`, `perception <-> physics`, `body -> head`), zatímco jednosměrný `L1_head -> L1_body` (`rig_uv.py`) zachovává striktní DAG.
2. **0 monolitů v Pythonu (`<= 800` řádků, L5 `sdk/workflow` `<= 380`, `services/` & `web/` `<= 350`, tenké CLI adaptéry `<= 220`) i C++ UI (`<= 650` řádků):** `test_anti_monolith_line_limits` (`MONOLITH_LINE_ALLOWLIST = {}`), `test_cpp_ui_anti_monolith_line_limits` (`MAX_CPP_UI_FILE_LINES = 650`, 0 výjimek v `ui/src`, `ui/include`, `ui/tests`) a `test_workflow_services.py` vynucují kohezní modulární rozklad a nulový import `argparse` v `sdk/workflow/services/`.
3. **0 pevných externích cest mimo `sdk/core/paths.py` (`test_no_hardcoded_external_paths_outside_core_paths`):** žádný jiný modul nesmí v kódu obsahovat absolutní uživatelské cesty (`/Users/`, `/home/`) ani názvy sesterských pracovních složek.
4. **0 přímých přístupů k `.offset[0]` mimo `sdk/body/kin.py` (`test_p2_no_raw_offset0_outside_kin_py`):** převod mezi pozicí pánve a počátkem kořene kostry probíhá výhradně přes `Kin.pelvis_to_root` a `Kin.root_to_pelvis` (shoda `Kin` vs `Mesh.k` `<= 0.1 mm` v `test_p1_kin_and_mesh_skeleton_match_within_0_1_mm`).
5. **1:1 bitová shoda Python a C++ `pipeline_hash` (`test_avatar_one_ui`, `test_avatar_one_ui_extra` + `compute_pipeline_fingerprint`):** 64bit FNV-1a otisk počítaný v Pythonu (`sdk/runtime/preview_stages/assets_hash.py`) i v C++ (`ui/src/pipeline_hash.cpp`) vrací identický 16znakový hex řetězec přes:
   - **10 skutečných implementačních souborů modelů a fází pipeline:** `sdk/nn/infer.py`, `sdk/nn/model.py`, `sdk/nn/model_sttr.py`, `sdk/nn/refine_stages/segment.py`, `sdk/nn/refine_stages/silhouette.py`, `sdk/nn/refine_stages/head_eye_seating.py`, `sdk/perception/masks.py`, `sdk/physics/contour_slices.py`, `sdk/runtime/preview_stages/exporter.py`, `sdk/runtime/preview_stages/render_2d3d.py`,
   - aktivní šablonu kostry (`AVATAR_ONE_SKELETON` -> `human-rig.json` / `human-ragdoll.json`),
   - aktivní tělový rig (`AVATAR_ONE_BODY` / `AVATAR_ONE_BODY_RIG` / `AVATAR_ONE_BASE_RIG`, 64KB head+tail chunking s prefixem jména souboru),
   - aktivní váhy neuronové sítě (`AVATAR_ONE_FITNET_CKPT`, s fallbackem na `data/derived/editor/fitnet_teacher.pt`, 64KB head+tail chunking),
   - příznak neuniformního tvaru těla (`AVATAR_ONE_NONUNIFORM_SHAPE=1|true|yes|on` -> `nonuniform=1`).
6. **0 interních importů legacy re-export shimů a výchozí uniformní škála avatara (`test_no_internal_shim_imports_in_production_code`, `allow_nonuniform_body_shape`):** produkční moduly v `python/src/avatar_one/` neimportují žádný modul z `LEGACY_SHIM_MODULES` a mesh avatara podléhá ve všech fázích (`infer-nn`, `fit-body`, `bake-body`, `export-glb`, `motion-metrics`) pouze celkové uniformní škále a kloubové póze (pokud není explicitně zadáno `AVATAR_ONE_NONUNIFORM_SHAPE=1`).
