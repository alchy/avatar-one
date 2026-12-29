# Architektura `avatar-one` (`ithaca-sdk/1.1.0`)

Doménově vrstvený základ pro automatizovaný 3D fit těla, pohybu, hlavy, vlasů, mimiky a UV textury z monokulárních i multi-view videí, real-time řízení avatara, Web Studio s interaktivním 3D eye-gaze viewportem a nativní 60fps C++17 GUI nad `ithaca::gui_core` (desktop okna, Metal/Direct3D 11 `EmbeddedView` i Windows x86_64 cross-build).

## 1. Sdílené konvence (platí pro všechny vrstvy L0–L5 bez výjimky)

- **Jednotky:** metry (`m`), radiány (`rad`), sekundy (`s`).
- **Světový souřadný systém (tělo i hlava 1:1 shodně):** pravotočivý rám `+X` anatomicky vlevo, `+Y` nahoru, `+Z` dopředu.
- **Kamera:** OpenCV pinhole (`+x` vpravo, `+y` dolů, `+z` dopředu), vnitřní a vnější parametry `(fx, fy, cx, cy, R_cw, t_cw)`, s automatickým sladěním rozlišení a ohniskové vzdálenosti vůči `video.json` a `kp2d_det` v `sdk/core/camera.py`.
- **Rotace:** 3D rotační vektor (`rad`) v datových kontraktech (`MotionClip/1`, `HeadBank/1`), 6D spojitá reprezentace a `SO(3)` matice uvnitř řešičů a neuronových sítí.
- **Kanonická šablona kostry:** `templates/species/human-rig.json` (`id="human-ragdoll-avatar"`, `sha8=de41f944`, 19 segmentů, 40 DOF, 25 klíčových bodů) — zapečená 1:1 s geometrií a váhami DQS rigu, takže odchylka kloubů mezi `Kin` a `Mesh.k` je `<= 0.1 mm`. Přepínání pro regresní porovnání zajišťuje `AVATAR_ONE_SKELETON=rig|ragdoll` (výchozí `rig`).
- **Lokální finální anatomické tělo:** `data/derived/avatar/_base/default_body_rig.npz` (59 929-vrcholová trojúhelníková DQS síť `V/T/W/UV` + coarse varianta a `n_body = 45 617` s odhaleným anatomickým krkem, doprovázená binárními `ITHM` v1 meshi `default_body.bin` a `default_head.bin`) + verzovaný referenční celotělový mesh `avatar_mesh_full_body/avatar_mesh_full_body_v1.obj`. Finální tělo `default_body_rig.npz` je výchozí pro celý pipeline včetně fitu pohybu, NN inference, UV pečení textury těla (`bake-body`), topologického přišití hlavy (`fit-head-stitch` / `head_stitch_service.py`), exportu `.glb` i náhledů. Ve výchozím režimu platí striktně uniformní škála (`bone = 1.0`, `girth = 1.0`); `AVATAR_ONE_BODY=base` slouží výhradně pro zpětnou kompatibilitu se starším 20 191-vrcholovým quad rigem (`base_rig.npz`).
- **Kontakty chodidel:** `contact_pts` tvaru `(T, 4)` v pořadí `[heel_l, toe_l, heel_r, toe_r]`, `contact_feet` tvaru `(T, 2)` v pořadí `[L, R]`.

---

## 2. Striktně acyklická vrstvová architektura (L0–L5)

Závislosti směřují výhradně shora dolů (`L5 -> L4 -> L3 -> L2 -> L1 -> L0`). Zpětné importy do vyšší vrstvy ani cykly mezi paralelními doménami (`perception <-> physics`, `fit <-> nn`, `fit/head <-> fit/texture`, `head_bridge <-> fit/nn`) nejsou povoleny; mezi doménami v L1 je zakázán směr `L1_body -> L1_head`, zatímco jednosměrná závislost `L1_head -> L1_body` (např. `sdk/head/rig_uv.py` pro sjednocené načtení DQS rigu a UV souřadnic) je explicitně povolena tak, jak je zakresleno v acyklickém grafu níže. Všechna pravidla automaticky vynucuje AST test `python/tests/test_architecture.py`.

```mermaid
flowchart TD
    L5["L5 Aplikace: sdk/workflow/ (CLI + services/), web/ Studio (viewer3d), ui/ (avatar_one_ui_views + EmbeddedView)"]
    L4_rt["L4 Runtime: sdk/runtime/ (AvatarRuntime, hand_gestures, behavior, preview_stages/)"]
    L4_ex["L4 Export: sdk/export/ (glb 2-primitive Body+Head)"]
    L3_fit["L3 Fit: sdk/fit/ (spacetime_stages/, body_shape, head/, texture/delight + body_bake_stages/, metrics/)"]
    L3_nn["L3 NN & Refine: sdk/nn/ (FitNet, Gen3 model_sttr, T-frame refine_stages/, motion_constraints, train, infer, motion_gen)"]
    L3_hb["L3 Head Bridge: sdk/head_bridge/ (kompatibilní fasáda + fit_head_cli)"]
    L2_perc["L2 Perception: sdk/perception/ (video, masks + outline.npz MASK_CACHE_VER=2)"]
    L2_phys["L2 Physics: sdk/physics/ (capsules + ruce, joint_effort, footprints, flow, balance, contour_slices)"]
    L1_body["L1 Body: sdk/body/ (Kin, Mesh, swing_twist DQS, KinematicModel, constants)"]
    L1_head["L1 Head: sdk/head/ (basis, expression, openxr_expr, hair_layer FTL-XPBD, lean ITHM v1, neck_stitch, rig_uv)"]
    L0["L0 Core: sdk/core/ + contracts + events (camera, paths Gen3, body_assets, dqs_raster, species, kinematics, motion)"]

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
    L3_hb --> L1_head
    L3_hb --> L0
    L2_phys --> L1_body
    L2_perc --> L0
    L1_body --> L0
    L1_head --> L1_body
    L1_head --> L0
```

### Přehled vrstev a doménových modulů

#### L0 — `sdk/core/`, `sdk/contracts.py`, `sdk/events/`
Základní matematika, datové kontrakty a jediný resolver cest bez závislosti na vyšších vrstvách:
- **Kamera a geometrie:**
  - `camera.py` — pinhole projekce `Camera`, `extract_cameras_from_arrays_npz` a automatické sladění rozlišení a ohniskové vzdálenosti z `video.json` a 2D detekcí (`extract_video_meta_dimensions`, `extract_video_meta_focal_px`, `reconcile_source_dimensions`),
  - `rotation.py`, `frame.py`, `bspline.py`, `kinematics.py` (`Pose`, `capsules_world`, `keypoint_positions`), `anatomy.py`, `collision.py`, `dqs_raster.py`, `species.py` (`Template`, `Segment`, `template_sha8`).
- **Datové kontrakty a události:** `motion.py` (`MotionClip/1`), `head_bank.py` (`HeadBank/1`), `sdk/contracts.py` (`ithaca-preview/1`, `ithaca-clips/1`, `ithaca-job-events/1`), `sdk/events/` (`AvatarIntent/1`, `AvatarPerception/1`).
- **Jednotná správa cest a assetů:**
  - `paths.py` — jediný modul v celém SDK řešící `REPO_ROOT`, proměnné prostředí `AVATAR_ONE_*`, aliasy Gen 3 checkpointů `STJointFitNet` (`gen3` / `gen3_m1` -> `m9_gen3_m1_sttr-cnn-d0.25-fy0.3.pt`, `gen3_m2` -> `m9_gen3_m2_core_anat.pt`), dohledávání modelů/masek/videí a volitelné read-only fallbacky,
  - `body_assets.py` — lokální dohledání `default_body_rig.npz` / `base_rig.npz` a deterministické `resolve_pipeline_skeleton_and_rig`.

#### L1 — `sdk/body/` a `sdk/head/`
Kanonická reprezentace lidského těla, 3D hlavy, mimiky a kraniálních vlasů:
- **`sdk/body/`:**
  - `kin.py` — jediná kanonická dopředná kinematika `Kin` (PyTorch + NumPy konverze `pelvis_to_root` a `root_to_pelvis` zapouzdřující kořenový posun pánve),
  - `mesh.py` a `mesh_silhouette.py` — dvouformátový DQS `Mesh` nad kanonickým 59 929-vrcholovým `default_body_rig.npz` (i legacy quad `base_rig.npz`), s podporou hrubého/plného rozlišení a diferencovatelné siluety,
  - `swing_twist.py` — procedurální diferencovatelný swing-twist DQS končetin ve stylu GNM (`SwingTwistRig`, `build_swing_twist_rig`, `swing_twist_dqs`, `extract_axial_twist`), který rovnoměrně rozkládá axiální rotaci podél osy končetiny bez kolapsu objemu kloubů („candy-wrapper“),
  - `kinematic_model.py` (`KinematicModel` s analytickým `SO(3)` Jacobiánem a kapslemi), `constants.py` (`allow_nonuniform_body_shape`, `sanitize_body_shape`, výchozí invariant uniformní škály).
- **`sdk/head/`:**
  - `contract.py`, `loader.py` — načítání a inspekce `HeadBank/1` a `HeadPack`,
  - `basis.py` (Wendland C2 deformační báze), `expression.py` (C2 mimika, víčka, pohled, odhad středů očí),
  - `openxr_expr.py` — obousměrné mapování mezi `FaceExpressionState` / `HeadExpressionParams` a standardy **OpenXR 68** (`XR_FB_face_tracking2` / `XR_ANDROID_face_tracking`, 63 obličejových + 5 jazykových blendshapů) a **ARKit 52** (`face_state_to_openxr68`, `openxr68_to_face_state`, `face_state_to_arkit52`, `arkit52_to_face_state`),
  - `hair_layer.py` — 4-zónová kraniální segmentace skalpu (`crown`, `temporal_l`, `temporal_r`, `occipital` s nulovými kořínky na obličeji, očích, uších a krku), generování kónických 3D vlasových pásů (`CranialHairGroom`) a vektorizovaný FTL-XPBD fyzikální řešič s kolizemi lebky a krku (`simulate_hair_ftlx_sequence`) exportovaný do `ITHM` v1 s metadaty `hair_mesh_bin` pro C++ `MeshClip`,
  - `ithm.py` — úsporný binární I/O formátu `ITHM` v1 s výchozím `include_normals=False` (šetří ~50 % diskového prostoru a přeskakuje výpočet per-frame normál, zapisuje `"has_normals"` do JSON metadat), svařování normál přes šev krku (`compute_smooth_vertex_normals`) a Lab tónové sjednocení pleti hlavy s tělem,
  - `scale_fit.py`, `fourier_graft.py`, `spline_cut.py`, `meridian_fairing.py`, `neck_stitch.py`, `pack_graft.py`, `stitch_metrics.py` — Fourierovo napojení a C2 B-spline šev krku přímo na `default_body_rig.npz` (i legacy `base_rig.npz`),
  - `direct_bake.py`, `rig_uv.py` — přímé UV pečení textury hlavy a jednosměrný adaptér `L1_head -> L1_body`.

#### L2 — `sdk/perception/` a `sdk/physics/`
Extrakce pozorování z videa a fyzikálně-biomechanické ztráty:
- **`sdk/perception/`:**
  - `video.py` — extrakce segmentů videa, mapování 133->25 klíčových bodů, čištění 2D teleportů a odhad fokální délky kamery,
  - `masks.py` — 3-vrstvá extrakce masek popředí (`cache -> ONNX u2net_human_seg -> OpenCV/GrabCut`), řídké i husté načítání `outline.npz` podle ID snímku s validací pokrytí, automatické sladění škály keše masek (`_reconcile_mask_scale`) vůči `video.json` a `kp2d_det`, filtrování odpojených komponent podle pózy, doplnění chybějících končetin a verzovaná keš (`MASK_CACHE_VER = 2`).
- **`sdk/physics/`:**
  - `capsules.py` — analytické vzdálenosti segmentů a penalizace samo-kolizí kapslí těla včetně kolizních kapslí rukou (`hand_l`, `hand_r` proti trupu, stehnům a druhé ruce; NumPy i PyTorch),
  - `joint_effort.py` — Newton-Eulerova inverzní dynamika kloubních momentů (`N·m`), odhad GRF opory/letu a normalizované křivky regionálního svalového úsilí (`legs`, `core`, `arms`, `neck`) v `compute_clip_joint_effort`,
  - `footprints.py` — detekce opěrných stop L/R chodidel, měření skluzu (`slip_mm`) a linearity kroku,
  - `flow.py` — optický tok DIS v kloubech a mřížková detekce klidu (`stillness`) pro potlačení falešného chvění,
  - `balance.py` — projekce těžiště (CoM), boční stabilita, párování hlava–chodidla–pánev–ramena a 3D diagnostika postoje,
  - `contour_slices.py` — SDF siluety a 32-řezové obrysové ztráty podle částí těla (`losses.py` sjednocuje exporty).

#### L3 — `sdk/nn/`, `sdk/fit/` a `sdk/head_bridge/`
Neuronové sítě, kinematická omezení, optimalizační řešiče, odsvícení textur a hodnoticí metriky (bez vzájemných importů `fit <-> nn` ani `head_bridge <-> fit/nn`):
- **`sdk/nn/`:**
  - `model.py` (`FitNet`), `model_sttr.py` (Generace 3 `STJointFitNet`: Spatial Joint Transformer + CoordConv ResCNN + TwoScale BiGRU + 2-kroková IEF hlava + živé 2D výřezy siluety a pohybového toku v kanálech `LIVE_IMG_CH = (0, 2, 3)`: `0=obrys`, `2=tok_u`, `3=tok_v` sestavované ve `build_cnn_mask_crops`), `losses.py`, `train.py`, `infer.py` (rychlá predikce `MotionClip/1`, výchozí `lock_shape=True` s uniformní škálou),
  - `refine.py` + `refine_stages/` (`segment.py`, `silhouette.py`, `head_eye_seating.py`, `detections.py`, `posture_priors.py`) — vícefázové B-spline IK a celosekvenční `T`-snímkové siluetové a oční usazení (Kolo 2b optimalizuje C² B-spline přes celosekvenční `T`-snímkovou FK, 2D linii očí a osu trupu, `stationary_keypoint_stillness_loss`, `floor_antislip_loss`, subsamplované DQS SDF s ochranou čistého krku proti vlasům `hair_neck_zone_mask` / `neck_clavicle_preserve_loss` a 3D usazení očí a temene `mesh_face_2d_loss` / `crown_top_seating_loss`), doplněné o `yaw_explore.py`, `foot_turn_anchors.py`, `balloon_fit.py`, `anchor_propagate.py` a `lr_flow_disambig.py`,
  - `motion_constraints.py` — kinematická omezení pohybu ve stylu Kimodo nad 40-DOF `MotionClip` (`Waypoint2D`, `FootPinSpan`, `EndEffectorTarget`, `KinematicConstraintSet`): Fáze A analytické pásové `O(T)` minimum-jerk spline tvarování dráhy kořene `(X, Z)` a yaw + Fáze B diferencovatelná PyTorch IK s ROM limity, anti-skate ukotvením stojné nohy a 3D cíli koncových efektorů + evaluace `evaluate_constraint_following`,
  - `motion_gen.py` (`MotionControlNet` napojený na `motion_constraints.py`) a `muscle_rl.py` (svalové RL řízení chůze po dráze CoM),
  - `live_preview.py`, `head_helper.py`.
- **`sdk/fit/`:**
  - `spacetime.py` + `spacetime_stages/` — časoprostorový Levenberg-Marquardt řešič pohybu (analytický Jacobián FK, řídké pásové bloky, SDF siluety, DIS tok, kontakty chodidel, PCA mocap prior, Viterbi),
  - `physics_refine.py` — fyzikální dohlazení klipu a adaptivní 3D IRLS spline kloubů,
  - `body_shape.py` — odhad celkové uniformní škály (resp. proporcí `bone_vec` a obvodů `girth_vec` při `AVATAR_ONE_NONUNIFORM_SHAPE=1`) ze siluet s izolací per-video tvaru,
  - `fit/head/` (`turnaround_fit.py`, `multiview_lm.py`, `face_landmarks.py`, `head_render.py`) — multi-view LM+SDF fit tvaru 3D hlavy a mimických bází nad sdílenou kamerou a 6-DOF `head_pose(t)`,
  - `fit/texture/` (`delight.py`, `body_bake.py` + `body_bake_stages/`, `bake_masks.py`, `preview_layers.py`) — multi-frame UV pečení textury těla nativně nad `default_body_rig.npz` (i `base_rig.npz`), intrinsic **L1 sférické harmonické odsvícení UV albeda** s potlačením zrcadlových odlesků v CIE Lab (`delight_baked_albedo`, `specular_despike`) a víceúrovňová syntéza bump a tangent-space OpenGL normálových map (`synthesize_multiscale_detail_maps` v `delight.py`), plus export animovaného `ITHM` v1 meshe,
  - `fit/metrics/` (`motion_quality.py`, `silhouette_metrics.py`) — objektivní metriky kvality pohybu a siluety včetně kryptografické provenience kostry (`skeleton_id`, `skeleton_sha8`, `body_rig`).
- **`sdk/head_bridge/`:**
  - Zpětně kompatibilní fasáda nad L1 `sdk/head` (`__init__.py`) a tenký CLI vstupní bod `fit_head_cli.py` pro nativní C++ editor `avatar-fit-head-editor` (oddělený od `fit`/`nn`/`runtime`/`export`/`workflow`/`web`; zastaralý prototyp `neck_fit_editor.py` je vyřazen).

#### L4 — `sdk/runtime/` a `sdk/export/`
Real-time běhové prostředí, procedurální gesta, generování náhledů a export 3D assetů:
- **`sdk/runtime/`:**
  - `__init__.py` (`AvatarRuntime`, `FaceState`, `apply_foot_locking`) — 90-fps smyčka kombinující lokomoci z `MotionClip/1`, IK ukotvení chodidel, plynulé přechody stavů, visemy řeči a záměry `AvatarIntent/1`,
  - `hand_gestures.py` — 60fps procedurální gesta horní poloviny těla a zápěstí s anticipací ve stylu Handcraft (`GESTURE_CATALOG`: `idle_breathing`, `conversational_open`, `point_emphasis`, `carry_load_yield`, `two_hand_present`, `thoughtful_chin`; C2 kvintické obálky a `apply_hand_gesture` / `eval_hand_gesture_delta` aplikované výhradně na horní DOF s přísným zachováním `root_pos`, `contact_feet`, dolních končetin a `clip.height`),
  - `behavior.py` — skriptovatelné programy chování, reaktivní pravidla a časové osy záměrů `ithaca-behavior/1` integrované s `hand_gestures.py`,
  - `preview.py` + `preview_stages/` (`assets_hash.py`, `render_2d3d.py`, `render_panels.py`, `diagnostics.py`, `exporter.py`) — export `ithaca-preview/1` JSON, 2D/3D video overlayů, tříbarevného 32-řezového obrysového panelu s pozicí očí (`render_panels.py`), adaptivních 3D spline trajektorií, `ITHM` v1 / `ITHB` v1 binárních meshů a 64bit FNV-1a otisku `compute_pipeline_fingerprint`.
- **`sdk/export/`:**
  - `glb.py` — samostatný export 2-primitivního `"Body"` + `"Head"` binárního **glTF 2.0 (`.glb`)** bez závislosti na Blenderu, se svařenými hladkými normálami přes šev krku, PBR materiály (`baseColorTexture`, `normalTexture`) a podporou obličejových morph targetů. Modul dodržuje striktní hranici `L4_export -> L1/L0` (importuje pouze `sdk.body` a `sdk.head`, se zákazem zpětných importů do `sdk.fit`, `sdk.nn`, `sdk.workflow` i `web` vynuceným v `test_no_backward_layer_imports`).

#### L5 — `sdk/workflow/`, `avatar_one/web/` a nativní C++ UI (`ui/`)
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
- **Zpětně kompatibilní re-export shimy (`LEGACY_SHIM_MODULES`):** historické moduly (`sdk.body.assets`, `sdk.head.bank`, `sdk.nn.{kin,mesh,masks}`, `sdk.fit.{contour_slices,physics_flow,physics_geometry,physics_losses}`, `sdk.fit.head.{basis,expression,graft}`, `sdk.fit.texture.direct_bake`, `sdk.head_bridge.{contract,graft,loader,scale_fit,spline_stitch}`, `sdk.extract{.video}`) jsou zachovány pouze jako tenké veřejné re-exporty pro externí skripty; žádný produkční modul uvnitř `avatar_one` je nesmí importovat (`test_no_internal_shim_imports_in_production_code`).
- **`avatar_one/web/` (`:8766`):** HTTP orchestrátor úloh, katalog klipů a modulární Web Studio (`server.py`, `jobs.py`, `data.py`, `ui.py`, `ui_styles.py`, `ui_scripts.py`) doplněné o **`viewer3d.py`** — offline interaktivní 3D viewport (volumetrické kapsle, 25-KP kostra, stopy a kontakty chodidel, indikátor úsilí, živé sledování pohledu očí kurzorem myši a přímé stažení `.glb` přes `/api/preview-3d` a `/api/avatar.glb`).
- **`ui/` (nativní C++17 GUI nad `ithaca-lib`):**
  - Headless jádro **`avatar_one_ui_core`** (`ithaca::core`, `ithaca::io`, `ithaca::process` — `MeshClip` `ITHM`/`ITHB` v1 včetně vrstvy `hair_mesh_bin`, `EditorCtl`, `LivePreviewWatcher`, `HeadBankRegistry`, `WorkflowRunner`, `pipeline_hash.cpp`),
  - Sdílená bez-okenní knihovna pohledů **`avatar_one_ui_views`** (`AvatarOneApp`, `HeadFitEditorApp`) postavená nad `ithaca::gui_core`, `ithaca::view`, `ithaca::view3d_core` a `ithaca::render_api` s **0 symboly SDL3 / OpenGL**,
  - Samostatná 60fps desktopová okna **`avatar-one-gui`** (`./run-gui.sh`) a **`avatar-fit-head-editor`** (`./run-gui-head.sh`),
  - Nativní pluginové / offscreen hostování nad **Metal (macOS)** a **Direct3D 11 (Windows)** přes **`ithaca::gui::EmbeddedView`** ověřené v **`test_avatar_one_embedded`** (2 paralelně izolované instance, `captureFrame()`, Retina `2.0x` DPI, 0 GPU leaků po `detach()`),
  - Křížový překlad **macOS → Windows x86_64** přes MinGW-w64 (`./run-gui.sh --cross-windows` -> `build/ui-win64/*.exe`). Každý `.cpp` / `.h` soubor v `ui/` podléhá striktnímu limitu `<= 650` řádků.

---

## 3. Datový tok zpracování klipu a tvorby avatara

```mermaid
flowchart LR
    V["Vstupní video (.mp4 / .mov)"] --> P["L2 sdk.perception\nextract_video_segment + masks/outline.npz (MASK_CACHE_VER=2)"]
    P --> A["*.arrays.npz + masks.npz\n(2D klouby, kamera, siluety)"]

    A --> INF["L3 sdk.nn.infer + refine_stages/\n(Gen3 STJointFitNet tok_u/tok_v + T-frame silhouette/eye seating)"]
    A --> ST["L3 sdk.fit.spacetime_stages/\n(časoprostorový LM + SDF + DIS tok)"]
    A --> BS["L3 sdk.fit.body_shape\n(uniformní škála / opt-in proporce)"]

    INF --> MC["L0 MotionClip/1\n(kanonická kostra human-rig.json)"]
    ST --> MC
    MC --> KMC["L3 motion_constraints + L4 hand_gestures\n(Kimodo waypointy/IK + 60fps gesta horní poloviny těla)"]
    MC --> PR["L4 sdk.runtime.preview_stages/\n(ithaca-preview/1 + render_panels + preview_mesh.bin + hair_mesh_bin)"]

    MC --> MET["L3 sdk.fit.metrics + L2 joint_effort\n(ithaca-motion-metrics/1 + Newton-Euler momenty/úsilí)"]
    MC --> TR["L3 sdk.nn.train\n(fyzikální warm-up + teacher)"]
    MC --> FH["L3 sdk.fit.head + L1 sdk.head\n(HeadBank/1, OpenXR68/ARKit52, hair_layer FTL-XPBD, C2 šev krku)"]
    MC --> BT["L3 sdk.fit.texture.body_bake_stages/ + delight.py\n(L1 SH odsvícení albeda + bump/normal mapy + lean ITHM v1)"]
    BS --> BT
    FH --> BT

    KMC --> PR
    BT --> PR
    BT --> GLB["L4 sdk.export.glb\n(2-primitive Body+Head avatar.glb, normalTexture, morph targets)"]
    PR --> UI["L5 C++ ui/ (avatar_one_ui_views + EmbeddedView) & web/ Studio (viewer3d)"]
```

---

## 4. Architektonické invarianty (vynucované automatickými testy)

1. **0 cyklických či zpětných importů mezi vrstvami (`test_no_backward_layer_imports`):** žádný modul v `L0..L4` (včetně `sdk/head_bridge`, `sdk/export` a `sdk/workflow` vůči `web`) nesmí importovat vyšší vrstvu ani zakázanou sousední doménu (`fit <-> nn`, `fit/head <-> fit/texture`, `head_bridge <-> fit/nn`, `perception <-> physics`, `body -> head`), zatímco jednosměrný `L1_head -> L1_body` (`rig_uv.py`) zachovává striktní DAG.
2. **0 monolitů v Pythonu (`<= 800` řádků, L5 `sdk/workflow` `<= 380`, `services/` & `web/` `<= 350`, tenké CLI adaptéry `<= 220`, testy `< 600`) i C++ UI (`<= 650` řádků):** `test_anti_monolith_line_limits` (`MONOLITH_LINE_ALLOWLIST = {}`), `test_cpp_ui_anti_monolith_line_limits` (`MAX_CPP_UI_FILE_LINES = 650`, 0 výjimek v `ui/src`, `ui/include`, `ui/tests`), `test_no_shim_imports_in_non_compat_tests_and_test_line_budget` a `test_workflow_services.py` vynucují kohezní modulární rozklad a nulový import `argparse` v `sdk/workflow/services/`.
3. **0 pevných externích cest mimo `sdk/core/paths.py` (`test_no_hardcoded_external_paths_outside_core_paths`):** žádný jiný modul nesmí v kódu obsahovat absolutní uživatelské cesty ani názvy starších sesterských pracovních složek.
4. **0 přímých přístupů k `.offset[0]` mimo `sdk/body/kin.py` (`test_p2_no_raw_offset0_outside_kin_py`):** převod mezi pozicí pánve a počátkem kořene kostry probíhá výhradně přes `Kin.pelvis_to_root` a `Kin.root_to_pelvis` (shoda `Kin` vs `Mesh.k` `<= 0.1 mm` v `test_p1_kin_and_mesh_skeleton_match_within_0_1_mm`).
5. **1:1 bitová shoda Python a C++ `pipeline_hash` (`test_avatar_one_ui`, `test_avatar_one_ui_extra` + `compute_pipeline_fingerprint`):** 64bit FNV-1a otisk počítaný v Pythonu (`sdk/runtime/preview_stages/assets_hash.py`) i v C++ (`ui/src/pipeline_hash.cpp`) vrací identický 16znakový hex řetězec přes:
   - **10 skutečných implementačních souborů modelů a fází pipeline:** `sdk/nn/infer.py`, `sdk/nn/model.py`, `sdk/nn/model_sttr.py`, `sdk/nn/refine_stages/segment.py`, `sdk/nn/refine_stages/silhouette.py`, `sdk/nn/refine_stages/head_eye_seating.py`, `sdk/perception/masks.py`, `sdk/physics/contour_slices.py`, `sdk/runtime/preview_stages/exporter.py`, `sdk/runtime/preview_stages/render_2d3d.py`,
   - aktivní šablonu kostry (`AVATAR_ONE_SKELETON` -> `human-rig.json` / `human-ragdoll.json`),
   - aktivní tělový rig (`AVATAR_ONE_BODY` / `AVATAR_ONE_BODY_RIG` / `AVATAR_ONE_BASE_RIG`, 64KB head+tail chunking s prefixem jména souboru),
   - aktivní váhy neuronové sítě (`AVATAR_ONE_FITNET_CKPT`, s fallbackem na `data/derived/editor/fitnet_teacher.pt`, 64KB head+tail chunking),
   - příznak neuniformního tvaru těla (`AVATAR_ONE_NONUNIFORM_SHAPE=1|true|yes|on` -> `nonuniform=1`).
6. **0 interních importů legacy re-export shimů, výchozí uniformní škála a 0 SDL3/OpenGL symbolů v `avatar_one_ui_views`:** produkční moduly v `python/src/avatar_one/` neimportují žádný modul z `LEGACY_SHIM_MODULES`, mesh avatara podléhá ve všech fázích (`infer-nn`, `fit-body`, `bake-body`, `export-glb`, `motion-metrics`) výhradně celkové uniformní škále a kloubové póze (bez `AVATAR_ONE_NONUNIFORM_SHAPE=1`), a C++ vrstva pohledů `avatar_one_ui_views` se čistě hostuje v offscreen Metal/D3D11 `EmbeddedView` (`test_avatar_one_embedded`).
