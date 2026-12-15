# Architektura `avatar-one` (ithaca-sdk/1.1)

Jednotný základ pro automatizovaný fit těla, pohybu, 3D hlavy, mimiky a textury z videí + budoucí nativní C++ GUI nad `ithaca-lib`.

## Sdílené konvence (platí pro všechny moduly bez výjimky)

- **Jednotky:** metry (`m`), radiány (`rad`), sekundy (`s`).
- **Souřadný systém (tělo i hlava 1:1 shodně):** pravotočivý rám `+X` anatomicky vlevo, `+Y` nahoru, `+Z` dopředu.
- **Kamera:** OpenCV pinhole (`+x` vpravo, `+y` dolů, `+z` dopředu), parametry `(fx, fy, cx, cy, R, t)`.
- **Šablona kostry:** `templates/species/human-ragdoll.json` (19 segmentů, 40 DOF, 25 klíčových bodů).
- **Kontakty chodidel:** `contact_pts` tvaru `(T, 4)` v pořadí `[heel_l, toe_l, heel_r, toe_r]`, `contact_feet` tvaru `(T, 2)` v pořadí `[L, R]`.
- **Rotace:** rotační vektor (3 prvky, `rad`).

## Struktura repozitáře a vlastnictví

| Složka | Vlastník | Obsah |
|---|---|---|
| `python/src/avatar_one/sdk/core/` | `avatar3` + `avatar-head` | `species`, `kinematics`, `camera`, `rotation`, `anatomy`, `collision`, `motion` (`MotionClip/1`), `head_bank` (`HeadBank/1`) |
| `python/src/avatar_one/sdk/fit/spacetime.py` | `avatar3` | Časoprostorový řešič pohybu (`spacetime/1`: analytický Jacobián FK, řídký pásový LM, SDF siluety, DIS tok, kontakty, stabilizace hlavy, PCA mocap prior, Viterbi) |
| `python/src/avatar_one/sdk/fit/head/` | `avatar-head` (+ pomoc `avatar3`/`avatar4`) | Čistý multi-view LM+SDF fit tvaru hlavy nad sdílenou kamerou a 6-DOF `head_pose(t)` + C2 banky (víčka 7288, obočí, 3D ústa s `a*` SDF) |
| `python/src/avatar_one/sdk/fit/texture/` | `avatar-head` | Přímé 4K UV pečení textury z multi-view videa nad sdíleným `head_pose(t)` + kamerou |
| `python/src/avatar_one/sdk/nn/` | `avatar4` | `model.py` (`FitNet`, `viterbi`), `kin.py`, `mesh.py`, `refine.py`, `infer.py -> MotionClip`, `train.py` (`--teacher`), ONNX runtime |
| `python/src/avatar_one/sdk/workflow/` | `avatar3` | `Stage`, `Review`, `Targets`, `Pipeline`, `ithaca-job-events/1`, CLI `python -m avatar_one.sdk.workflow` |
| `ui/` | `avatar-head` | Tenké C++ GUI nad `ithaca-lib` provolávající `avatar_one.sdk.workflow` |

## Datový tok jednoho workflow

```
video ─► detekce (kp2d_det) + masky + kamera (focal/stab)
           ├─► sdk.nn.infer (rychlý 0-jump warm-start -> MotionClip)
           │      │
           │      ▼
           └─► sdk.fit.spacetime (časoprostorový LM + SDF + tok + hlava -> čistý MotionClip/1 + 6-DOF head_pose(t))
                  ├─► sdk.nn.train (--teacher: učení M2 na čistých datech)
                  ├─► sdk.fit.head (multi-view LM+SDF tvar hlavy -> HeadBank/1)
                  ├─► sdk.fit.texture (přímé 4K UV pečení z videa)
                  └─► ui/ (ithaca-lib C++ GUI + RT přehrávač)
```
