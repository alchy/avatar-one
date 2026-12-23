"""Šablona druhu – kinematický strom, klouby, DOF, ROM, kapsle a klíčové body (ADR 0009).

Druh je data, ne kód. Šablona je JSON (`templates/species/*.json`), délky jsou v násobcích
výšky postavy (`H`), úhly ROM ve stupních. Segment se stranou (`"side": "l"`) se automaticky
zrcadlí na pravou stranu: jméno dostane příponu `_l` / `_r`, posuny se zrcadlí jako body,
osy DOF jako pseudovektory (frame.mirror_axis), takže kladný směr DOF znamená vlevo i vpravo totéž.

    {
      "id": "human-ragdoll", "version": 1, "id_namespace": "ta2", "default_height": 1.70,
      "segments": [
        {"name": "pelvis", "parent": null, "offset": [0, 0.53, 0]},
        {"name": "thigh", "side": "l", "parent": "pelvis", "offset": [0.05, 0, 0],
         "joint": {"name": "hip", "dofs": [{"name": "flexion", "axis": [-1, 0, 0], "range": [-20, 120]}]},
         "capsule": {"a": [0, 0, 0], "b": [0, -0.245, 0], "r": 0.045}}
      ],
      "keypoints": {"knee": {"segment": "shank", "side": "l", "offset": [0, 0, 0]}},
      "regions": {"hand": {"segment": "hand", "side": "l", "center": [0, -0.054, 0], "radius": 0.08,
                           "detector": "rtmpose-hand21"}}
    }

Oblasti (ADR 0013) jsou nepovinné: okno pro detail (ruka, chodidlo, hlava) kolem středu v rámu segmentu.

Kořen (segment bez rodiče) má šest volných DOF (poloha + orientace); řeší je kinematics.Pose.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np

from .frame import LEFT, SIDES, mirror_axis, mirror_point


class TemplateError(ValueError):
    pass


@dataclass(frozen=True)
class Dof:
    name: str  # plné jméno: "<kloub>_<dof>[_l|_r]", např. "hip_flexion_l"
    axis: np.ndarray  # jednotková osa v rámu rodiče (v anatomické poloze = osy světa)
    lo: float  # rad
    hi: float  # rad


@dataclass(frozen=True)
class Segment:
    name: str
    parent: int  # -1 = kořen
    offset: np.ndarray  # poloha kloubu v rámu rodiče, v násobcích H
    joint: str
    dofs: tuple[int, ...]  # indexy do Template.dofs
    capsule: tuple[np.ndarray, np.ndarray, float] | None  # a, b (rám segmentu), poloměr; v násobcích H
    mass_frac: float = 0.0  # podíl hmotnosti těla (vrstva 2, fyzika ADR 0012)
    com_frac: float = 0.5  # těžiště jako podíl délky kapsle od a k b
    # konturový tvar (ADR 0015): poloměry řezů od a k b do šířky (rx) a hloubky (rz), v násobcích H
    profile: tuple[np.ndarray, np.ndarray] | None = None
    # další tělesa segmentu (anatomie: hrudní koš z více kapslí, lopatka u klíční kosti): ((a, b, r), …)
    extra: tuple = ()
    capsule_collides: bool = True  # False: hlavní kapsle je jen osa (profil, těžiště), kolize nesou `extra`


@dataclass(frozen=True)
class Keypoint:
    name: str
    segment: int
    offset: np.ndarray  # v rámu segmentu, v násobcích H


@dataclass(frozen=True)
class Region:
    """Oblast těla pro detail (ADR 0013): okno kolem středu v rámu segmentu."""

    name: str
    segment: int
    center: np.ndarray  # v rámu segmentu, v násobcích H
    radius: float  # poloviční strana okna, v násobcích H
    detector: str | None = None  # detektor oblasti (např. "rtmpose-hand21"); None = jen pokrytí


@dataclass
class Template:
    id: str
    version: int
    id_namespace: str
    default_height: float
    default_mass: float
    segments: list[Segment]
    dofs: list[Dof]
    keypoints: list[Keypoint]
    detector_maps: dict[str, dict[str, str]] = field(default_factory=dict)
    regions: list[Region] = field(default_factory=list)
    sha8: str = ""

    # -- vyhledávání --
    def segment_index(self, name: str) -> int:
        for i, s in enumerate(self.segments):
            if s.name == name:
                return i
        raise KeyError(f"šablona '{self.id}' nemá segment '{name}'")

    def dof_index(self, name: str) -> int:
        for i, d in enumerate(self.dofs):
            if d.name == name:
                return i
        raise KeyError(f"šablona '{self.id}' nemá DOF '{name}'")

    def keypoint_index(self, name: str) -> int:
        for i, k in enumerate(self.keypoints):
            if k.name == name:
                return i
        raise KeyError(f"šablona '{self.id}' nemá klíčový bod '{name}'")

    @property
    def rom(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array([d.lo for d in self.dofs]), np.array([d.hi for d in self.dofs])


PROFILE_STATIONS = 7


def default_profiles(t: "Template", k: int = PROFILE_STATIONS) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Profily segmentů (ADR 0015): z šablony, jinak rovnoměrný podle poloměru kapsle (tvar se naučí z dat)."""
    out = {}
    for i, sg in enumerate(t.segments):
        if sg.capsule is None:
            continue
        if sg.profile is not None:
            out[i] = (sg.profile[0].copy(), sg.profile[1].copy())
        else:
            r = sg.capsule[2]
            out[i] = (np.full(k, r), np.full(k, r))
    return out


def _sided(name: str, side: str | None) -> str:
    return f"{name}_{side}" if side else name


def load_template(src: str | os.PathLike | dict) -> Template:
    """Načte a zvaliduje šablonu druhu (cesta k JSON nebo slovník)."""
    if not isinstance(src, dict):
        with open(src, encoding="utf-8") as f:
            src = json.load(f)
    d = src
    for k in ("id", "segments"):
        if k not in d:
            raise TemplateError(f"šablona: chybí klíč '{k}'")

    # 1) rozvinutí stran: segment se stranou -> _l a _r
    raw: list[tuple[dict, str | None]] = []
    for s in d["segments"]:
        side = s.get("side")
        if side is None:
            raw.append((s, None))
        elif side == LEFT:
            raw.extend((s, sd) for sd in SIDES)
        else:
            raise TemplateError(f"segment '{s['name']}': stranu zapisuj jako levou ('l'), pravá se zrcadlí")

    names = [_sided(s["name"], sd) for s, sd in raw]
    if len(set(names)) != len(names):
        raise TemplateError("šablona: opakované jméno segmentu")
    sided_base = {s["name"] for s, sd in raw if sd}

    segments: list[Segment] = []
    dofs: list[Dof] = []
    for s, sd in raw:
        name = _sided(s["name"], sd)
        par = s.get("parent")
        if par is None:
            parent = -1
        else:
            pname = _sided(par, sd) if par in sided_base else par
            if pname not in names[: len(segments)]:
                raise TemplateError(f"segment '{name}': rodič '{pname}' musí být definovaný dřív")
            parent = names.index(pname)
        mirror = sd is not None and sd != LEFT
        off = np.asarray(s.get("offset", [0, 0, 0]), dtype=float)
        if mirror:
            off = mirror_point(off)
        j = s.get("joint", {})
        jname = j.get("name", s["name"])
        idx = []
        for dof in j.get("dofs", []):
            ax = np.asarray(dof["axis"], dtype=float)
            if np.linalg.norm(ax) < 1e-9:
                raise TemplateError(f"{name}: nulová osa DOF '{dof['name']}'")
            ax = ax / np.linalg.norm(ax)
            if mirror:
                ax = mirror_axis(ax)
            lo, hi = np.deg2rad(dof["range"][0]), np.deg2rad(dof["range"][1])
            if not lo <= 0.0 <= hi:
                raise TemplateError(f"{name}: ROM DOF '{dof['name']}' musí obsahovat 0 (anatomickou polohu)")
            idx.append(len(dofs))
            dofs.append(Dof(_sided(f"{jname}_{dof['name']}", sd), ax, float(lo), float(hi)))
        cap = None
        if "capsule" in s:
            c = s["capsule"]
            a, b = np.asarray(c["a"], float), np.asarray(c["b"], float)
            if mirror:
                a, b = mirror_point(a), mirror_point(b)
            cap = (a, b, float(c["r"]))
        if parent == -1 and segments:
            raise TemplateError("šablona smí mít jen jeden kořen (první segment)")
        mf = float(s.get("mass_frac", 0.0))
        if mf < 0:
            raise TemplateError(f"{name}: záporná hmotnost")
        prof = None
        if "profile" in s:
            if cap is None:
                raise TemplateError(f"{name}: profil vyžaduje kapsli (osu segmentu)")
            rx = np.asarray(s["profile"]["rx"], float)
            rz = np.asarray(s["profile"].get("rz", rx), float)
            if rx.shape != rz.shape or len(rx) < 2 or (rx <= 0).any() or (rz <= 0).any():
                raise TemplateError(f"{name}: profil potřebuje ≥ 2 kladné poloměry, rx a rz stejně dlouhé")
            prof = (rx, rz)  # poloměry se zrcadlením nemění
        extra = []
        for c in s.get("capsules_extra", []):
            a, b = np.asarray(c["a"], float), np.asarray(c["b"], float)
            if mirror:
                a, b = mirror_point(a), mirror_point(b)
            extra.append((a, b, float(c["r"])))
        segments.append(Segment(name, parent, off, jname, tuple(idx), cap, mf, float(s.get("com_frac", 0.5)), prof,
                                tuple(extra), bool(s.get("capsule_collides", True))))
    if not segments or segments[0].parent != -1:
        raise TemplateError("prvním segmentem musí být kořen")

    keypoints: list[Keypoint] = []
    for kname, k in d.get("keypoints", {}).items():
        sides = SIDES if k.get("side") == LEFT else (None,)
        for sd in sides:
            seg_name = _sided(k["segment"], sd) if k["segment"] in sided_base else k["segment"]
            if seg_name not in names:
                raise TemplateError(f"klíčový bod '{kname}': neznámý segment '{seg_name}'")
            off = np.asarray(k.get("offset", [0, 0, 0]), float)
            if sd and sd != LEFT:
                off = mirror_point(off)
            keypoints.append(Keypoint(_sided(kname, sd), names.index(seg_name), off))

    regions: list[Region] = []
    for rname, r in d.get("regions", {}).items():
        sides = SIDES if r.get("side") == LEFT else (None,)
        for sd in sides:
            seg_name = _sided(r["segment"], sd) if r["segment"] in sided_base else r["segment"]
            if seg_name not in names:
                raise TemplateError(f"oblast '{rname}': neznámý segment '{seg_name}'")
            c = np.asarray(r.get("center", [0, 0, 0]), float)
            if sd and sd != LEFT:
                c = mirror_point(c)
            rad = float(r["radius"])
            if rad <= 0:
                raise TemplateError(f"oblast '{rname}': poloměr musí být kladný")
            regions.append(Region(_sided(rname, sd), names.index(seg_name), c, rad, r.get("detector")))

    total = sum(sg.mass_frac for sg in segments)
    if total > 0 and abs(total - 1.0) > 1e-3:
        raise TemplateError(f"součet podílů hmotnosti segmentů je {total:.4f}, má být 1")

    kp_names = {k.name for k in keypoints}
    maps = d.get("detector_maps", {})
    for det, m in maps.items():
        for ext, ours in m.items():
            if ours not in kp_names:
                raise TemplateError(f"mapa detektoru '{det}': '{ext}' -> neznámý bod '{ours}'")

    canon_json = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    sha8 = hashlib.sha256(canon_json.encode("utf-8")).hexdigest()[:8]

    return Template(
        id=d["id"],
        version=int(d.get("version", 1)),
        id_namespace=d.get("id_namespace", "x"),
        default_height=float(d.get("default_height", 1.0)),
        default_mass=float(d.get("default_mass", 0.0)),
        segments=segments,
        dofs=dofs,
        keypoints=keypoints,
        detector_maps=maps,
        regions=regions,
        sha8=sha8,
    )


def template_sha8(t: Template) -> str:
    """Vrátí deterministický 8-hex SHA-256 otisk kanonického JSONu šablony kostry."""
    if getattr(t, "sha8", ""):
        return str(t.sha8)
    canon_obj = {
        "id": t.id,
        "version": int(t.version),
        "default_height": round(float(t.default_height), 8),
        "segments": [
            {
                "name": s.name,
                "parent": int(s.parent),
                "offset": [round(float(x), 8) for x in s.offset],
                "dofs": list(s.dofs),
            }
            for s in t.segments
        ],
        "dofs": [
            {
                "name": df.name,
                "axis": [round(float(x), 8) for x in df.axis],
                "lo": round(float(df.lo), 8),
                "hi": round(float(df.hi), 8),
            }
            for df in t.dofs
        ],
        "keypoints": [
            {
                "name": k.name,
                "segment": int(k.segment),
                "offset": [round(float(x), 8) for x in k.offset],
            }
            for k in t.keypoints
        ],
    }
    raw = json.dumps(canon_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:8]


def with_proportions(t: Template, scales: dict[str, float]) -> Template:
    """Šablona s jinými proporcemi (vrstva 2): `scales` = {základní jméno segmentu: násobek délky}.

    Prodlouží osu segmentu (kapsle a profil zůstávají stejně tlusté), jeho klíčové body a polohy kloubů
    jeho dětí v jeho rámu. Strany se škálují stejně (jméno bez _l/_r). Výška H zůstává měřítkem šablony.
    """
    from dataclasses import replace

    def base(name: str) -> str:
        return name[:-2] if name[-2:] in ("_l", "_r") else name

    sf = [float(scales.get(base(s.name), 1.0)) for s in t.segments]
    segs = []
    for i, s in enumerate(t.segments):
        off = s.offset * (sf[s.parent] if s.parent >= 0 else 1.0)  # kloub v rámu rodiče
        cap = s.capsule
        if cap is not None:
            a, b, r = cap
            cap = (a * sf[i], b * sf[i], r)
        ext = tuple((a * sf[i], b * sf[i], r) for a, b, r in s.extra)
        segs.append(replace(s, offset=off, capsule=cap, extra=ext))
    kps = [replace(k, offset=k.offset * sf[k.segment]) for k in t.keypoints]
    return replace(t, segments=segs, keypoints=kps, sha8="")
