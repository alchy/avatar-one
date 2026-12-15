"""fit-net – neurální model návrhu 3D pózy a tvaru pro `avatar-one` SDK.

Čistý přenos jádra z `ithaca-avatar4` bez vazeb na cesty nebo webové rozhraní:
  - `build_model(core, img, ...)`: obousměrná GRU / Transformer / TwoScale + K=4 hypotéz + kontakt + tvar
  - `load_checkpoint(ck, device)`: načtení vah (kompatibilní s checkpointy m1*/m2* z ithaca-avatar4)
  - `unpack(hyp)`: převod výstupu hypotézy na `(q, R, logz, ray, conf_logit)`
  - `viterbi(...)`: výběr spojité cesty přes K hypotéz s plynulostí natočení celého těla `w_r` (výchozí 2,0)
  - `fuse_shape(estimates)`: vážené spojení odhadů tvaru přes úseky
"""

from __future__ import annotations

import math

import numpy as np

N_DOF = 40
N_KP = 25
K_HYP = 4
CROP = (128, 64)
IMG_CH = ("obrys", "kůže", "tok u", "tok v", "hranice zákrytu")
N_RAY = 32
N_SEC = 16
D_VEC_IMG = N_RAY + 2 * N_RAY + 2 * N_SEC  # 128
ORDER_PAIRS = (
    ("noha_l", "noha_p"), ("paže_l", "trup"), ("paže_p", "trup"),
    ("paže_l", "paže_p"), ("ruka_l", "stehna"), ("ruka_p", "stehna"),
)
CAM_IN = (
    "f/výška obrazu (log)", "σ ohniska (log)", "zdroj ohniska (odhad/předpoklad)",
    "výška kamery / výška postavy", "sklon", "náklon",
    "pohyb kamery: static", "pan", "handheld", "moving",
    "reziduum stabilizace (px/výška)", "poměr stran obrazu",
    "zoom vůči snímku 0 (log)", "posun obrazu x / výška",
    "posun obrazu y / výška", "rotace obrazu vůči snímku 0",
)
BONES = (
    "pánev (šířka kyčlí)", "bederní páteř", "hrudní páteř", "krk", "hlava",
    "klíční kost (šířka ramen)", "nadloktí", "předloktí", "ruka", "stehno", "holeň", "chodidlo",
)
BONE_SEG = (
    "pelvis", "spine_lower", "spine_upper", "neck", "head", "clavicle",
    "upperarm", "forearm", "hand", "thigh", "shank", "foot",
)
BODY = ("boky", "pas", "hrudník", "krk", "hlava", "nadloktí", "předloktí", "stehno", "lýtko")
BODY_SEG = (
    ("pelvis",), ("spine_lower",), ("spine_upper",), ("neck",), ("head",),
    ("upperarm",), ("forearm",), ("thigh",), ("shank",),
)
SURF_LEVELS = (("hrubá: postava", 16), ("střední: svaly, prsa, hýždě", 24), ("jemná: obličej, prsty", 24))
N_SURF = sum(n for _, n in SURF_LEVELS)  # 64
SHAPE_IN = BONES + BODY
CAM_OUT = ("Δ log f", "Δ sklon", "Δ výška kamery", "log σ f", "log σ sklon", "log σ výška")
D_KP, D_IMG, D_CAM, D_SH, D_FRAME, D_CORE = 128, 128, 32, 32, 256, 192
D_HYP = N_DOF + 6 + 1 + 2 + 1
DEFAULT = {"core": "gru", "img": "vec"}
# Pořadí výstupu hlavy kontaktu v checkpointu (m1c/m2*): [heel_l, heel_r, toe_l, toe_r]
# Kanonické pořadí avatar-one (`contact_pts`): [heel_l, toe_l, heel_r, toe_r] -> permutace [0, 2, 1, 3]
CONTACT_MODEL = ("heel_l", "heel_r", "toe_l", "toe_r")
CONTACT_TO_CANONICAL = (0, 2, 1, 3)

VITERBI_WR = 2.0  # výchozí váha plynulosti natočení celého těla (rad²)


def build_model(core: str | None = None, img: str | None = None, n_dof: int = N_DOF, n_kp: int = N_KP,
                k: int = K_HYP, n_cam: int | None = None, contact: bool = True):
    """Sestaví FitNet (`core`: gru | tr | gru2, `img`: vec | cnn)."""
    import torch
    from torch import nn

    n_cam = len(CAM_IN) if n_cam is None else n_cam
    core = core or DEFAULT["core"]
    img = img or DEFAULT["img"]

    def conv(ci, co):
        return nn.Sequential(nn.Conv2d(ci, co, 3, stride=2, padding=1), nn.GroupNorm(4, co), nn.SiLU())

    class Transformer(nn.Module):
        def __init__(self, d_in, d=D_CORE, layers=3, heads=4):
            super().__init__()
            self.inp = nn.Linear(d_in, d)
            lay = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            lay.self_attn.dropout = 0.0
            self.enc = nn.TransformerEncoder(lay, layers, enable_nested_tensor=False)
            self.out = nn.Linear(d, 2 * d)
            self.d = d

        def forward(self, x):
            T = x.shape[1]
            pos = torch.arange(T, device=x.device, dtype=x.dtype)[:, None]
            div = torch.exp(torch.arange(0, self.d, 2, device=x.device, dtype=x.dtype) * (-math.log(1e4) / self.d))
            pe = torch.zeros(T, self.d, device=x.device, dtype=x.dtype)
            pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
            return self.out(self.enc(self.inp(x) + pe)), None

    class ShapeHead(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.att = nn.Linear(2 * D_CORE, 1)
            self.mlp = nn.Sequential(nn.Linear(2 * D_CORE, 96), nn.SiLU(), nn.Linear(96, 2 * n))

        def forward(self, h):
            a = torch.softmax(self.att(h), 1)
            return self.mlp((a * h).sum(1))

    class TwoScale(nn.Module):
        STRIDE = 4

        def __init__(self, d):
            super().__init__()
            self.fine = nn.GRU(d, D_CORE, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
            self.coarse = nn.GRU(d, D_CORE // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.fuse = nn.Sequential(nn.Linear(2 * D_CORE + D_CORE, 2 * D_CORE), nn.SiLU())

        def forward(self, x):
            B, T, D = x.shape
            S = self.STRIDE
            pad = (-T) % S
            xp = torch.cat([x, x[:, -1:].expand(B, pad, D)], 1) if pad else x
            xc = xp.view(B, (T + pad) // S, S, D).mean(2)
            hc, _ = self.coarse(xc)
            hc = hc.repeat_interleave(S, 1)[:, :T]
            hf, _ = self.fine(x)
            return self.fuse(torch.cat([hf, hc], -1)), None

    class FitNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.variant = {"core": core, "img": img}
            self.kp = nn.Sequential(nn.Linear(n_kp * 5, D_KP), nn.SiLU(), nn.Linear(D_KP, D_KP), nn.SiLU())
            if img == "cnn":
                self.img = nn.Sequential(
                    conv(len(IMG_CH), 16), conv(16, 32), conv(32, 64), conv(64, 96),
                    nn.Flatten(), nn.Linear(96 * 8 * 4, D_IMG), nn.SiLU(),
                )
            else:
                self.img = nn.Sequential(nn.Linear(D_VEC_IMG, D_IMG), nn.SiLU(), nn.Linear(D_IMG, D_IMG), nn.SiLU())
            self.cam = nn.Sequential(nn.Linear(n_cam, D_CAM), nn.SiLU())
            self.shape_in = nn.Sequential(nn.Linear(len(SHAPE_IN), D_SH), nn.SiLU())
            self.frame = nn.Sequential(nn.Linear(D_KP + D_IMG + D_CAM + D_SH, D_FRAME), nn.LayerNorm(D_FRAME), nn.SiLU())
            if core == "tr":
                self.core = Transformer(D_FRAME)
            elif core == "gru2":
                self.core = TwoScale(D_FRAME)
            else:
                self.core = nn.GRU(D_FRAME, D_CORE, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
            self.hyp = nn.Linear(2 * D_CORE, k * D_HYP)
            self.order = nn.Linear(2 * D_CORE, k * len(ORDER_PAIRS))
            self.camfix = nn.Sequential(nn.Linear(2 * D_CORE, 64), nn.SiLU(), nn.Linear(64, len(CAM_OUT)))
            self.bones = ShapeHead(len(BONES))
            self.body = ShapeHead(len(BODY))
            self.surf = ShapeHead(N_SURF)
            self.contact = nn.Linear(2 * D_CORE, len(CONTACT_MODEL)) if contact else None
            self.trans = nn.Parameter(torch.tensor([1.0, 2.0]))

        def forward(self, kp, im, cam, shape):
            B, T = kp.shape[:2]
            if cam.shape[-1] != n_cam:
                cam = cam[..., :n_cam] if cam.shape[-1] > n_cam else torch.cat(
                    [cam, cam.new_zeros(*cam.shape[:-1], n_cam - cam.shape[-1])], -1)
            sh = self.shape_in(shape)[:, None].expand(B, T, -1)
            fi = self.img(im.flatten(0, 1)).view(B, T, -1) if im.dim() == 5 else self.img(im)
            h, _ = self.core(self.frame(torch.cat([self.kp(kp), fi, self.cam(cam), sh], -1)))
            return {
                "hyp": self.hyp(h).view(B, T, k, D_HYP),
                "order": self.order(h).view(B, T, k, len(ORDER_PAIRS)),
                "camfix": self.camfix(h.mean(1)),
                "bones": self.bones(h),
                "body": self.body(h),
                "surf": self.surf(h),
                **({"contact": self.contact(h)} if self.contact is not None else {}),
            }

    return FitNet()


def load_checkpoint(ck: dict, device="cpu"):
    """Načte FitNet z checkpointu (dict z torch.load)."""
    core, img = ck["variant"].split("-")
    st = ck["state"]
    has_c = any(x.startswith("contact.") for x in st)
    m = build_model(core, img, n_cam=st["cam.0.weight"].shape[1], contact=has_c)
    m.load_state_dict(st)
    return m.to(device)


def unpack(hyp):
    """hyp (B,T,K,50) → (q, R (…,3,3), logz, ray, conf_logit)."""
    import torch
    from avatar_one.sdk.nn.kin import rot6d_to_R

    rot0 = torch.tensor([1.0, 0.0, 0.0, 0.0, -1.0, 0.0], device=hyp.device, dtype=hyp.dtype)
    q = hyp[..., :N_DOF]
    r6 = hyp[..., N_DOF:N_DOF + 6] + rot0
    logz = hyp[..., N_DOF + 6] + 1.5
    ray = hyp[..., N_DOF + 7:N_DOF + 9]
    return q, rot6d_to_R(r6), logz, ray, hyp[..., -1]


def fuse_shape(estimates) -> tuple[np.ndarray, np.ndarray]:
    """Vážené spojení odhadů tvaru přes úseky [(Δ, log σ), …] přesností 1/σ²."""
    m = np.array([e[0] for e in estimates], float)
    w = np.exp(-2 * np.array([e[1] for e in estimates], float))
    return (w * m).sum(0) / w.sum(0), 1 / np.sqrt(w.sum(0))


def viterbi(cost_emit, q_hyp, order_hyp, w_q: float = 1.0, w_o: float = 2.0,
            R_hyp=None, w_r: float | None = None) -> np.ndarray:
    """Výběr spojité cesty přes K hypotéz s plynulostí úhlů, pořadí a natočení celého těla."""
    w_r = VITERBI_WR if w_r is None else w_r
    T, K = cost_emit.shape
    acc = cost_emit[0].copy()
    back = np.zeros((T, K), int)
    for t in range(1, T):
        dq = ((q_hyp[t][None, :, :] - q_hyp[t - 1][:, None, :]) ** 2).sum(-1)
        do = (order_hyp[t][None] != order_hyp[t - 1][:, None]).sum(-1)
        tot = acc[:, None] + w_q * dq + w_o * do
        if R_hyp is not None and w_r > 0:
            tr = np.einsum("aij,bij->ab", R_hyp[t - 1], R_hyp[t])
            tot = tot + w_r * np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)) ** 2
        back[t] = tot.argmin(0)
        acc = tot.min(0) + cost_emit[t]
    path = [int(acc.argmin())]
    for t in range(T - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return np.array(path[::-1])
