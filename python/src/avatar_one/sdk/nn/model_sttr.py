"""Generace 3 (`sttr`) FitNet: Spatial Joint Transformer + CoordConv ResCNN + TwoScale BiGRU + 2-step IEF (`STJointFitNet`)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from avatar_one.sdk.body.constants import BODY, BONES

KP_PARENT: tuple[int, ...] = (
    6, 0, 0, 1, 2, 6, 6, 6, 6, 7, 8, 9, 10, 11, 12,
    6, 6, 15, 16, 17, 18, 19, 20, 19, 20,
)
LIVE_IMG_CH: tuple[int, ...] = (0, 2, 3)  # 0=obrys, 2=tok_u, 3=tok_v
IMG_WEIGHT_DEFAULT: float = 2.0 / 3.0


class CoordConv2d(nn.Conv2d):
    """Conv2d s 2 přidanými souřadnicovými kanály (x, y ∈ [-1, 1]) pro rozlišení L/P polohy v obraze."""

    def __init__(self, ci: int, co: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__(ci + 2, co, kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_b, _, h, w = x.shape
        yy = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(n_b, 1, h, w)
        xx = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(n_b, 1, h, w)
        return super().forward(torch.cat([x, xx, yy], dim=1))


class ResBlock(nn.Module):
    """Reziduální konvoluční blok (stride=1) inicializovaný v kroku 0 jako přesná identita."""

    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(4, c), nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(4, c),
        )
        nn.init.zeros_(self.net[4].weight)
        nn.init.zeros_(self.net[4].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class HypHead(nn.Module):
    """2-vrstvá reziduální pózová hlava (kompatibilní s checkpointy `res_hyp=True`)."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.base = nn.Linear(d_in, d_out)
        self.mlp = nn.Sequential(nn.Linear(d_in, d_in), nn.LayerNorm(d_in), nn.SiLU(), nn.Linear(d_in, d_out))
        nn.init.zeros_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.base(h) + self.mlp(h)


def conv_block(ci: int, co: int, coord: bool = False) -> nn.Sequential:
    c_layer = CoordConv2d(ci, co, 3, stride=2, padding=1) if coord else nn.Conv2d(ci, co, 3, stride=2, padding=1)
    return nn.Sequential(c_layer, nn.GroupNorm(4, co), nn.SiLU())


def build_sttr_model(
    *,
    img: str = "cnn",
    n_dof: int = 40,
    n_kp: int = 25,
    n_cam: int = 16,
    contact: bool = True,
    img_weight: float = IMG_WEIGHT_DEFAULT,
    d_kp: int = 128,
    d_cam: int = 32,
    d_sh: int = 32,
    d_core: int = 192,
    d_vec_img: int = 128,
    n_order_pairs: int = 6,
    n_cam_out: int = 6,
    n_surf: int = 64,
    n_contact: int = 4,
    shape_in_len: int = 21,
) -> nn.Module:
    """Sestaví Generaci 3 `STJointFitNet` (`sttr-cnn` / `sttr-vec`, kompatibilní s `m7_gen3*` / `m9_gen3*`)."""
    d_hyp = n_dof + 6 + 1 + 2 + 1

    class _ShapeHead(nn.Module):
        def __init__(self, n: int):
            super().__init__()
            self.att = nn.Linear(2 * d_core, 1)
            self.mlp = nn.Sequential(nn.Linear(2 * d_core, 96), nn.SiLU(), nn.Linear(96, 2 * n))

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            a = torch.softmax(self.att(h), 1)
            return self.mlp((a * h).sum(1))

    class _TwoScale(nn.Module):
        STRIDE = 4

        def __init__(self, d: int):
            super().__init__()
            self.fine = nn.GRU(d, d_core, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
            self.coarse = nn.GRU(d, d_core // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.fuse = nn.Sequential(nn.Linear(2 * d_core + d_core, 2 * d_core), nn.SiLU())

        def forward(self, x: torch.Tensor):
            b_sz, t_len, d_in = x.shape
            s = self.STRIDE
            pad = (-t_len) % s
            xp = torch.cat([x, x[:, -1:].expand(b_sz, pad, d_in)], 1) if pad else x
            xc = xp.view(b_sz, (t_len + pad) // s, s, d_in).mean(2)
            hc, _ = self.coarse(xc)
            hc = F.interpolate(hc.transpose(1, 2), size=t_len, mode="linear", align_corners=False).transpose(1, 2)
            hf, _ = self.fine(x)
            return self.fuse(torch.cat([hf, hc], -1)), None

    class STJointFitNet(nn.Module):
        def __init__(self, d_j: int = 128, n_layers: int = 2, n_heads: int = 4):
            super().__init__()
            self.variant = {"core": "sttr", "img": img}
            self.adaptive_pool = True
            self.d_img = 64
            self.pool_sz = 4
            self.res_cnn = True
            self.wide_cnn = False
            self.coord_conv = True
            self.d_frame = 384
            self.d_j = d_j
            self.k_hyp = 1
            self.img_weight = float(img_weight) if img == "cnn" else 1.0
            self.register_buffer("kp_parent", torch.tensor(KP_PARENT[:n_kp], dtype=torch.long))
            self.register_buffer("live_ch", torch.tensor(LIVE_IMG_CH, dtype=torch.long))
            self.joint_in = nn.Sequential(nn.Linear(15, d_j), nn.SiLU(), nn.Linear(d_j, d_j))
            self.joint_emb = nn.Parameter(torch.randn(1, 1, n_kp, d_j) * 0.05)
            self.cam = nn.Sequential(nn.Linear(n_cam, d_cam), nn.SiLU())
            self.shape_in = nn.Sequential(nn.Linear(shape_in_len, d_sh), nn.SiLU())
            if img == "cnn":
                self.img_feat = nn.Sequential(
                    conv_block(len(LIVE_IMG_CH), 32, coord=True), ResBlock(32),
                    conv_block(32, 64), ResBlock(64),
                    nn.Sequential(nn.Conv2d(64, 64, 3, stride=1, padding=1), nn.GroupNorm(4, 64), nn.SiLU()),
                    ResBlock(64),
                )
                self.roi_proj = nn.Sequential(nn.Linear(128, d_j), nn.SiLU(), nn.Linear(d_j, d_j))
            else:
                self.img_feat = nn.Sequential(nn.Linear(d_vec_img, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
                self.roi_proj = None
            self.spatial_blocks = nn.ModuleList()
            for _ in range(n_layers):
                s_lay = nn.TransformerEncoderLayer(d_j, n_heads, 2 * d_j, dropout=0.05, batch_first=True, norm_first=True)
                s_lay.self_attn.dropout = 0.0
                self.spatial_blocks.append(s_lay)
            self.norm_out = nn.LayerNorm(d_j)
            self.j_read = nn.Linear(d_j, 16)
            nn.init.normal_(self.j_read.weight, std=0.01)
            nn.init.zeros_(self.j_read.bias)
            self.kp_skip = nn.Sequential(nn.Linear(n_kp * 5, d_kp), nn.SiLU(), nn.Linear(d_kp, d_kp), nn.SiLU())
            d_in_core = n_kp * 16 + d_kp + d_cam + d_sh + 64
            self.frame_proj = nn.Sequential(nn.Linear(d_in_core, 384), nn.LayerNorm(384), nn.SiLU())
            self.temporal = _TwoScale(384)
            self.hyp0 = nn.Linear(2 * d_core, d_hyp)
            self.hyp_ief = nn.Sequential(
                nn.Linear(2 * d_core + d_hyp + n_dof, 256), nn.LayerNorm(256), nn.SiLU(),
                nn.Linear(256, d_hyp),
            )
            nn.init.zeros_(self.hyp_ief[3].weight)
            nn.init.zeros_(self.hyp_ief[3].bias)
            self.order = nn.Linear(2 * d_core, n_order_pairs)
            self.camfix = nn.Sequential(nn.Linear(2 * d_core, 64), nn.SiLU(), nn.Linear(64, n_cam_out))
            self.bones = _ShapeHead(len(BONES))
            self.body = _ShapeHead(len(BODY))
            self.surf = _ShapeHead(n_surf)
            self.contact = nn.Linear(2 * d_core, n_contact) if contact else None
            self.trans = nn.Parameter(torch.tensor([1.0, 2.0]))

        def _joint_features(self, kp: torch.Tensor):
            b_sz, t_len = kp.shape[:2]
            kj = kp.view(b_sz, t_len, n_kp, 5)
            rays, conf, flow = kj[..., :2], kj[..., 2:3], kj[..., 3:5]
            r_par = rays[:, :, self.kp_parent]
            c_par = conf[:, :, self.kp_parent]
            both = ((conf > 0.05) & (c_par > 0.05)).float()
            d_par = (rays - r_par) * both
            blen = d_par.norm(dim=-1, keepdim=True)
            mid_hip = 0.5 * (rays[:, :, 15:16] + rays[:, :, 16:17])
            torso_h = (rays[:, :, 6:7] - mid_hip).norm(dim=-1, keepdim=True).clamp(min=0.05)
            foreshort = (blen / torso_h).clamp(0.0, 4.0)
            d_pel = (rays - mid_hip) * (conf > 0.05).float()
            vel = torch.zeros_like(rays)
            acc = torch.zeros_like(rays)
            if t_len >= 2:
                vel[:, 1:-1] = 0.5 * (rays[:, 2:] - rays[:, :-2])
                vel[:, 0] = rays[:, 1] - rays[:, 0]
                vel[:, -1] = rays[:, -1] - rays[:, -2]
            if t_len >= 3:
                acc[:, 1:-1] = rays[:, 2:] - 2.0 * rays[:, 1:-1] + rays[:, :-2]
            vel = (vel * 10.0).clamp(-5.0, 5.0) * (conf > 0.05).float()
            acc = (acc * 10.0).clamp(-5.0, 5.0) * (conf > 0.05).float()
            return torch.cat([rays, conf, flow, d_par, blen, foreshort, d_pel, vel, acc], dim=-1), rays, conf

        def _crop_grid(self, rays: torch.Tensor, conf: torch.Tensor) -> torch.Tensor:
            valid = conf[..., 0] > 0.05
            big = torch.full_like(rays, 1e4)
            r_min = torch.where(valid[..., None], rays, big).amin(dim=2)
            r_max = torch.where(valid[..., None], rays, -big).amax(dim=2)
            has_v = valid.any(dim=2)
            r_min = torch.where(has_v[..., None], r_min, torch.zeros_like(r_min))
            r_max = torch.where(has_v[..., None], r_max, torch.ones_like(r_max))
            ctr = 0.5 * (r_min + r_max)
            side = (r_max - r_min).amax(dim=-1, keepdim=True).clamp(min=0.05) * 1.30
            return ((rays - ctr[:, :, None]) / (0.5 * side[:, :, None])).clamp(-1.1, 1.1)

        def forward(self, kp: torch.Tensor, im: torch.Tensor, cam: torch.Tensor, shape: torch.Tensor) -> dict:
            b_sz, t_len = kp.shape[:2]
            if cam.shape[-1] != n_cam:
                cam = cam[..., :n_cam] if cam.shape[-1] > n_cam else torch.cat(
                    [cam, cam.new_zeros(*cam.shape[:-1], n_cam - cam.shape[-1])], -1)
            j_feat, rays, conf = self._joint_features(kp)
            x = self.joint_in(j_feat) + self.joint_emb
            fc = self.cam(cam)
            fsh = self.shape_in(shape)[:, None].expand(b_sz, t_len, -1)
            if img == "cnn" and im.dim() == 5 and self.roi_proj is not None:
                im_live = im.index_select(2, self.live_ch) if im.shape[2] >= 4 else im[:, :, :3]
                im_pres = (im_live.abs().amax(dim=(2, 3, 4)) > 1e-5).float()
                x_im = im_live.flatten(0, 1)
                if x_im.shape[-1] > 128 or x_im.shape[-2] > 128:
                    x_im = F.avg_pool2d(x_im, 2)
                fmap = self.img_feat(x_im)
                g_j = self._crop_grid(rays, conf)
                g_m = 0.5 * (g_j + g_j[:, :, self.kp_parent])
                fj = F.grid_sample(
                    fmap, g_j.reshape(b_sz * t_len, n_kp, 1, 2), mode="bilinear", padding_mode="zeros", align_corners=False,
                ).squeeze(-1).transpose(1, 2)
                fm = F.grid_sample(
                    fmap, g_m.reshape(b_sz * t_len, n_kp, 1, 2), mode="bilinear", padding_mode="zeros", align_corners=False,
                ).squeeze(-1).transpose(1, 2)
                roi = self.roi_proj(torch.cat([fj, fm], dim=-1)).view(b_sz, t_len, n_kp, self.d_j)
                x = x + roi * (im_pres[:, :, None, None] * self.img_weight)
                f_glob = fmap.mean(dim=(2, 3)).view(b_sz, t_len, 64) * (im_pres[:, :, None] * self.img_weight)
            else:
                f_glob = self.img_feat(im) * self.img_weight
            xs = x.reshape(b_sz * t_len, n_kp, self.d_j)
            for s_lay in self.spatial_blocks:
                xs = s_lay(xs)
            x = self.norm_out(xs).view(b_sz, t_len, n_kp, self.d_j)
            j_flat = self.j_read(x).reshape(b_sz, t_len, n_kp * 16)
            h_in = self.frame_proj(torch.cat([j_flat, self.kp_skip(kp), fc, fsh, f_glob], dim=-1))
            h_pose, _ = self.temporal(h_in)
            h0 = self.hyp0(h_pose)
            q0 = h0[..., :n_dof]
            dq0 = torch.zeros_like(q0)
            if t_len >= 2:
                dq0[:, 1:-1] = 0.5 * (q0[:, 2:] - q0[:, :-2])
                dq0[:, 0] = q0[:, 1] - q0[:, 0]
                dq0[:, -1] = q0[:, -1] - q0[:, -2]
            h1 = h0 + self.hyp_ief(torch.cat([h_pose, h0, dq0], dim=-1))
            return {
                "hyp": h1.unsqueeze(2),
                "order": self.order(h_pose).unsqueeze(2),
                "camfix": self.camfix(h_pose.mean(1)),
                "bones": self.bones(h_pose),
                "body": self.body(h_pose),
                "surf": self.surf(h_pose),
                **({"contact": self.contact(h_pose)} if self.contact is not None else {}),
            }

    return STJointFitNet()


def build_cnn_mask_crops(
    frames: np.ndarray,
    rays: np.ndarray,
    w_c: np.ndarray,
    f_nn: np.ndarray,
    cx_t: np.ndarray,
    cy_t: np.ndarray,
    masks: dict[int, np.ndarray] | None,
    mask_scale: float,
    crop_hw: tuple[int, int] = (128, 128),
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sestaví `(1, T, 5, Hc, Wc)` výřez postavy z kešovaných siluet zarovnaný s `_crop_grid` (Ch 0 = obrys)."""
    t_len = len(frames)
    hc, wc = int(crop_hw[0]), int(crop_hw[1])
    out = torch.zeros(1, t_len, 5, hc, wc, dtype=torch.float32, device=device)
    if not masks:
        return out
    gy, gx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, hc, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, wc, dtype=torch.float32),
        indexing="ij",
    )
    sc = max(float(mask_scale), 1e-4)
    for ti in range(t_len):
        m = masks.get(int(frames[ti]))
        if m is None:
            continue
        valid = w_c[ti] > 0.05
        if not np.any(valid):
            continue
        r_v = rays[ti, valid]
        ctr = 0.5 * (r_v.min(axis=0) + r_v.max(axis=0))
        side = max(float(np.max(r_v.max(axis=0) - r_v.min(axis=0))), 0.05) * 1.30
        rx = float(ctr[0]) + gx * (0.5 * side)
        ry = float(ctr[1]) + gy * (0.5 * side)
        um = (rx * float(f_nn[ti]) + float(cx_t[ti])) * sc
        vm = (ry * float(f_nn[ti]) + float(cy_t[ti])) * sc
        hm, wm = m.shape[:2]
        if hm < 2 or wm < 2:
            continue
        grid = torch.stack([(um / (wm - 1.0)) * 2.0 - 1.0, (vm / (hm - 1.0)) * 2.0 - 1.0], dim=-1)[None]
        m_t = torch.as_tensor(np.asarray(m > 0, dtype=np.float32))[None, None]
        samp = F.grid_sample(m_t, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
        out[0, ti, 0] = samp.to(device=device)
    return out
