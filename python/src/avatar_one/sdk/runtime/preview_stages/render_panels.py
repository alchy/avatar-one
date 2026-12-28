"""Pomocné panely náhledu: 32-řezový srovnávací obrys s vykreslením očí a fotorealistický DQS snímek."""

from __future__ import annotations

import numpy as np


def _render_contour_slice_panel(
    mask: np.ndarray, gt_mask: np.ndarray, H: int, W: int,
    f_num: int, solver: str, src_tag: str, iou_txt: str, err_txt: str,
    det_eyes: list[tuple[int, int]] | None = None,
    fit_eyes: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Vykreslí tříbarevný obrys (shoda / GT bez modelu / model mimo + pozice očí) + 32 vodorovných řezů."""
    import cv2

    al_full = np.zeros((H, W, 3), dtype=np.uint8)
    m_fit = mask > 0
    m_gt = gt_mask > 0
    al_full[m_gt & (~m_fit)] = (230, 120, 40)
    al_full[m_fit & (~m_gt)] = (40, 40, 230)
    al_full[m_fit & m_gt] = (110, 110, 110)
    if fit_eyes:
        if len(fit_eyes) == 2:
            cv2.line(al_full, fit_eyes[0], fit_eyes[1], (100, 235, 120), 1, lineType=cv2.LINE_AA)
        for pe in fit_eyes:
            if 0 <= pe[0] < W and 0 <= pe[1] < H:
                cv2.circle(al_full, pe, 4, (100, 235, 120), 1, lineType=cv2.LINE_AA)
    if det_eyes:
        for pd in det_eyes:
            if 0 <= pd[0] < W and 0 <= pd[1] < H:
                cv2.circle(al_full, pd, 3, (40, 230, 255), -1, lineType=cv2.LINE_AA)

    union_m = m_fit | m_gt
    ys_u, xs_u = np.where(union_m)
    if len(ys_u) >= 20:
        y0 = max(0, int(ys_u.min()) - int(0.08 * H))
        y1 = min(H, int(ys_u.max()) + int(0.08 * H))
        bh = max(32, y1 - y0)
        cx_u = 0.5 * (float(xs_u.min()) + float(xs_u.max()))
        bw = max(int(xs_u.max() - xs_u.min() + 0.16 * W), int(bh * 0.72))
        x0 = max(0, int(round(cx_u - 0.5 * bw)))
        x1 = min(W, x0 + bw)
        x0 = max(0, x1 - bw)
        al_img = al_full[y0:y1, x0:x1].copy()
        if al_img.shape[1] < 320:
            pad_l = (320 - al_img.shape[1]) // 2
            pad_r = 320 - al_img.shape[1] - pad_l
            al_img = cv2.copyMakeBorder(al_img, 0, 0, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    else:
        y0, y1 = 0, H
        al_img = al_full

    aH, _ = al_img.shape[:2]
    sl_w = 116
    sl_panel = np.full((aH, sl_w, 3), 14, dtype=np.uint8)
    span_sl = max(1, y1 - y0)
    cx_bar = sl_w // 2
    cv2.line(sl_panel, (cx_bar, 0), (cx_bar, aH - 1), (65, 70, 80), 1)
    hp_ref = max(float(span_sl), 24.0)
    for k_s in range(32):
        ry0 = int(y0 + k_s * span_sl / 32)
        ry1 = max(ry0 + 1, int(y0 + (k_s + 1) * span_sl / 32))
        mf_s = m_fit[ry0:ry1]
        mg_s = m_gt[ry0:ry1]
        if not (mf_s.any() or mg_s.any()):
            continue
        sh_s = max(1.0, float(ry1 - ry0))
        fn_pct = 100.0 * float((mg_s & (~mf_s)).sum()) / (sh_s * hp_ref)
        fp_pct = 100.0 * float((mf_s & (~mg_s)).sum()) / (sh_s * hp_ref)
        by0 = int(k_s * aH / 32)
        by1 = max(by0 + 1, int((k_s + 1) * aH / 32) - 1)
        if fn_pct <= 1.2 and fp_pct <= 1.2:
            cv2.rectangle(sl_panel, (cx_bar - 3, by0), (cx_bar + 3, by1), (110, 110, 110), -1)
        else:
            if fn_pct > 1.2:
                bw_fn = int(round(np.clip(fn_pct / 12.0, 0.0, 1.0) * (sl_w * 0.44)))
                if bw_fn >= 1:
                    cv2.rectangle(sl_panel, (cx_bar - bw_fn, by0), (cx_bar, by1), (230, 120, 40), -1)
            if fp_pct > 1.2:
                bw_fp = int(round(np.clip(fp_pct / 12.0, 0.0, 1.0) * (sl_w * 0.44)))
                if bw_fp >= 1:
                    cv2.rectangle(sl_panel, (cx_bar, by0), (cx_bar + bw_fp, by1), (40, 40, 230), -1)
    cv2.putText(sl_panel, "32 rezu", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 195, 210), 1, cv2.LINE_AA)
    body_comb = np.hstack([al_img, sl_panel])
    cW = body_comb.shape[1]
    hdr_bar = np.full((24, cW, 3), 18, dtype=np.uint8)
    cv2.putText(hdr_bar, f"OBRYS fr {f_num} ({solver}, {src_tag}){iou_txt}{err_txt}", (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 245, 255), 1, cv2.LINE_AA)
    leg_bar = np.full((24, cW, 3), 25, dtype=np.uint8)
    lx = 6
    for col_b, txt_b in (((110, 110, 110), "shoda=GT"), ((230, 120, 40), "GT bez modelu"), ((40, 40, 230), "error: mimo")):
        cv2.rectangle(leg_bar, (lx, 7), (lx + 10, 17), col_b, -1)
        cv2.putText(leg_bar, txt_b, (lx + 14, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1, cv2.LINE_AA)
        lx += 14 + int(len(txt_b) * 6.8) + 10
    return np.vstack([hdr_bar, body_comb, leg_bar])


def _render_photoreal_dqs_frame(
    src_img: np.ndarray, mask: np.ndarray, gt_mask: np.ndarray,
    smooth_shade: np.ndarray | None, H: int, W: int, f_num: int, iou_txt: str,
) -> np.ndarray:
    """Fotorealistický 3D DQS pohled s hladkým pixelovým texturováním a Lambertovým stínováním."""
    import cv2

    studio = np.full((H, W, 3), (22, 26, 34), dtype=np.uint8)
    gy0 = int(H * 0.80)
    for gy in range(gy0, H, 18):
        cv2.line(studio, (0, gy), (W, gy), (40, 48, 62), 1, lineType=cv2.LINE_AA)
    for gx in range(0, W, 36):
        cv2.line(studio, (gx, gy0), (gx, H), (40, 48, 62), 1, lineType=cv2.LINE_AA)

    fg_clean = (gt_mask > 0).astype(np.uint8) if (gt_mask > 0).sum() > 200 else (mask > 0).astype(np.uint8)
    if smooth_shade is not None:
        sh = np.where(mask > 0, 0.72 + 0.36 * smooth_shade, 0.92)[..., None]
    else:
        sh = np.ones((H, W, 1), dtype=np.float32)
    fg_lit = np.clip(src_img.astype(np.float32) * sh, 0, 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(fg_clean.astype(np.float32), (3, 3), 0)[..., None]
    studio = np.clip(studio.astype(float) * (1.0 - alpha) + fg_lit.astype(float) * alpha, 0, 255).astype(np.uint8)

    cv2.rectangle(studio, (0, 0), (W, 28), (18, 22, 30), -1)
    cv2.putText(studio, f"Photoreal DQS 3D | frame {f_num}{iou_txt}", (10, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 245, 255), 1, cv2.LINE_AA)
    return studio
