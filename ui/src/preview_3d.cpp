// @component avatar-one-ui-app
// @purpose   Real 3D volumetric capsule body + infinite treadmill + foot contact anchors + photoreal Textured/Video Compare view.
// @depends   avatar-one-ui-core, view
#include "avatar_one/preview_3d.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace avatar_one::ui {

namespace {

using ithaca::view::Box;
using ithaca::view::Canvas;
using ithaca::view::Ink;
using Pt = ithaca::view::Vec;

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Proj3D {
    Pt pt{};
    float depth = 0.0f;
    float persp = 1.0f;
};

Proj3D project3DEx(Vec3 p, float yaw_rad, float pitch_rad, float cx, float cy, float scale) {
    const float cyaw = std::cos(yaw_rad);
    const float syaw = std::sin(yaw_rad);
    const float x1 = p.x * cyaw + p.z * syaw;
    const float z1 = -p.x * syaw + p.z * cyaw;

    const float cp = std::cos(pitch_rad);
    const float sp = std::sin(pitch_rad);
    const float y2 = p.y * cp - z1 * sp;
    const float z2 = p.y * sp + z1 * cp;

    const float persp = 3.2f / std::max(1.2f, 3.2f - z2);
    return Proj3D{Pt{cx + x1 * scale * persp, cy - y2 * scale * persp}, z2, persp};
}

Pt project3D(Vec3 p, float yaw_rad, float pitch_rad, float cx, float cy, float scale) {
    return project3DEx(p, yaw_rad, pitch_rad, cx, cy, scale).pt;
}

void drawFloorGrid(
    Canvas& c,
    float yaw_rad,
    float pitch_rad,
    float cx,
    float cy,
    float scale,
    float floor_y,
    float scroll_x = 0.0f,
    float scroll_z = 0.0f) {
    constexpr int kHalf = 3;
    constexpr float kStep = 0.40f;
    const float ext = static_cast<float>(kHalf) * kStep;
    const float ox = std::fmod(scroll_x, kStep);
    const float oz = std::fmod(scroll_z, kStep);
    for (int i = -kHalf; i <= kHalf; ++i) {
        const float ux = static_cast<float>(i) * kStep - ox;
        if (ux >= -ext && ux <= ext) {
            c.line(
                project3D({ux, floor_y, -ext}, yaw_rad, pitch_rad, cx, cy, scale),
                project3D({ux, floor_y, ext}, yaw_rad, pitch_rad, cx, cy, scale),
                Ink::LineSoft, 1.0f);
        }
        const float uz = static_cast<float>(i) * kStep - oz;
        if (uz >= -ext && uz <= ext) {
            c.line(
                project3D({-ext, floor_y, uz}, yaw_rad, pitch_rad, cx, cy, scale),
                project3D({ext, floor_y, uz}, yaw_rad, pitch_rad, cx, cy, scale),
                Ink::LineSoft, 1.0f);
        }
    }
}

}  // namespace

void drawAvatarPreview3D(
    ithaca::view::Ui& ui,
    Box box,
    const FaceGestureState& state,
    const PreviewClip* clip,
    const PlaybackState* playback,
    const HeadFitSummary* head_summary,
    const PreviewRenderOptions& opts) {
    const float pad = 8.f;

    const bool draw_head_3d = opts.show_head_3d && head_summary != nullptr && !head_summary->preview_points.empty();
    const bool draw_head_tex = !draw_head_3d && opts.show_head_texture && opts.head_texture_id.valid();
    const bool draw_textured_full = !draw_head_3d && !draw_head_tex && (opts.view_mode == ViewMode::Textured) && opts.textured_image_id.valid();
    const bool draw_overlay_img = !draw_head_3d && !draw_head_tex && !draw_textured_full &&
        (opts.view_mode == ViewMode::VideoCompare || opts.view_mode == ViewMode::Outline) &&
        opts.overlay_image_id.valid();
    const bool draw_outline_only = (opts.view_mode == ViewMode::Outline);

    Canvas& c = ui.canvas("avatar_preview_3d", box);
    c.rect(box, Ink::Panel, 6.f);
    c.frame(box, Ink::Line, 6.f, 1.f);

    // Interactive rotatable 3D head point cloud from head_fit_summary.json (Head & Mimic tab)
    float g_head_yaw = 0.0f, g_head_pitch = 0.0f, g_head_roll = 0.0f;
    float g_shoulder_lift = 0.0f, g_hand_open = 0.0f;
    state.currentGesturePose(g_head_yaw, g_head_pitch, g_head_roll, g_shoulder_lift, g_hand_open);

    if (draw_head_3d) {
        const Box hb = box.inset(pad);
        c.frame(hb, Ink::LineSoft, 4.f, 1.f);
        const float hyaw = state.cam_yaw_deg * 3.14159265f / 180.0f + g_head_yaw;
        const float hpitch = -state.cam_pitch_deg * 3.14159265f / 180.0f + g_head_pitch;
        const float hcx = hb.x + hb.w * 0.5f;
        const float hcy = hb.y + hb.h * 0.52f;
        const float hscale = std::min(hb.w, hb.h) * 2.4f;
        for (const auto& pt : head_summary->preview_points) {
            const Proj3D p = project3DEx({pt[0], pt[1], pt[2]}, hyaw, hpitch, hcx, hcy, hscale);
            const Ink ink = p.depth >= 0.0f ? Ink::Aqua : Ink::Cerulean;
            c.disc(p.pt, p.depth >= 0.0f ? 2.6f : 1.7f, ink);
        }
        return;
    }

    // Full-panel photorealistic head UV texture (Head & Mimic tab)
    if (draw_head_tex) {
        ui.image(opts.head_texture_id, box.inset(pad), ithaca::view::ImageFit::Contain);
        return;
    }

    // Full-panel photorealistic Textured 3D view
    if (draw_textured_full) {
        ui.image(opts.textured_image_id, box.inset(pad), ithaca::view::ImageFit::Contain);
        return;
    }

    // 1:1 Pixel-Aligned Compare: TOP = Avatar in exact same camera/position/size as video (when Yaw/Pitch ~ 0),
    // falls through to rotatable 3D skeleton/capsules on top when user adjusts Camera Yaw/Pitch!
    const bool cam_rotated = (std::abs(state.cam_yaw_deg) > 0.5f) || (std::abs(state.cam_pitch_deg) > 0.5f);
    if (opts.view_mode == ViewMode::VideoCompare &&
        !cam_rotated &&
        opts.aligned_avatar_image_id.valid() &&
        opts.overlay_image_id.valid()) {
        const float gap = 6.f;
        const float half_h = std::max(20.f, (box.h - 2.f * pad - gap) * 0.5f);
        const Box top_box{box.x + pad, box.y + pad, box.w - 2.f * pad, half_h};
        const Box bot_box{box.x + pad, box.y + pad + half_h + gap, box.w - 2.f * pad, half_h};
        c.frame(top_box, Ink::LineSoft, 4.f, 1.f);
        c.frame(bot_box, Ink::LineSoft, 4.f, 1.f);
        ui.image(opts.aligned_avatar_image_id, top_box.inset(2.f), ithaca::view::ImageFit::Contain);
        ui.image(opts.overlay_image_id, bot_box.inset(2.f), ithaca::view::ImageFit::Contain);
        return;
    }

    // Split vertically ONLY when showing Video Compare / Outline overlay; otherwise full height for 3D body!
    const bool split_view = draw_overlay_img ||
        ((opts.view_mode == ViewMode::Outline) && clip != nullptr && !clip->empty());
    const float body_h = split_view ? (box.h * 0.50f) : (box.h - pad);
    const Box body_box{box.x + pad, box.y + pad, box.w - 2.f * pad, body_h - pad};
    const Box bottom_box{box.x + pad, box.y + body_h + 4.f, box.w - 2.f * pad, std::max(0.f, box.h - body_h - pad - 4.f)};

    c.frame(body_box, Ink::LineSoft, 4.f, 1.f);
    if (split_view && bottom_box.h > 10.f) {
        c.frame(bottom_box, Ink::LineSoft, 4.f, 1.f);
    }

    const float cam_yaw = state.cam_yaw_deg * 3.14159265f / 180.0f;
    const float cam_pitch = -state.cam_pitch_deg * 3.14159265f / 180.0f;
    const float bcx = body_box.x + body_box.w * 0.5f;
    const float bcy = body_box.y + body_box.h * 0.52f;
    const float bscale = std::min(body_box.w, body_box.h) * 0.45f;

    const bool has_real_clip = (clip != nullptr && !clip->empty());
    PreviewFrame sampled_frame;
    const PreviewFrame* active_pf = nullptr;
    if (has_real_clip) {
        sampled_frame = playback != nullptr ? playback->sampleFrame(*clip) : clip->frames[0];
        auto applyArmOffset = [&](int idx, float dy, float dx_sign, float extra_spread) {
            if (idx >= 0 && idx < static_cast<int>(sampled_frame.joints.size())) {
                sampled_frame.joints[static_cast<size_t>(idx)][1] += dy;
                sampled_frame.joints[static_cast<size_t>(idx)][0] += dx_sign * (state.arm_spread * 0.35f + extra_spread);
            }
        };
        applyArmOffset(clip->left_elbow_index, state.arm_l_lift * 0.20f + g_shoulder_lift * 0.14f + g_hand_open * 0.06f, 0.5f, g_hand_open * 0.12f);
        applyArmOffset(clip->left_wrist_index, state.arm_l_lift * 0.42f + g_shoulder_lift * 0.18f + g_hand_open * 0.12f, 1.0f, g_hand_open * 0.24f);
        applyArmOffset(clip->right_elbow_index, state.arm_r_lift * 0.20f + g_shoulder_lift * 0.14f + g_hand_open * 0.06f, -0.5f, g_hand_open * 0.12f);
        applyArmOffset(clip->right_wrist_index, state.arm_r_lift * 0.42f + g_shoulder_lift * 0.18f + g_hand_open * 0.12f, -1.0f, g_hand_open * 0.24f);
        if (g_shoulder_lift > 1e-4f) {
            for (size_t ji = 0; ji < clip->joint_names.size() && ji < sampled_frame.joints.size(); ++ji) {
                const auto& jn = clip->joint_names[ji];
                if (jn.find("shoulder") != std::string::npos || jn.find("collar") != std::string::npos) {
                    sampled_frame.joints[ji][1] += g_shoulder_lift * 0.09f;
                }
            }
        }
        if (clip->head_joint_index >= 0 && clip->head_joint_index < static_cast<int>(sampled_frame.joints.size()) &&
            (std::abs(g_head_yaw) > 1e-4f || std::abs(g_head_pitch) > 1e-4f || std::abs(g_head_roll) > 1e-4f)) {
            auto& hj = sampled_frame.joints[static_cast<size_t>(clip->head_joint_index)];
            hj[0] += std::sin(g_head_roll) * 0.10f + std::sin(g_head_yaw) * 0.05f;
            hj[1] -= std::sin(g_head_pitch) * 0.07f;
            hj[2] += std::sin(g_head_pitch) * 0.08f;
        }

        const PreviewFrame& pf = sampled_frame;
        active_pf = &pf;

        Vec3 root{0.f, 0.f, 0.f};
        float min_y = 1e9f;
        float max_y = -1e9f;
        if (!pf.joints.empty()) {
            root = {pf.joints[0][0], pf.joints[0][1], pf.joints[0][2]};
            for (const auto& j : pf.joints) {
                min_y = std::min(min_y, j[1]);
                max_y = std::max(max_y, j[1]);
            }
        }
        const float mid_y = (min_y < max_y) ? 0.5f * (min_y + max_y) : 0.9f;
        const float floor_rel_y = (min_y < max_y ? min_y : 0.0f) - mid_y;

        const float sx = (state.treadmill_mode && playback != nullptr) ? playback->treadmill_x : 0.0f;
        const float sz = (state.treadmill_mode && playback != nullptr) ? playback->treadmill_z : 0.0f;
        drawFloorGrid(c, cam_yaw, cam_pitch, bcx, bcy, bscale, floor_rel_y, sx, sz);

        // In treadmill mode, center horizontally on current root; in 1:1 Video Compare mode,
        // center on clip midpoint so left-to-right walking matches the bottom video 1:1!
        const float ref_x = state.treadmill_mode ? root.x : clip->center_x;
        const float ref_z = state.treadmill_mode ? root.z : clip->center_z;

        auto toLocal = [&](const std::array<float, 3>& pt) -> Vec3 {
            return {pt[0] - ref_x, pt[1] - mid_y, pt[2] - ref_z};
        };

        // Ground shadow disc directly under current root projection
        const Pt shadow_pt = project3D({root.x - ref_x, floor_rel_y, root.z - ref_z}, cam_yaw, cam_pitch, bcx, bcy, bscale);
        c.disc(shadow_pt, 14.0f, Ink::Trough);
        c.circle(shadow_pt, 14.0f, Ink::LineSoft, 1.0f);

        auto drawFootAnchor = [&](int foot_idx, float contact) {
            if (contact > 0.5f && foot_idx >= 0 && foot_idx < static_cast<int>(pf.joints.size())) {
                const Vec3 fl = toLocal(pf.joints[static_cast<size_t>(foot_idx)]);
                const Pt fp = project3D({fl.x, floor_rel_y, fl.z}, cam_yaw, cam_pitch, bcx, bcy, bscale);
                c.circle(fp, 11.0f, Ink::Sage, 2.4f);
                c.disc(fp, 4.2f, Ink::Sage);
            }
        };
        drawFootAnchor(clip->left_foot_index, pf.contact_feet[0]);
        drawFootAnchor(clip->right_foot_index, pf.contact_feet[1]);

        // Footprint map (L/R floor contact trail) for walking linearity & slip inspection
        if (!clip->footprints.empty()) {
            for (const auto& fm : clip->footprints) {
                const Pt fp = project3D({fm.x - ref_x, floor_rel_y, fm.z - ref_z}, cam_yaw, cam_pitch, bcx, bcy, bscale);
                const Ink f_ink = (fm.slip_mm > 15.0f) ? Ink::Rose : (fm.foot == 0 ? Ink::Aqua : Ink::Apricot);
                c.disc(fp, 3.0f, f_ink);
            }
        }

        if (!draw_outline_only && opts.show_capsules && !pf.capsules.empty()) {
            struct DrawCap {
                Proj3D a;
                Proj3D b;
                float r_px;
                float z_mid;
            };
            std::vector<DrawCap> dcaps;
            dcaps.reserve(pf.capsules.size());
            for (const auto& cap : pf.capsules) {
                const Proj3D pa = project3DEx(toLocal({cap.ax, cap.ay, cap.az}), cam_yaw, cam_pitch, bcx, bcy, bscale);
                const Proj3D pb = project3DEx(toLocal({cap.bx, cap.by, cap.bz}), cam_yaw, cam_pitch, bcx, bcy, bscale);
                const float r_px = std::max(2.5f, cap.r * bscale * 0.5f * (pa.persp + pb.persp));
                dcaps.push_back(DrawCap{pa, pb, r_px, 0.5f * (pa.depth + pb.depth)});
            }
            std::sort(dcaps.begin(), dcaps.end(), [](const DrawCap& x, const DrawCap& y) {
                return x.z_mid < y.z_mid;
            });
            for (const auto& dc : dcaps) {
                c.line(dc.a.pt, dc.b.pt, Ink::Cerulean, dc.r_px * 2.0f + 2.0f);
                c.disc(dc.a.pt, dc.r_px + 1.0f, Ink::Cerulean);
                c.disc(dc.b.pt, dc.r_px + 1.0f, Ink::Cerulean);
                c.line(dc.a.pt, dc.b.pt, Ink::Fill, dc.r_px * 2.0f);
                c.disc(dc.a.pt, dc.r_px, Ink::Fill);
                c.disc(dc.b.pt, dc.r_px, Ink::Fill);
            }
        }

        std::vector<Pt> proj;
        proj.reserve(pf.joints.size());
        for (const auto& j : pf.joints) {
            proj.push_back(project3D(toLocal(j), cam_yaw, cam_pitch, bcx, bcy, bscale));
        }

        const float edge_w = (opts.show_capsules && !pf.capsules.empty()) ? 1.5f : 2.2f;
        for (const auto& ed : clip->edges) {
            if (ed.first >= 0 && ed.second >= 0 &&
                ed.first < static_cast<int>(proj.size()) &&
                ed.second < static_cast<int>(proj.size())) {
                c.line(proj[static_cast<size_t>(ed.first)],
                       proj[static_cast<size_t>(ed.second)],
                       Ink::Aqua, edge_w);
            }
        }

        for (size_t i = 0; i < proj.size(); ++i) {
            const bool is_head = (static_cast<int>(i) == clip->head_joint_index);
            if (is_head) {
                const float hr = bscale * 0.11f;
                c.circle(proj[i], hr, Ink::Text, 1.8f);
                c.disc(proj[i], 3.2f, Ink::Apricot);
                // Gesture head orientation cue (yaw/pitch/roll)
                const Pt gaze_tip{
                    proj[i].x + std::sin(g_head_yaw + g_head_roll) * hr * 0.9f,
                    proj[i].y + std::sin(g_head_pitch) * hr * 0.9f,
                };
                if (std::abs(g_head_yaw) > 1e-3f || std::abs(g_head_pitch) > 1e-3f || std::abs(g_head_roll) > 1e-3f) {
                    c.line(proj[i], gaze_tip, Ink::Apricot, 2.0f);
                }
            } else {
                c.disc(proj[i], 2.5f, Ink::Text);
            }
        }
    } else {
        drawFloorGrid(c, cam_yaw, cam_pitch, bcx, bcy, bscale, -0.88f);
    }

    if (draw_overlay_img) {
        ui.image(opts.overlay_image_id, bottom_box.inset(4.f), ithaca::view::ImageFit::Contain);
    } else if (split_view && active_pf != nullptr && !active_pf->outline_2d.empty()) {
        std::vector<Pt> pts;
        pts.reserve(active_pf->outline_2d.size());
        for (const auto& uv : active_pf->outline_2d) {
            pts.push_back({bottom_box.x + uv[0] * bottom_box.w, bottom_box.y + uv[1] * bottom_box.h});
        }
        c.polyline(pts.data(), static_cast<int>(pts.size()), Ink::Aqua, 2.0f, true);
    }
}

}  // namespace avatar_one::ui
