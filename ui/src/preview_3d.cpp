// @component avatar-one-ui-app
// @purpose   Real 3D motion player (25 joints + floor grid + shadow + head/face rig) over ithaca::view::Canvas.
// @depends   avatar-one-ui-core, view
#include "avatar_one/preview_3d.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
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

void drawFaceRig(
    Canvas& c,
    Box face_box,
    float jaw_open,
    float smile,
    float brow_raise,
    float blink,
    float gaze_yaw,
    float gaze_pitch,
    const HeadFitSummary* head_summary) {
    const float fcx = face_box.x + face_box.w * 0.5f;
    const float fcy = face_box.y + face_box.h * 0.52f;
    const float fr = std::min(face_box.w, face_box.h) * 0.36f;

    // Optional real head fit point cloud overlay
    if (head_summary != nullptr && !head_summary->preview_points.empty()) {
        for (const auto& pt : head_summary->preview_points) {
            const float px = fcx + pt[0] * fr * 6.5f;
            const float py = fcy - pt[1] * fr * 6.5f;
            if (px >= face_box.x + 2.f && px <= face_box.x + face_box.w - 2.f &&
                py >= face_box.y + 2.f && py <= face_box.y + face_box.h - 2.f) {
                c.disc({px, py}, 1.3f, Ink::Cerulean);
            }
        }
    }

    // Smooth C2-like face contour
    std::vector<Pt> contour;
    contour.reserve(33);
    for (int i = 0; i <= 32; ++i) {
        const float a = static_cast<float>(i) * 6.2831853f / 32.0f;
        const float rx = fr * 0.80f;
        const float ry = fr * (1.02f + 0.08f * jaw_open);
        contour.push_back({fcx + rx * std::cos(a), fcy + ry * std::sin(a)});
    }
    c.polyline(contour.data(), static_cast<int>(contour.size()), Ink::Text, 1.5f, true);

    // Eyes, eyelids & gaze pupils
    const float eye_dx = fr * 0.32f;
    const float eye_y = fcy - fr * 0.14f;
    const float eye_w = fr * 0.18f;
    const float eye_h = fr * 0.11f * std::max(0.08f, 1.0f - blink);
    const float gx = std::clamp(gaze_yaw, -0.6f, 0.6f) * eye_w * 0.55f;
    const float gy = std::clamp(gaze_pitch, -0.4f, 0.4f) * eye_w * 0.45f;

    for (int side : {-1, 1}) {
        const float ex = fcx + static_cast<float>(side) * eye_dx;
        c.line({ex - eye_w, eye_y}, {ex, eye_y - eye_h}, Ink::Text, 1.6f);
        c.line({ex, eye_y - eye_h}, {ex + eye_w, eye_y}, Ink::Text, 1.6f);
        c.line({ex - eye_w, eye_y}, {ex, eye_y + eye_h * 0.7f}, Ink::TextDim, 1.2f);
        c.line({ex, eye_y + eye_h * 0.7f}, {ex + eye_w, eye_y}, Ink::TextDim, 1.2f);
        if (blink < 0.85f) {
            c.disc({ex + gx, eye_y + gy}, std::max(2.0f, eye_h * 0.65f), Ink::Aqua);
        }
        const float by = eye_y - fr * 0.24f - brow_raise * fr * 0.12f;
        c.line({ex - eye_w * 1.05f, by + 2.f}, {ex, by - 3.f}, Ink::Apricot, 2.0f);
        c.line({ex, by - 3.f}, {ex + eye_w * 1.05f, by + 2.f}, Ink::Apricot, 2.0f);
    }

    // Mouth / jaw C2 arc
    const float my = fcy + fr * 0.36f;
    const float mw = fr * (0.28f + 0.10f * smile);
    const float corner_y = my - smile * fr * 0.14f;
    const float open_h = jaw_open * fr * 0.24f;
    c.line({fcx - mw, corner_y}, {fcx, my - open_h * 0.25f}, Ink::Rose, 2.0f);
    c.line({fcx, my - open_h * 0.25f}, {fcx + mw, corner_y}, Ink::Rose, 2.0f);
    c.line({fcx - mw, corner_y}, {fcx, my + open_h + 2.f}, Ink::Rose, 1.8f);
    c.line({fcx, my + open_h + 2.f}, {fcx + mw, corner_y}, Ink::Rose, 1.8f);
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
    const float pad = 10.f;
    const float body_h = box.h * 0.56f;
    const Box body_box{box.x + pad, box.y + pad, box.w - 2.f * pad, body_h - pad};
    const Box bottom_box{box.x + pad, box.y + body_h + 4.f, box.w - 2.f * pad, box.h - body_h - pad - 4.f};

    const bool draw_head_tex = opts.show_head_texture && opts.head_texture_id.valid();
    const bool draw_textured_full = (opts.view_mode == ViewMode::Textured) && opts.textured_image_id.valid();
    const bool draw_overlay_img = !draw_head_tex && !draw_textured_full &&
        (opts.view_mode == ViewMode::VideoCompare || opts.view_mode == ViewMode::Outline) &&
        opts.overlay_image_id.valid();
    const bool draw_outline_only = (opts.view_mode == ViewMode::Outline);

    Canvas& c = ui.canvas("avatar_preview_3d", box);
    c.rect(box, Ink::Panel, 6.f);
    c.frame(box, Ink::Line, 6.f, 1.f);
    if (draw_textured_full) {
        ui.image(opts.textured_image_id, box.inset(pad), ithaca::view::ImageFit::Contain);
        return;
    }
    c.frame(body_box, Ink::LineSoft, 4.f, 1.f);
    c.frame(bottom_box, Ink::LineSoft, 4.f, 1.f);

    const float cam_yaw = state.cam_yaw_deg * 3.14159265f / 180.0f;
    const float cam_pitch = state.cam_pitch_deg * 3.14159265f / 180.0f;
    const float bcx = body_box.x + body_box.w * 0.5f;
    const float bcy = body_box.y + body_box.h * 0.54f;
    const float bscale = std::min(body_box.w, body_box.h) * 0.44f;

    float face_jaw = state.jaw_open;
    float face_smile = state.smile;
    float face_brow = state.brow_raise;
    float face_blink = state.blink;
    float face_gyaw = state.gaze_yaw;
    float face_gpitch = state.gaze_pitch;

    const bool has_real_clip = (clip != nullptr && !clip->empty());
    PreviewFrame sampled_frame;
    const PreviewFrame* active_pf = nullptr;
    if (has_real_clip) {
        sampled_frame = playback != nullptr ? playback->sampleFrame(*clip) : clip->frames[0];
        // Apply interactive studio arm offsets (arm_l_lift, arm_r_lift, arm_spread)
        auto applyArmOffset = [&](int idx, float dy, float dx_sign) {
            if (idx >= 0 && idx < static_cast<int>(sampled_frame.joints.size())) {
                sampled_frame.joints[static_cast<size_t>(idx)][1] += dy;
                sampled_frame.joints[static_cast<size_t>(idx)][0] += dx_sign * state.arm_spread * 0.35f;
            }
        };
        applyArmOffset(clip->left_elbow_index, state.arm_l_lift * 0.20f, 0.5f);
        applyArmOffset(clip->left_wrist_index, state.arm_l_lift * 0.42f, 1.0f);
        applyArmOffset(clip->right_elbow_index, state.arm_r_lift * 0.20f, -0.5f);
        applyArmOffset(clip->right_wrist_index, state.arm_r_lift * 0.42f, -1.0f);

        const PreviewFrame& pf = sampled_frame;
        active_pf = &pf;

        // Center horizontally on root (joint 0) and compute vertical bounds so character always fits cleanly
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

        // Ground shadow disc under root + green foot contact anchor rings (no foot skating check!)
        const Pt shadow_pt = project3D({0.f, floor_rel_y, 0.f}, cam_yaw, cam_pitch, bcx, bcy, bscale);
        c.disc(shadow_pt, 12.0f, Ink::Trough);

        auto toLocal = [&](const std::array<float, 3>& pt) -> Vec3 {
            return {pt[0] - root.x, pt[1] - mid_y, pt[2] - root.z};
        };

        auto drawFootAnchor = [&](int foot_idx, float contact) {
            if (contact > 0.5f && foot_idx >= 0 && foot_idx < static_cast<int>(pf.joints.size())) {
                const Vec3 fl = toLocal(pf.joints[static_cast<size_t>(foot_idx)]);
                const Pt fp = project3D({fl.x, floor_rel_y, fl.z}, cam_yaw, cam_pitch, bcx, bcy, bscale);
                c.circle(fp, 9.0f, Ink::Sage, 2.2f);
                c.disc(fp, 3.5f, Ink::Sage);
            }
        };
        drawFootAnchor(clip->left_foot_index, pf.contact_feet[0]);
        drawFootAnchor(clip->right_foot_index, pf.contact_feet[1]);

        // Volumetric 3D body capsules (depth-sorted back-to-front)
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
                // Soft outer silhouette border
                c.line(dc.a.pt, dc.b.pt, Ink::Cerulean, dc.r_px * 2.0f + 2.0f);
                c.disc(dc.a.pt, dc.r_px + 1.0f, Ink::Cerulean);
                c.disc(dc.b.pt, dc.r_px + 1.0f, Ink::Cerulean);
                // Inner volumetric body fill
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

        // Draw skeleton edges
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

        // Draw joints
        for (size_t i = 0; i < proj.size(); ++i) {
            const bool is_head = (static_cast<int>(i) == clip->head_joint_index);
            if (is_head) {
                c.circle(proj[i], bscale * 0.11f, Ink::Text, 1.8f);
                c.disc(proj[i], 3.2f, Ink::Apricot);
            } else {
                c.disc(proj[i], 2.5f, Ink::Text);
            }
        }

        // If the real frame carries face channels (e.g. from run-behavior), drive the face rig from it
        if (pf.face.has_face_channels) {
            face_jaw = pf.face.jaw_open;
            face_smile = pf.face.smile;
            face_brow = pf.face.brow_raise;
            face_blink = pf.face.blink;
            face_gyaw = pf.face.gaze_yaw;
            face_gpitch = pf.face.gaze_pitch;
        }
    } else {
        // Fallback procedural character when no real clip is loaded yet
        drawFloorGrid(c, cam_yaw, cam_pitch, bcx, bcy, bscale, -0.88f);

        float g_yaw = 0.0f, g_pitch = 0.0f, g_roll = 0.0f, sh_lift = 0.0f, hand_open = 0.0f;
        state.currentGesturePose(g_yaw, g_pitch, g_roll, sh_lift, hand_open);

        auto P = [&](Vec3 v) { return project3D(v, cam_yaw, cam_pitch, bcx, bcy, bscale); };
        const Vec3 pelvis{0.0f, 0.02f, 0.0f};
        const Vec3 spine{0.0f, 0.28f, 0.0f};
        const Vec3 chest{0.0f, 0.52f, 0.0f};
        const Vec3 neck{0.0f, 0.64f, 0.0f};
        const Vec3 head{
            std::sin(g_roll) * 0.08f,
            0.78f + std::sin(g_pitch) * 0.04f,
            std::sin(g_pitch) * 0.06f};

        const float sy = 0.54f + 0.09f * sh_lift;
        const Vec3 sh_l{0.20f, sy, 0.0f};
        const Vec3 sh_r{-0.20f, sy, 0.0f};
        const Vec3 el_l{0.28f + 0.10f * hand_open, 0.30f + 0.08f * sh_lift, 0.06f + 0.14f * hand_open};
        const Vec3 el_r{-0.28f - 0.10f * hand_open, 0.30f + 0.08f * sh_lift, 0.06f + 0.14f * hand_open};
        const Vec3 wr_l{0.34f + 0.22f * hand_open, 0.12f + 0.20f * hand_open, 0.12f + 0.24f * hand_open};
        const Vec3 wr_r{-0.34f - 0.22f * hand_open, 0.12f + 0.20f * hand_open, 0.12f + 0.24f * hand_open};
        const Vec3 hip_l{0.10f, -0.02f, 0.0f};
        const Vec3 hip_r{-0.10f, -0.02f, 0.0f};
        const Vec3 knee_l{0.11f, -0.44f, 0.02f};
        const Vec3 knee_r{-0.11f, -0.44f, 0.02f};
        const Vec3 foot_l{0.11f, -0.86f, 0.05f};
        const Vec3 foot_r{-0.11f, -0.86f, 0.05f};

        auto bone = [&](Vec3 a, Vec3 b, Ink ink, float w) { c.line(P(a), P(b), ink, w); };
        bone(pelvis, spine, Ink::Aqua, 2.5f);
        bone(spine, chest, Ink::Aqua, 2.5f);
        bone(chest, neck, Ink::Aqua, 2.5f);
        bone(neck, head, Ink::Aqua, 2.5f);
        bone(chest, sh_l, Ink::Cerulean, 2.0f);
        bone(sh_l, el_l, Ink::Cerulean, 2.0f);
        bone(el_l, wr_l, Ink::Cerulean, 2.0f);
        bone(chest, sh_r, Ink::Cerulean, 2.0f);
        bone(sh_r, el_r, Ink::Cerulean, 2.0f);
        bone(el_r, wr_r, Ink::Cerulean, 2.0f);
        bone(pelvis, hip_l, Ink::TextDim, 2.0f);
        bone(hip_l, knee_l, Ink::TextDim, 2.0f);
        bone(knee_l, foot_l, Ink::TextDim, 2.0f);
        bone(pelvis, hip_r, Ink::TextDim, 2.0f);
        bone(hip_r, knee_r, Ink::TextDim, 2.0f);
        bone(knee_r, foot_r, Ink::TextDim, 2.0f);

        const Pt head_pt = P(head);
        c.circle(head_pt, bscale * 0.12f, Ink::Text, 1.8f);
        const Vec3 nose{
            head.x + std::sin(g_yaw) * 0.12f,
            head.y - std::sin(g_pitch) * 0.08f,
            head.z + std::cos(g_yaw) * 0.12f};
        c.line(head_pt, P(nose), Ink::Apricot, 2.0f);
    }

    if (draw_head_tex) {
        ui.image(opts.head_texture_id, bottom_box.inset(4.f), ithaca::view::ImageFit::Contain);
    } else if (draw_overlay_img) {
        ui.image(opts.overlay_image_id, bottom_box.inset(4.f), ithaca::view::ImageFit::Contain);
    } else if ((opts.view_mode == ViewMode::Outline || opts.view_mode == ViewMode::VideoCompare) &&
               active_pf != nullptr && !active_pf->outline_2d.empty()) {
        // Pure vector 2D body outline fallback when overlay image is absent
        std::vector<Pt> pts;
        pts.reserve(active_pf->outline_2d.size());
        for (const auto& uv : active_pf->outline_2d) {
            pts.push_back({bottom_box.x + uv[0] * bottom_box.w, bottom_box.y + uv[1] * bottom_box.h});
        }
        c.polyline(pts.data(), static_cast<int>(pts.size()), Ink::Aqua, 2.0f, true);
    } else {
        drawFaceRig(c, bottom_box, face_jaw, face_smile, face_brow, face_blink, face_gyaw, face_gpitch, head_summary);
    }
}

}  // namespace avatar_one::ui
