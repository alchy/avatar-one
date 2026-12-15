// @component avatar-one-ui-app
// @purpose   3D perspective skeleton + facial expression preview over ithaca::view::Canvas (zero OpenGL/ImGui).
// @depends   avatar-one-ui-core, view
#include "avatar_one/preview_3d.h"

#include <ithaca/view/canvas.h>

#include <algorithm>
#include <cmath>

namespace avatar_one::ui {

using namespace ithaca::view;

namespace {

struct Vec3 {
    float x, y, z;
};

Vec3 rotateYX(Vec3 p, float yaw_rad, float pitch_rad) {
    const float cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
    const float cp = std::cos(pitch_rad), sp = std::sin(pitch_rad);
    const float x1 = cy * p.x + sy * p.z;
    const float z1 = -sy * p.x + cy * p.z;
    const float y2 = cp * p.y - sp * z1;
    const float z2 = sp * p.y + cp * z1;
    return {x1, y2, z2};
}

Vec project3D(Vec3 p, Box box, float yaw_rad, float pitch_rad, float cam_dist, float focal_scale, Vec3 target) {
    Vec3 r = rotateYX({p.x - target.x, p.y - target.y, p.z - target.z}, yaw_rad, pitch_rad);
    const float z = std::max(0.25f, cam_dist - r.z);
    const float f = std::min(box.w, box.h) * focal_scale;
    return {box.x + box.w * 0.5f + f * (r.x / z), box.y + box.h * 0.5f - f * (r.y / z)};
}

}  // namespace

void drawAvatarPreview3D(Ui& ui, Box box, const FaceGestureState& state) {
    Canvas& c = ui.canvas("avatar_preview_3d", box);
    c.rect(box, Ink::Panel, 6.f);
    c.frame(box, Ink::Line, 6.f, 1.f);

    float h_yaw = 0.f, h_pitch = 0.f, h_roll = 0.f, sh_lift = 0.f, hand_open = 0.f;
    state.currentGesturePose(h_yaw, h_pitch, h_roll, sh_lift, hand_open);

    const float cam_yaw = state.cam_yaw_deg * 3.14159265f / 180.f;
    const float cam_pitch = state.cam_pitch_deg * 3.14159265f / 180.f;

    // Split preview: upper 52% = 3D body skeleton, lower 48% = close-up 3D face rig
    const Box body_box{box.x + 6.f, box.y + 6.f, box.w - 12.f, box.h * 0.52f - 8.f};
    const Box face_box{box.x + 6.f, box.y + box.h * 0.52f + 2.f, box.w - 12.f, box.h * 0.48f - 8.f};
    c.frame(body_box, Ink::LineSoft, 4.f, 1.f);
    c.frame(face_box, Ink::LineSoft, 4.f, 1.f);

    // ---- 1. 3D Skeleton (human-ragdoll proportions, y in [0, 1.72] m) ----
    const float sl = 0.045f * sh_lift;
    const float ho = 0.16f * hand_open;
    const Vec3 pelvis{0.f, 0.94f, 0.f};
    const Vec3 chest{0.f, 1.32f, 0.f};
    const Vec3 neck{0.f, 1.47f, 0.f};
    const Vec3 head{0.03f * std::sin(h_roll), 1.62f - 0.015f * std::abs(h_pitch), 0.03f * std::sin(h_pitch)};
    const Vec3 sh_l{0.19f, 1.42f + sl, 0.f};
    const Vec3 sh_r{-0.19f, 1.42f + sl, 0.f};
    const Vec3 el_l{0.25f + 0.06f * hand_open, 1.14f + sl * 0.6f, 0.05f * hand_open};
    const Vec3 el_r{-0.25f - 0.06f * hand_open, 1.14f + sl * 0.6f, 0.05f * hand_open};
    const Vec3 wr_l{0.27f + ho, 0.92f + 0.16f * hand_open, 0.18f * hand_open};
    const Vec3 wr_r{-0.27f - ho, 0.92f + 0.16f * hand_open, 0.18f * hand_open};
    const Vec3 hip_l{0.10f, 0.90f, 0.f}, hip_r{-0.10f, 0.90f, 0.f};
    const Vec3 kn_l{0.11f, 0.49f, 0.02f}, kn_r{-0.11f, 0.49f, 0.02f};
    const Vec3 an_l{0.11f, 0.06f, 0.f}, an_r{-0.11f, 0.06f, 0.f};

    auto pb = [&](Vec3 p) { return project3D(p, body_box, cam_yaw, cam_pitch, 2.8f, 1.35f, {0.f, 0.88f, 0.f}); };
    auto bone = [&](Vec3 a, Vec3 b, Paint col, float w = 2.2f) { c.line(pb(a), pb(b), col, w); };

    bone(pelvis, chest, Ink::Aqua, 2.8f);
    bone(chest, neck, Ink::Aqua, 2.6f);
    bone(neck, head, Ink::Aqua, 2.4f);
    bone(chest, sh_l, Ink::Text, 2.2f);
    bone(chest, sh_r, Ink::Text, 2.2f);
    bone(sh_l, el_l, Ink::Text, 2.0f);
    bone(el_l, wr_l, Ink::Text, 2.0f);
    bone(sh_r, el_r, Ink::Text, 2.0f);
    bone(el_r, wr_r, Ink::Text, 2.0f);
    bone(pelvis, hip_l, Ink::Label, 2.0f);
    bone(pelvis, hip_r, Ink::Label, 2.0f);
    bone(hip_l, kn_l, Ink::Label, 2.0f);
    bone(kn_l, an_l, Ink::Label, 2.0f);
    bone(hip_r, kn_r, Ink::Label, 2.0f);
    bone(kn_r, an_r, Ink::Label, 2.0f);

    const Vec p_head = pb(head);
    c.circle(p_head, 12.f, Ink::Aqua, 2.0f);
    c.disc(pb(wr_l), 3.5f, Ink::Aqua);
    c.disc(pb(wr_r), 3.5f, Ink::Aqua);

    // ---- 2. Close-up 3D Head & Face Rig (reacts to sliders + gesture head pose) ----
    const float f_yaw = cam_yaw * 0.5f + h_yaw;
    const float f_pitch = cam_pitch * 0.5f + h_pitch;
    auto pf = [&](Vec3 p) {
        const float cr = std::cos(h_roll), sr = std::sin(h_roll);
        Vec3 pr{cr * p.x - sr * p.y, sr * p.x + cr * p.y, p.z};
        return project3D(pr, face_box, f_yaw, f_pitch, 0.58f, 1.55f, {0.f, 0.01f, 0.03f});
    };

    // Head oval contour (24 pts)
    Vec oval[24];
    for (int i = 0; i < 24; ++i) {
        const float a = static_cast<float>(i) * (2.f * 3.14159265f / 24.f);
        oval[i] = pf({0.076f * std::cos(a), 0.105f * std::sin(a) + 0.01f, 0.04f});
    }
    c.polyline(oval, 24, Ink::Aqua, 1.8f, true);

    // Nose bridge
    c.line(pf({0.f, 0.032f, 0.105f}), pf({0.f, -0.004f, 0.128f}), Ink::Label, 1.8f);

    // Eyes, eyelids (blink), and pupils (gaze)
    const float open_h = 0.011f * (1.f - std::clamp(state.blink, 0.f, 0.96f));
    for (float sgn : {-1.f, 1.f}) {
        const float ex = sgn * 0.032f;
        const float ey = 0.033f;
        const Vec p_in = pf({ex - sgn * 0.014f, ey, 0.093f});
        const Vec p_out = pf({ex + sgn * 0.014f, ey, 0.088f});
        const Vec p_up = pf({ex, ey + open_h, 0.095f});
        const Vec p_lo = pf({ex, ey - open_h * 0.7f, 0.094f});
        c.line(p_in, p_up, Ink::Aqua, 1.6f);
        c.line(p_up, p_out, Ink::Aqua, 1.6f);
        c.line(p_in, p_lo, Ink::Label, 1.3f);
        c.line(p_lo, p_out, Ink::Label, 1.3f);
        if (state.blink < 0.85f) {
            const Vec pup = pf({ex + 0.007f * std::sin(state.gaze_yaw),
                                ey + 0.005f * std::sin(state.gaze_pitch), 0.095f});
            c.disc(pup, 3.2f, Ink::Text);
        }
        // Eyebrow C2 arch (brow_raise)
        const float br = 0.010f * state.brow_raise;
        const Vec b0 = pf({ex - sgn * 0.016f, ey + 0.020f + br * 0.6f, 0.096f});
        const Vec b1 = pf({ex + sgn * 0.003f, ey + 0.025f + br, 0.095f});
        const Vec b2 = pf({ex + sgn * 0.019f, ey + 0.019f + br * 0.4f, 0.088f});
        c.line(b0, b1, Ink::Text, 2.2f);
        c.line(b1, b2, Ink::Text, 2.2f);
    }

    // Mouth (jaw_open + smile)
    const float mw = 0.024f + 0.006f * state.smile;
    const float sm_y = 0.008f * state.smile;
    const float j_drop = 0.022f * state.jaw_open;
    const Vec m_l = pf({mw, -0.036f + sm_y, 0.098f});
    const Vec m_r = pf({-mw, -0.036f + sm_y, 0.098f});
    const Vec m_up = pf({0.f, -0.031f, 0.110f});
    const Vec m_lo = pf({0.f, -0.041f - j_drop, 0.106f});
    const Vec lip_poly[4] = {m_r, m_up, m_l, m_lo};
    c.polyline(lip_poly, 4, Ink::Aqua, 1.8f, true);
}

}  // namespace avatar_one::ui
