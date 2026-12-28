// @component avatar-one-ui-viewport3d
// @purpose   3D studio floor grid, skeleton bones, velocity-colored joint splines, and footprint markers for SceneViewport3D.
// @depends   avatar-one-ui-core, gui, view, view3d
#include "avatar_one/scene_viewport_3d.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace avatar_one::ui {

void SceneViewport3D::updateAnalyticsOverlays(
    const PreviewClip& preview_clip,
    const PlaybackState& playback,
    const FaceGestureState& controls,
    ViewMode view_mode,
    int fidx) {
    if (!viewport_3d_) return;

    const bool show_analytics = (view_mode == ViewMode::Wireframe || view_mode == ViewMode::Contour);
    const float grid_alpha = (view_mode == ViewMode::JustMeshes) ? 0.25f : 0.55f;
    constexpr int kHalf = 4;
    constexpr float kStep = 0.45f;
    const float ext = static_cast<float>(kHalf) * kStep;
    const float ox = controls.treadmill_mode ? std::fmod(playback.treadmill_x, kStep) : 0.0f;
    const float oz = controls.treadmill_mode ? std::fmod(playback.treadmill_z, kStep) : 0.0f;
    std::vector<ithaca::view3d::Vec3> pts;
    std::vector<ithaca::view3d::Polyline3> lines;
    pts.reserve(static_cast<size_t>((2 * kHalf + 1) * 4));
    lines.reserve(static_cast<size_t>((2 * kHalf + 1) * 2));
    uint32_t lid = 1;
    std::vector<size_t> line_offsets;
    std::vector<size_t> line_counts;
    line_offsets.reserve(static_cast<size_t>((2 * kHalf + 1) * 2) + preview_clip.joint_splines.size() + preview_clip.edges.size());
    line_counts.reserve(static_cast<size_t>((2 * kHalf + 1) * 2) + preview_clip.joint_splines.size() + preview_clip.edges.size());
    for (int i = -kHalf; i <= kHalf; ++i) {
        const float ux = static_cast<float>(i) * kStep - ox;
        if (ux >= -ext && ux <= ext) {
            line_offsets.push_back(pts.size());
            line_counts.push_back(2);
            pts.push_back({ux, 0.0f, -ext});
            pts.push_back({ux, 0.0f, ext});
            lines.push_back({lid++, nullptr, 2, {0.26f, 0.34f, 0.44f, grid_alpha}, 1.0f, false, false});
        }
        const float uz = static_cast<float>(i) * kStep - oz;
        if (uz >= -ext && uz <= ext) {
            line_offsets.push_back(pts.size());
            line_counts.push_back(2);
            pts.push_back({-ext, 0.0f, uz});
            pts.push_back({ext, 0.0f, uz});
            lines.push_back({lid++, nullptr, 2, {0.26f, 0.34f, 0.44f, grid_alpha}, 1.0f, false, false});
        }
    }

    if (show_analytics && !preview_clip.empty() && !preview_clip.edges.empty()) {
        const int p_idx = std::clamp(playback.frame_index, 0, preview_clip.frameCount() - 1);
        const auto& pfr = preview_clip.frames[static_cast<size_t>(p_idx)];
        float shift_x = 0.0f, shift_z = 0.0f;
        if (controls.treadmill_mode) {
            mesh_clip_.frameCenterXZ(fidx, shift_x, shift_z);
        }
        const ithaca::view::Rgba bone_col = (view_mode == ViewMode::Wireframe)
                                                ? ithaca::view::Rgba{0.98f, 0.80f, 0.28f, 0.92f}
                                                : ithaca::view::Rgba{0.28f, 0.96f, 0.62f, 0.85f};
        for (const auto& e : preview_clip.edges) {
            if (e.first < 0 || e.second < 0) continue;
            if (static_cast<size_t>(e.first) >= pfr.joints.size() ||
                static_cast<size_t>(e.second) >= pfr.joints.size()) {
                continue;
            }
            const auto& ja = pfr.joints[static_cast<size_t>(e.first)];
            const auto& jb = pfr.joints[static_cast<size_t>(e.second)];
            line_offsets.push_back(pts.size());
            line_counts.push_back(2);
            pts.push_back({ja[0] - shift_x, ja[1], ja[2] - shift_z});
            pts.push_back({jb[0] - shift_x, jb[1], jb[2] - shift_z});
            lines.push_back({lid++, nullptr, 2, bone_col, 2.2f, false, true});
        }
    }

    if (show_analytics && !preview_clip.joint_splines.empty()) {
        float shift_x = 0.0f, shift_z = 0.0f;
        if (controls.treadmill_mode) {
            mesh_clip_.frameCenterXZ(fidx, shift_x, shift_z);
        }
        for (size_t si = 0; si < preview_clip.joint_splines.size(); ++si) {
            const auto& sp = preview_clip.joint_splines[si];
            const size_t n_pts = sp.points.size();
            if (n_pts < 2) continue;

            const float s_cur = (fidx >= 0 && static_cast<size_t>(fidx) < sp.smooth_strength.size())
                                    ? sp.smooth_strength[static_cast<size_t>(fidx)]
                                    : sp.mean_smooth;
            const float sc = std::clamp(s_cur, 0.0f, 1.0f);
            const float base_r = 0.98f - 0.10f * sc;
            const float base_g = 0.94f + 0.04f * sc;
            const float base_b = 0.96f + 0.04f * sc;
            const float base_a = 0.22f + 0.18f * sc;
            const float base_w = 1.3f + 0.6f * sc;

            const bool has_vc = (sp.vel_change.size() == n_pts);
            if (!has_vc) {
                line_offsets.push_back(pts.size());
                line_counts.push_back(n_pts);
                for (const auto& p3 : sp.points) {
                    pts.push_back({p3[0] - shift_x, p3[1], p3[2] - shift_z});
                }
                lines.push_back({lid++, nullptr, static_cast<uint32_t>(n_pts), {base_r, base_g, base_b, base_a}, base_w, false, false});
                continue;
            }

            size_t seg_start = 0;
            while (seg_start + 1 < n_pts) {
                const float vc0 = std::clamp(0.5f * (sp.vel_change[seg_start] + sp.vel_change[seg_start + 1]), 0.0f, 1.0f);
                if (vc0 < 0.08f) {
                    size_t seg_end = seg_start + 1;
                    while (seg_end + 1 < n_pts) {
                        const float vcn = std::clamp(0.5f * (sp.vel_change[seg_end] + sp.vel_change[seg_end + 1]), 0.0f, 1.0f);
                        if (vcn >= 0.08f) break;
                        ++seg_end;
                    }
                    const size_t cnt = seg_end - seg_start + 1;
                    line_offsets.push_back(pts.size());
                    line_counts.push_back(cnt);
                    for (size_t k = seg_start; k <= seg_end; ++k) {
                        const auto& p3 = sp.points[k];
                        pts.push_back({p3[0] - shift_x, p3[1], p3[2] - shift_z});
                    }
                    lines.push_back({lid++, nullptr, static_cast<uint32_t>(cnt), {base_r, base_g, base_b, base_a}, base_w, false, false});
                    seg_start = seg_end;
                } else {
                    const float t_red = std::clamp((vc0 - 0.08f) / 0.72f, 0.0f, 1.0f);
                    const float cr = base_r + (1.00f - base_r) * t_red;
                    const float cg = base_g + (0.14f - base_g) * t_red;
                    const float cb = base_b + (0.12f - base_b) * t_red;
                    const float ca = base_a + (0.90f - base_a) * t_red;
                    const float lw = base_w + 1.8f * t_red;
                    line_offsets.push_back(pts.size());
                    line_counts.push_back(2);
                    const auto& pa = sp.points[seg_start];
                    const auto& pb = sp.points[seg_start + 1];
                    pts.push_back({pa[0] - shift_x, pa[1], pa[2] - shift_z});
                    pts.push_back({pb[0] - shift_x, pb[1], pb[2] - shift_z});
                    lines.push_back({lid++, nullptr, 2, {cr, cg, cb, ca}, lw, false, false});
                    ++seg_start;
                }
            }
        }
    }
    for (size_t i = 0; i < lines.size(); ++i) {
        lines[i].points = pts.data() + line_offsets[i];
        lines[i].count = static_cast<uint32_t>(line_counts[i]);
    }
    viewport_3d_->setPolylines(lines.data(), lines.size());

    std::vector<ithaca::view3d::PointMarker> fp_markers;
    if (show_analytics && !preview_clip.footprints.empty()) {
        const float cx = controls.treadmill_mode ? 0.0f : preview_clip.center_x;
        const float cz = controls.treadmill_mode ? 0.0f : preview_clip.center_z;
        fp_markers.reserve(preview_clip.footprints.size());
        uint32_t pid = 100;
        for (const auto& fm : preview_clip.footprints) {
            ithaca::view3d::PointMarker pm;
            pm.id = pid++;
            pm.position = {fm.x - cx - ox, 0.006f, fm.z - cz - oz};
            if (fm.slip_mm > 15.0f) {
                pm.color = {0.95f, 0.25f, 0.28f, 0.95f};
            } else if (fm.foot == 0) {
                pm.color = {0.20f, 0.85f, 0.80f, 0.90f};
            } else {
                pm.color = {0.98f, 0.72f, 0.22f, 0.90f};
            }
            pm.size_px = (std::abs(fm.frame - playback.frame_index) <= 2) ? 11.0f : 7.0f;
            pm.locked = true;
            fp_markers.push_back(pm);
        }
    }
    viewport_3d_->setPoints(fp_markers.data(), fp_markers.size(), ithaca::view3d::Occluded::Dim);
}

}  // namespace avatar_one::ui
