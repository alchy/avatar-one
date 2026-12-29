// @component avatar-fit-head-editor
// @purpose   Real-time 60fps C++ inner mandrel cylinder collision, Fourier circumferential neck splines, and cross-mesh seam weld lock.
// @depends   avatar-one-ui-core, gui, view, view3d
#include "avatar_one/head_fit_app.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <utility>

namespace avatar_one::ui {

using namespace ithaca::view;
using namespace ithaca::view3d;

void HeadFitEditorApp::buildMandrelTopology() {
    mandrel_pos_.resize(static_cast<size_t>(kMandrelSegs * kMandrelRings * 3), 0.f);
    mandrel_tris_.clear();
    mandrel_tris_.reserve(static_cast<size_t>((kMandrelRings - 1) * kMandrelSegs * 6));
    for (int r = 0; r < kMandrelRings - 1; ++r) {
        for (int s = 0; s < kMandrelSegs; ++s) {
            const uint32_t s2 = static_cast<uint32_t>((s + 1) % kMandrelSegs);
            const uint32_t a = static_cast<uint32_t>(r * kMandrelSegs + s);
            const uint32_t b = static_cast<uint32_t>(r * kMandrelSegs) + s2;
            const uint32_t c = static_cast<uint32_t>((r + 1) * kMandrelSegs) + s2;
            const uint32_t d = static_cast<uint32_t>((r + 1) * kMandrelSegs + s);
            mandrel_tris_.push_back(a);
            mandrel_tris_.push_back(b);
            mandrel_tris_.push_back(c);
            mandrel_tris_.push_back(a);
            mandrel_tris_.push_back(c);
            mandrel_tris_.push_back(d);
        }
    }
    updateMandrelVertices();
    MeshView mv;
    mv.positions = mandrel_pos_.data();
    mv.vertex_count = mandrel_pos_.size() / 3;
    mv.triangles = mandrel_tris_.data();
    mv.triangle_count = mandrel_tris_.size() / 3;
    MeshStyle st;
    st.shading = Shading::Unlit;
    st.color = {1.0f, 0.68f, 0.18f, 0.24f};
    st.alpha_blend = true;
    st.surface = true;
    st.wireframe = true;
    st.wire_color = {1.0f, 0.78f, 0.28f, 0.85f};
    st.wire_width_px = 1.2f;
    auto added = viewport_->addMesh(mv, st);
    if (added.ok()) {
        mandrel_layer_ = added.value();
        viewport_->setVisible(mandrel_layer_, show_mandrel_ && mandrel_radius_mm_ > 1.f);
    }
}

void HeadFitEditorApp::spineBasis(HeadFitVec3f& a, HeadFitVec3f& e1, HeadFitVec3f& e2) const {
    a = normalize3(metrics_.neck_axis);
    const HeadFitVec3f fwd{0.f, 0.f, 1.f};
    e1 = normalize3(fwd - a * dot3(fwd, a));
    e2 = cross3(a, e1);
}

void HeadFitEditorApp::updateMandrelVertices() {
    HeadFitVec3f a, e1, e2;
    spineBasis(a, e1, e2);
    const float r_m = std::max(0.015f, mandrel_radius_mm_ * 1e-3f);
    const float h_m = std::max(0.010f, mandrel_half_h_mm_ * 1e-3f);
    const HeadFitVec3f o = metrics_.neck_origin;
    for (int r = 0; r < kMandrelRings; ++r) {
        const float frac = static_cast<float>(r) / static_cast<float>(kMandrelRings - 1);
        const float z = -h_m + 2.f * h_m * frac;
        for (int s = 0; s < kMandrelSegs; ++s) {
            const float th = (2.f * 3.14159265f * static_cast<float>(s)) / static_cast<float>(kMandrelSegs);
            const HeadFitVec3f p = o + a * z + e1 * (r_m * std::cos(th)) + e2 * (r_m * std::sin(th));
            const size_t idx = static_cast<size_t>((r * kMandrelSegs + s) * 3);
            mandrel_pos_[idx + 0] = p.x;
            mandrel_pos_[idx + 1] = p.y;
            mandrel_pos_[idx + 2] = p.z;
        }
    }
    if (mandrel_layer_ != 0) {
        (void)viewport_->updatePositions(mandrel_layer_, mandrel_pos_.data(), mandrel_pos_.size() / 3);
        viewport_->setVisible(mandrel_layer_, show_mandrel_ && mandrel_radius_mm_ > 1.f);
    }
}

void HeadFitEditorApp::buildNeckAdjacency(const MeshClip& clip, std::vector<std::vector<uint32_t>>& adj) {
    const size_t nv = clip.vertexCount();
    adj.assign(nv, {});
    const auto& tris = clip.triangles();
    for (size_t i = 0; i + 2 < tris.size(); i += 3) {
        const uint32_t u = tris[i], v = tris[i + 1], w = tris[i + 2];
        if (u < nv && v < nv && w < nv) {
            adj[u].push_back(v); adj[u].push_back(w);
            adj[v].push_back(u); adj[v].push_back(w);
            adj[w].push_back(u); adj[w].push_back(v);
        }
    }
    for (auto& nb : adj) {
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }
}

void HeadFitEditorApp::buildWeldGroups() {
    weld_groups_.clear();
    struct KeyHash {
        size_t operator()(const std::array<int64_t, 3>& k) const noexcept {
            return static_cast<size_t>(k[0] * 73856093LL ^ k[1] * 19349663LL ^ k[2] * 83492791LL);
        }
    };
    std::unordered_map<std::array<int64_t, 3>, std::vector<WeldRef>, KeyHash> buckets;
    auto addMesh = [&](const std::vector<float>& pos, bool is_head) {
        const size_t nv = pos.size() / 3;
        for (size_t i = 0; i < nv; ++i) {
            const std::array<int64_t, 3> key{
                static_cast<int64_t>(std::llround(pos[3 * i + 0] * 20000.0)),
                static_cast<int64_t>(std::llround(pos[3 * i + 1] * 20000.0)),
                static_cast<int64_t>(std::llround(pos[3 * i + 2] * 20000.0)),
            };
            buckets[key].push_back({is_head, static_cast<uint32_t>(i)});
        }
    };
    addMesh(body_base_pos_, false);
    addMesh(head_base_pos_, true);
    for (auto& kv : buckets) {
        if (kv.second.size() >= 2) {
            weld_groups_.push_back(std::move(kv.second));
        }
    }
}

void HeadFitEditorApp::enforceWeldLock() {
    rt_max_seam_gap_mm_ = 0.f;
    for (const auto& grp : weld_groups_) {
        float sx = 0.f, sy = 0.f, sz = 0.f;
        int valid_n = 0;
        for (size_t a = 0; a < grp.size(); ++a) {
            const auto& ra = grp[a];
            const auto& pa = ra.is_head ? head_pos_ : body_pos_;
            if (3 * static_cast<size_t>(ra.idx) + 2 >= pa.size()) continue;
            const HeadFitVec3f va{pa[3 * ra.idx + 0], pa[3 * ra.idx + 1], pa[3 * ra.idx + 2]};
            sx += va.x;
            sy += va.y;
            sz += va.z;
            ++valid_n;
            for (size_t b = a + 1; b < grp.size(); ++b) {
                const auto& rb = grp[b];
                const auto& pb = rb.is_head ? head_pos_ : body_pos_;
                if (3 * static_cast<size_t>(rb.idx) + 2 >= pb.size()) continue;
                const HeadFitVec3f vb{pb[3 * rb.idx + 0], pb[3 * rb.idx + 1], pb[3 * rb.idx + 2]};
                rt_max_seam_gap_mm_ = std::max(rt_max_seam_gap_mm_, norm3(va - vb) * 1000.f);
            }
        }
        if (valid_n == 0) continue;
        const float inv = 1.f / static_cast<float>(valid_n);
        const float mx = sx * inv, my = sy * inv, mz = sz * inv;
        for (const auto& r : grp) {
            auto& p = r.is_head ? head_pos_ : body_pos_;
            if (3 * static_cast<size_t>(r.idx) + 2 >= p.size()) continue;
            p[3 * r.idx + 0] = mx;
            p[3 * r.idx + 1] = my;
            p[3 * r.idx + 2] = mz;
        }
    }
}

void HeadFitEditorApp::applyRealtimeDeform() {
    updateMandrelVertices();
    if (body_base_pos_.empty() && head_base_pos_.empty()) return;

    HeadFitVec3f a, e1, e2;
    spineBasis(a, e1, e2);
    const HeadFitVec3f o = metrics_.neck_origin;
    const float r_cyl = mandrel_radius_mm_ * 1e-3f;
    const float h_half = std::max(0.008f, mandrel_half_h_mm_ * 1e-3f);
    const float fall = std::max(0.004f, mandrel_falloff_mm_ * 1e-3f);
    const float z_lim = h_half + fall;

    const float s_cyl = std::clamp(mandrel_softness_, 0.f, 0.98f);
    const float k_spl = std::clamp(spline_stiffness_, 0.f, 1.f);
    const float push_ratio = (1.f - s_cyl) / std::max((1.f - s_cyl) + 0.85f * k_spl * s_cyl, 1e-4f);

    rt_colliding_verts_ = 0;
    rt_max_push_mm_ = 0.f;
    neck_markers_.clear();

    auto pushWithMandrel = [&](const std::vector<float>& base_pos,
                               std::vector<float>& out_pos,
                               std::vector<uint8_t>& in_zone,
                               std::vector<uint8_t>& hit_mask) {
        out_pos = base_pos;
        const size_t nv = base_pos.size() / 3;
        in_zone.assign(nv, 0);
        hit_mask.assign(nv, 0);
        for (size_t i = 0; i < nv; ++i) {
            const HeadFitVec3f p{out_pos[3 * i], out_pos[3 * i + 1], out_pos[3 * i + 2]};
            const HeadFitVec3f d = p - o;
            const float z = dot3(d, a);
            const float az = std::abs(z);
            if (az > z_lim + 0.015f) continue;
            const float cx = dot3(d, e1);
            const float cy = dot3(d, e2);
            const float rho = std::hypot(cx, cy);
            if (rho > 0.115f || rho < 1e-5f) continue;

            in_zone[i] = 1;
            if (r_cyl > 0.001f && az < z_lim) {
                float w = 1.f;
                if (az > h_half) {
                    const float t = std::clamp((az - h_half) / fall, 0.f, 1.f);
                    const float u = 1.f - t * t;
                    w = u * u;
                }
                const float excess = r_cyl - rho;
                if (excess > 0.f && w > 0.f) {
                    const float push = excess * w * push_ratio;
                    const float scale = (rho + push) / rho;
                    const HeadFitVec3f pn = o + a * z + e1 * (cx * scale) + e2 * (cy * scale);
                    out_pos[3 * i + 0] = pn.x;
                    out_pos[3 * i + 1] = pn.y;
                    out_pos[3 * i + 2] = pn.z;
                    hit_mask[i] = 1;
                    ++rt_colliding_verts_;
                    rt_max_push_mm_ = std::max(rt_max_push_mm_, push * 1000.f);
                }
            }
        }
    };

    std::vector<uint8_t> body_in, body_hit, head_in, head_hit;
    if (!body_base_pos_.empty()) pushWithMandrel(body_base_pos_, body_pos_, body_in, body_hit);
    if (!head_base_pos_.empty()) pushWithMandrel(head_base_pos_, head_pos_, head_in, head_hit);

    std::array<float, kSplineRings> ring_z{};
    std::array<std::array<float, kSplineBins>, kSplineRings> ring_r{};
    std::array<std::array<float, kSplineBins>, kSplineRings> ring_w{};
    for (int kr = 0; kr < kSplineRings; ++kr) {
        const float f = static_cast<float>(kr) / static_cast<float>(kSplineRings - 1);
        ring_z[kr] = -h_half + 2.f * h_half * f;
        ring_r[kr].fill(0.f);
        ring_w[kr].fill(0.f);
    }
    const float z_band = std::max(0.006f, (2.f * h_half) / static_cast<float>(kSplineRings - 1) * 0.85f);

    auto accumRings = [&](const std::vector<float>& pos, const std::vector<uint8_t>& in_z) {
        const size_t nv = pos.size() / 3;
        for (size_t i = 0; i < nv; ++i) {
            if (!in_z[i]) continue;
            const HeadFitVec3f d = HeadFitVec3f{pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]} - o;
            const float z = dot3(d, a);
            const float cx = dot3(d, e1), cy = dot3(d, e2);
            const float rho = std::hypot(cx, cy);
            float th = std::atan2(cy, cx);
            if (th < 0.f) th += 2.f * 3.14159265f;
            const int bi = std::clamp(static_cast<int>(th / (2.f * 3.14159265f) * kSplineBins) % kSplineBins, 0, kSplineBins - 1);
            for (int kr = 0; kr < kSplineRings; ++kr) {
                const float dz = std::abs(z - ring_z[kr]);
                if (dz < z_band) {
                    const float wz = 1.f - dz / z_band;
                    ring_r[kr][bi] += rho * wz;
                    ring_w[kr][bi] += wz;
                }
            }
        }
    };
    if (!body_pos_.empty()) accumRings(body_pos_, body_in);
    if (!head_pos_.empty()) accumRings(head_pos_, head_in);

    const int fourier_k = std::max(2, static_cast<int>(std::round(7.f - 4.f * k_spl)));
    for (int kr = 0; kr < kSplineRings; ++kr) {
        float mean_r = 0.f;
        int cnt = 0;
        for (int b = 0; b < kSplineBins; ++b) {
            if (ring_w[kr][b] > 1e-5f) {
                ring_r[kr][b] /= ring_w[kr][b];
                mean_r += ring_r[kr][b];
                ++cnt;
            }
        }
        if (cnt == 0) mean_r = 0.042f;
        else mean_r /= static_cast<float>(cnt);
        for (int b = 0; b < kSplineBins; ++b) {
            if (ring_w[kr][b] <= 1e-5f) ring_r[kr][b] = mean_r;
        }
        std::array<float, kSplineBins> sm{};
        sm.fill(mean_r);
        for (int h = 1; h <= fourier_k; ++h) {
            float ac = 0.f, as = 0.f;
            for (int b = 0; b < kSplineBins; ++b) {
                const float th = (2.f * 3.14159265f * (b + 0.5f)) / static_cast<float>(kSplineBins);
                ac += ring_r[kr][b] * std::cos(h * th);
                as += ring_r[kr][b] * std::sin(h * th);
            }
            ac *= (2.f / static_cast<float>(kSplineBins));
            as *= (2.f / static_cast<float>(kSplineBins));
            const float damp = 1.f / (1.f + k_spl * 0.45f * static_cast<float>(h * h));
            for (int b = 0; b < kSplineBins; ++b) {
                const float th = (2.f * 3.14159265f * (b + 0.5f)) / static_cast<float>(kSplineBins);
                sm[b] += damp * (ac * std::cos(h * th) + as * std::sin(h * th));
            }
        }
        ring_r[kr] = sm;
    }

    auto evalCircumfSpline = [&](float z, float th) -> float {
        if (th < 0.f) th += 2.f * 3.14159265f;
        const float fb = th / (2.f * 3.14159265f) * static_cast<float>(kSplineBins) - 0.5f;
        int b0 = static_cast<int>(std::floor(fb));
        const float tb = fb - static_cast<float>(b0);
        b0 = ((b0 % kSplineBins) + kSplineBins) % kSplineBins;
        const int b1 = (b0 + 1) % kSplineBins;

        const float fz = std::clamp((z + h_half) / std::max(2.f * h_half, 1e-4f), 0.f, 1.f) * static_cast<float>(kSplineRings - 1);
        const int r0 = std::clamp(static_cast<int>(std::floor(fz)), 0, kSplineRings - 1);
        const int r1 = std::min(r0 + 1, kSplineRings - 1);
        const float tz = fz - static_cast<float>(r0);

        const float v0 = ring_r[r0][b0] * (1.f - tb) + ring_r[r0][b1] * tb;
        const float v1 = ring_r[r1][b0] * (1.f - tb) + ring_r[r1][b1] * tb;
        return v0 * (1.f - tz) + v1 * tz;
    };

    auto finalizeLayer = [&](std::vector<float>& out_pos,
                             const std::vector<uint8_t>& in_zone,
                             const std::vector<uint8_t>& hit_mask,
                             const std::vector<std::vector<uint32_t>>& adj,
                             LayerId layer_id) {
        if (out_pos.empty() || layer_id == 0) return;
        const size_t nv = out_pos.size() / 3;

        if (k_spl > 0.01f) {
            const float pull = 0.68f * k_spl;
            for (size_t i = 0; i < nv; ++i) {
                if (!in_zone[i]) continue;
                const HeadFitVec3f p{out_pos[3 * i], out_pos[3 * i + 1], out_pos[3 * i + 2]};
                const HeadFitVec3f d = p - o;
                const float z = dot3(d, a);
                const float az = std::abs(z);
                if (az >= z_lim) continue;
                const float cx = dot3(d, e1), cy = dot3(d, e2);
                const float rho = std::hypot(cx, cy);
                if (rho < 1e-5f) continue;
                float w = 1.f;
                if (az > h_half) {
                    const float t = std::clamp((az - h_half) / fall, 0.f, 1.f);
                    const float u = 1.f - t * t;
                    w = u * u;
                }
                const float r_target = evalCircumfSpline(z, std::atan2(cy, cx));
                const float r_new = rho + (r_target - rho) * (pull * w);
                const float sc = r_new / rho;
                const HeadFitVec3f pn = o + a * z + e1 * (cx * sc) + e2 * (cy * sc);
                out_pos[3 * i + 0] = pn.x;
                out_pos[3 * i + 1] = pn.y;
                out_pos[3 * i + 2] = pn.z;
            }
        }

        const int iters = static_cast<int>(rt_smooth_iters_ + 0.5f);
        if (iters > 0 && adj.size() == nv) {
            std::vector<float> tmp = out_pos;
            for (int it = 0; it < iters; ++it) {
                for (size_t i = 0; i < nv; ++i) {
                    if (!in_zone[i] || adj[i].empty()) continue;
                    const HeadFitVec3f p{out_pos[3 * i], out_pos[3 * i + 1], out_pos[3 * i + 2]};
                    const float az = std::abs(dot3(p - o, a));
                    if (az >= z_lim) continue;
                    float w_sm = 0.42f;
                    if (az > h_half) {
                        const float t = std::clamp((az - h_half) / fall, 0.f, 1.f);
                        const float u = 1.f - t * t;
                        w_sm *= (u * u);
                    }
                    HeadFitVec3f avg{0.f, 0.f, 0.f};
                    for (uint32_t j : adj[i]) {
                        avg.x += out_pos[3 * j];
                        avg.y += out_pos[3 * j + 1];
                        avg.z += out_pos[3 * j + 2];
                    }
                    avg = avg * (1.f / static_cast<float>(adj[i].size()));
                    HeadFitVec3f pn = p + (avg - p) * w_sm;
                    if (r_cyl > 0.001f && s_cyl < 0.95f) {
                        const HeadFitVec3f dn = pn - o;
                        const float zn = dot3(dn, a);
                        const float cxn = dot3(dn, e1), cyn = dot3(dn, e2);
                        const float rhon = std::hypot(cxn, cyn);
                        float wz = 1.f;
                        if (std::abs(zn) > h_half) {
                            const float t = std::clamp((std::abs(zn) - h_half) / fall, 0.f, 1.f);
                            const float u = 1.f - t * t;
                            wz = u * u;
                        }
                        const float r_min = r_cyl * wz * push_ratio;
                        if (rhon > 1e-5f && rhon < r_min) {
                            const float sc = r_min / rhon;
                            pn = o + a * zn + e1 * (cxn * sc) + e2 * (cyn * sc);
                        }
                    }
                    tmp[3 * i + 0] = pn.x;
                    tmp[3 * i + 1] = pn.y;
                    tmp[3 * i + 2] = pn.z;
                }
                out_pos.swap(tmp);
            }
        }

        (void)viewport_->updatePositions(layer_id, out_pos.data(), nv);

        if (show_vertices_) {
            for (size_t i = 0; i < nv; ++i) {
                if (!in_zone[i]) continue;
                if (!hit_mask[i] && (i % 2 != 0)) continue;
                PointMarker pm;
                pm.id = static_cast<uint32_t>(neck_markers_.size() + 1);
                pm.position = {out_pos[3 * i], out_pos[3 * i + 1], out_pos[3 * i + 2]};
                pm.color = hit_mask[i] ? Rgba{1.0f, 0.52f, 0.15f, 1.0f} : Rgba{0.30f, 0.88f, 0.96f, 0.90f};
                pm.size_px = hit_mask[i] ? 5.5f : 3.8f;
                pm.locked = true;
                neck_markers_.push_back(pm);
            }
        }
    };

    if (!body_pos_.empty()) finalizeLayer(body_pos_, body_in, body_hit, body_adj_, body_layer_);
    if (!head_pos_.empty()) finalizeLayer(head_pos_, head_in, head_hit, head_adj_, head_layer_);

    enforceWeldLock();
    if (!body_pos_.empty() && body_layer_ != 0) {
        (void)viewport_->updatePositions(body_layer_, body_pos_.data(), body_pos_.size() / 3);
    }
    if (!head_pos_.empty() && head_layer_ != 0) {
        (void)viewport_->updatePositions(head_layer_, head_pos_.data(), head_pos_.size() / 3);
    }

    spline_pts_storage_.clear();
    spline_polylines_.clear();
    if (show_splines_) {
        spline_pts_storage_.resize(kSplineRings);
        spline_polylines_.reserve(kSplineRings);
        for (int kr = 0; kr < kSplineRings; ++kr) {
            auto& pts = spline_pts_storage_[kr];
            pts.resize(kSplineBins);
            for (int b = 0; b < kSplineBins; ++b) {
                const float th = (2.f * 3.14159265f * (b + 0.5f)) / static_cast<float>(kSplineBins);
                const float r_draw = ring_r[kr][b] + 0.0008f;
                const HeadFitVec3f p = o + a * ring_z[kr] + e1 * (r_draw * std::cos(th)) + e2 * (r_draw * std::sin(th));
                pts[b] = {p.x, p.y, p.z};
            }
            Polyline3 pl;
            pl.id = static_cast<uint32_t>(100 + kr);
            pl.points = pts.data();
            pl.count = pts.size();
            pl.color = {0.25f + 0.72f * k_spl, 0.92f - 0.52f * k_spl, 0.96f, 0.95f};
            pl.width_px = 1.8f + 1.4f * k_spl;
            pl.closed = true;
            pl.on_top = !hide_back_verts_;
            spline_polylines_.push_back(pl);
        }
        viewport_->setPolylines(spline_polylines_.data(), spline_polylines_.size());
    } else {
        viewport_->setPolylines(nullptr, 0);
    }

    refreshPointMarkers();
}

void HeadFitEditorApp::refreshPointMarkers() {
    if (!show_vertices_ || neck_markers_.empty()) {
        viewport_->setPoints(nullptr, 0, Occluded::Hide);
        return;
    }
    viewport_->setPoints(
        neck_markers_.data(),
        neck_markers_.size(),
        hide_back_verts_ ? Occluded::Hide : Occluded::Show);
}

}  // namespace avatar_one::ui
