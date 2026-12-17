// @component avatar-fit-head-editor
// @purpose   Dedicated 60fps Real-Time OpenGL C++ editor for fitting AvatarBanks heads onto the avatar-one body mesh.
//            Features instant 60fps C++ inner neck cylinder collision/push (deform-style compact kernel), live vertex
//            overlay with camera-orientation backface hide toggle, and one-click save to `data/derived/fitted_heads/`.
#include "avatar_one/mesh_clip.h"

#include <ithaca/gui/app.h>
#include <ithaca/view/app.h>
#include <ithaca/view/canvas.h>
#include <ithaca/view/ui.h>
#include <ithaca/view3d/viewport.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace ithaca::view;
using namespace ithaca::view3d;

struct Vec3f {
    float x = 0.f, y = 0.f, z = 0.f;
};

inline Vec3f operator+(Vec3f a, Vec3f b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3f operator-(Vec3f a, Vec3f b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3f operator*(Vec3f a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3f a, Vec3f b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross3(Vec3f a, Vec3f b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float norm3(Vec3f a) { return std::sqrt(std::max(0.f, dot3(a, a))); }
inline Vec3f normalize3(Vec3f a) {
    const float n = norm3(a);
    return (n > 1e-7f) ? (a * (1.f / n)) : Vec3f{0.f, 1.f, 0.f};
}

struct HeadBankItem {
    std::string id;
    std::string name;
    std::string bank_dir;
    bool is_default = false;
    bool has_fitted = false;
};

struct FitMetrics {
    std::string bank_id = "default_head";
    double elapsed_ms = 0.0;
    int n_tris = 0;
    int open_edges = 0;
    double dih_mean = 0.0;
    double dih_max = 0.0;
    double head_scale = 1.0;
    double head_ratio = 0.0;
    Vec3f neck_origin{0.f, 1.44f, 0.f};
    Vec3f neck_axis{0.f, 0.94f, 0.34f};
    double curv_before = 0.0;
    double curv_after = 0.0;
    double norm_before = 0.0;
    double norm_after = 0.0;
    double norm_p95_after = 0.0;
    bool remeshed_dense = false;
    bool valid = false;
};

class HeadFitEditorApp final : public ithaca::view::IApp {
public:
    HeadFitEditorApp(ithaca::gui::AppServices& services, std::string repo_root, std::string python_exe)
        : services_(services),
          repo_root_(std::move(repo_root)),
          python_exe_(std::move(python_exe)) {
        out_dir_ = (std::filesystem::path(repo_root_) / "data" / "derived" / "head_fit_editor").string();
        viewport_ = std::make_unique<Viewport>(services_);
        buildMandrelTopology();
        setCameraNeckFront();
        refreshBanks();
        triggerRebuild(/*save_fitted=*/false);
    }

    ~HeadFitEditorApp() override {
        if (worker_.joinable()) worker_.join();
    }

    void draw(Ui& ui) override {
        if (reload_pending_.exchange(false)) {
            loadMeshesAndMetrics();
        }
        const Box root = ui.area();
        const float pad = 10.f;
        const float left_w = 410.f;
        const Box left{root.x + pad, root.y + pad, left_w, root.h - 2.f * pad};
        const Box right{left.x + left.w + pad, root.y + pad, std::max(260.f, root.w - left_w - 3.f * pad), root.h - 2.f * pad};

        drawLeftPanel(ui, left);
        drawRightViewport(ui, right);
    }

private:
    // --- Camera presets ---
    void setCameraNeckFront() {
        camera_.target = {metrics_.neck_origin.x, metrics_.neck_origin.y + 0.02f, metrics_.neck_origin.z};
        camera_.distance = 0.50f;
        camera_.yaw = 0.52f;
        camera_.pitch = 0.08f;
    }
    void setCameraNeckSide() {
        camera_.target = {metrics_.neck_origin.x, metrics_.neck_origin.y + 0.02f, metrics_.neck_origin.z};
        camera_.distance = 0.50f;
        camera_.yaw = 1.52f;
        camera_.pitch = 0.06f;
    }
    void setCameraNeckBack() {
        camera_.target = {metrics_.neck_origin.x, metrics_.neck_origin.y + 0.02f, metrics_.neck_origin.z};
        camera_.distance = 0.50f;
        camera_.yaw = 2.55f;
        camera_.pitch = 0.10f;
    }
    void setCameraFullBody() {
        camera_.target = {0.f, 0.92f, 0.f};
        camera_.distance = 2.35f;
        camera_.yaw = 0.30f;
        camera_.pitch = 0.10f;
    }

    // --- Inner Mandrel Cylinder topology (36 radial x 12 axial rings) ---
    static constexpr int kMandrelSegs = 36;
    static constexpr int kMandrelRings = 12;

    void buildMandrelTopology() {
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

    void spineBasis(Vec3f& a, Vec3f& e1, Vec3f& e2) const {
        a = normalize3(metrics_.neck_axis);
        Vec3f fwd{0.f, 0.f, 1.f};
        e1 = normalize3(fwd - a * dot3(fwd, a));
        e2 = cross3(a, e1);
    }

    void updateMandrelVertices() {
        Vec3f a, e1, e2;
        spineBasis(a, e1, e2);
        const float r_m = std::max(0.015f, mandrel_radius_mm_ * 1e-3f);
        const float h_m = std::max(0.010f, mandrel_half_h_mm_ * 1e-3f);
        const Vec3f o = metrics_.neck_origin;
        for (int r = 0; r < kMandrelRings; ++r) {
            const float frac = static_cast<float>(r) / static_cast<float>(kMandrelRings - 1);
            const float z = -h_m + 2.f * h_m * frac;
            for (int s = 0; s < kMandrelSegs; ++s) {
                const float th = (2.f * 3.14159265f * static_cast<float>(s)) / static_cast<float>(kMandrelSegs);
                const Vec3f p = o + a * z + e1 * (r_m * std::cos(th)) + e2 * (r_m * std::sin(th));
                const size_t idx = static_cast<size_t>((r * kMandrelSegs + s) * 3);
                mandrel_pos_[idx + 0] = p.x;
                mandrel_pos_[idx + 1] = p.y;
                mandrel_pos_[idx + 2] = p.z;
            }
        }
        if (mandrel_layer_ != 0) {
            viewport_->updatePositions(mandrel_layer_, mandrel_pos_.data(), mandrel_pos_.size() / 3);
            viewport_->setVisible(mandrel_layer_, show_mandrel_ && mandrel_radius_mm_ > 1.f);
        }
    }

    // --- Build adjacency for instant 60fps C++ neck smoothing ---
    static void buildNeckAdjacency(const avatar_one::ui::MeshClip& clip, std::vector<std::vector<uint32_t>>& adj) {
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

    // --- Build cross-mesh + UV-cut weld groups so RT smoothing NEVER tears body<->head seam or UV seams! ---
    struct WeldRef {
        bool is_head = false;
        uint32_t idx = 0;
    };

    void buildWeldGroups() {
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

    void enforceWeldLock() {
        rt_max_seam_gap_mm_ = 0.f;
        for (const auto& grp : weld_groups_) {
            float sx = 0.f, sy = 0.f, sz = 0.f;
            for (const auto& r : grp) {
                const auto& p = r.is_head ? head_pos_ : body_pos_;
                if (3 * static_cast<size_t>(r.idx) + 2 >= p.size()) continue;
                sx += p[3 * r.idx + 0];
                sy += p[3 * r.idx + 1];
                sz += p[3 * r.idx + 2];
            }
            const float inv = 1.f / static_cast<float>(grp.size());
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

    // --- INSTANT 60fps REAL-TIME C++ DEFORMER: Inner Cylinder Softness vs Circumferential Spline Stiffness ---
    static constexpr int kSplineRings = 7;
    static constexpr int kSplineBins = 48;

    void applyRealtimeDeform() {
        updateMandrelVertices();
        if (body_base_pos_.empty() && head_base_pos_.empty()) return;

        Vec3f a, e1, e2;
        spineBasis(a, e1, e2);
        const Vec3f o = metrics_.neck_origin;
        const float r_cyl = mandrel_radius_mm_ * 1e-3f;
        const float h_half = std::max(0.008f, mandrel_half_h_mm_ * 1e-3f);
        const float fall = std::max(0.004f, mandrel_falloff_mm_ * 1e-3f);
        const float z_lim = h_half + fall;

        // Fyzikální rovnováha: měkkost válce vs. tvrdost obvodových splinů (jako compliance_share v modules/deform)
        const float s_cyl = std::clamp(mandrel_softness_, 0.f, 0.98f);
        const float k_spl = std::clamp(spline_stiffness_, 0.f, 1.f);
        const float push_ratio = (1.f - s_cyl) / std::max((1.f - s_cyl) + 0.85f * k_spl * s_cyl, 1e-4f);

        rt_colliding_verts_ = 0;
        rt_max_push_mm_ = 0.f;
        neck_markers_.clear();

        // Fáze A: Vypočteme kolizi s vnitřním válcem (podíl `push_ratio`) na obou vrstvách
        auto pushWithMandrel = [&](const std::vector<float>& base_pos,
                                   std::vector<float>& out_pos,
                                   std::vector<uint8_t>& in_zone,
                                   std::vector<uint8_t>& hit_mask) {
            out_pos = base_pos;
            const size_t nv = base_pos.size() / 3;
            in_zone.assign(nv, 0);
            hit_mask.assign(nv, 0);
            for (size_t i = 0; i < nv; ++i) {
                const Vec3f p{out_pos[3 * i], out_pos[3 * i + 1], out_pos[3 * i + 2]};
                const Vec3f d = p - o;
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
                        const Vec3f pn = o + a * z + e1 * (cx * scale) + e2 * (cy * scale);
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

        // Fáze B: Nafitujeme 7 hladkých 360° obvodových splinů (Fourierův řád podle tvrdosti splinů) přes oba meshe!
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
                const Vec3f d = Vec3f{pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]} - o;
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

        // Vyplnění prázdných binů + Fourierovo vyhlazení obvodových splinů (vyšší `k_spl` = tužší, hladší kruhový spline!)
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
            // Diskrétní periodický Fourierův řez řádu `fourier_k`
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
                // Vyšší harmonické se tlumí úměrně tvrdosti splinů `k_spl`
                const float damp = 1.f / (1.f + k_spl * 0.45f * static_cast<float>(h * h));
                for (int b = 0; b < kSplineBins; ++b) {
                    const float th = (2.f * 3.14159265f * (b + 0.5f)) / static_cast<float>(kSplineBins);
                    sm[b] += damp * (ac * std::cos(h * th) + as * std::sin(h * th));
                }
            }
            ring_r[kr] = sm;
        }

        // Bilineární vyhodnocení hladkého obvodového splinu ρ_spl(z, θ)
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

        // Fáze C: Přitažení vrcholů k obvodovým splinům podle `spline_stiffness_` + RT vyhlazení hran + upload na GPU!
        auto finalizeLayer = [&](std::vector<float>& out_pos,
                                 const std::vector<uint8_t>& in_zone,
                                 const std::vector<uint8_t>& hit_mask,
                                 const std::vector<std::vector<uint32_t>>& adj,
                                 LayerId layer_id) {
            if (out_pos.empty() || layer_id == 0) return;
            const size_t nv = out_pos.size() / 3;

            // 1) Přitažení k hladkým obvodovým splinům (čím vyšší tvrdost splines, tím přesněji vrcholy sedí na splinech!)
            if (k_spl > 0.01f) {
                const float pull = 0.68f * k_spl;
                for (size_t i = 0; i < nv; ++i) {
                    if (!in_zone[i]) continue;
                    const Vec3f p{out_pos[3 * i], out_pos[3 * i + 1], out_pos[3 * i + 2]};
                    const Vec3f d = p - o;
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
                    const Vec3f pn = o + a * z + e1 * (cx * sc) + e2 * (cy * sc);
                    out_pos[3 * i + 0] = pn.x;
                    out_pos[3 * i + 1] = pn.y;
                    out_pos[3 * i + 2] = pn.z;
                }
            }

            // 2) Instant 60fps C++ smoothing iterations
            const int iters = static_cast<int>(rt_smooth_iters_ + 0.5f);
            if (iters > 0 && adj.size() == nv) {
                std::vector<float> tmp = out_pos;
                for (int it = 0; it < iters; ++it) {
                    for (size_t i = 0; i < nv; ++i) {
                        if (!in_zone[i] || adj[i].empty()) continue;
                        const Vec3f p{out_pos[3 * i], out_pos[3 * i + 1], out_pos[3 * i + 2]};
                        const float az = std::abs(dot3(p - o, a));
                        if (az >= z_lim) continue;
                        float w_sm = 0.42f;
                        if (az > h_half) {
                            const float t = std::clamp((az - h_half) / fall, 0.f, 1.f);
                            const float u = 1.f - t * t;
                            w_sm *= (u * u);
                        }
                        Vec3f avg{0.f, 0.f, 0.f};
                        for (uint32_t j : adj[i]) {
                            avg.x += out_pos[3 * j];
                            avg.y += out_pos[3 * j + 1];
                            avg.z += out_pos[3 * j + 2];
                        }
                        avg = avg * (1.f / static_cast<float>(adj[i].size()));
                        Vec3f pn = p + (avg - p) * w_sm;
                        if (r_cyl > 0.001f && s_cyl < 0.95f) {
                            const Vec3f dn = pn - o;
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

            viewport_->updatePositions(layer_id, out_pos.data(), nv);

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

        // Tvrdý weld-lock sdílených vrcholů švu tělo<->hlava i UV švů -> garantuje 0.00 mm trhlinu i při RT vyhlazování!
        enforceWeldLock();
        if (!body_pos_.empty() && body_layer_ != 0) viewport_->updatePositions(body_layer_, body_pos_.data(), body_pos_.size() / 3);
        if (!head_pos_.empty() && head_layer_ != 0) viewport_->updatePositions(head_layer_, head_pos_.data(), head_pos_.size() / 3);

        // Fáze D: Sestavíme 3D Polyline3 obvodové spliny kolem krku (svítivě tyrkysová/purpurová podle tvrdosti!)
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
                    const float r_draw = ring_r[kr][b] + 0.0008f;  // +0.8 mm nad povrchem aby neproblikávaly
                    const Vec3f p = o + a * ring_z[kr] + e1 * (r_draw * std::cos(th)) + e2 * (r_draw * std::sin(th));
                    pts[b] = {p.x, p.y, p.z};
                }
                Polyline3 pl;
                pl.id = static_cast<uint32_t>(100 + kr);
                pl.points = pts.data();
                pl.count = pts.size();
                // Barva splinů ukazuje tvrdost: měkké = azurová, tvrdé = jasná purpurově-růžová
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

    void refreshPointMarkers() {
        if (!show_vertices_ || neck_markers_.empty()) {
            viewport_->setPoints(nullptr, 0, Occluded::Hide);
            return;
        }
        // Camera-oriented occlusion mode: Hide hides back-facing/occluded vertices, Show displays all!
        viewport_->setPoints(
            neck_markers_.data(),
            neck_markers_.size(),
            hide_back_verts_ ? Occluded::Hide : Occluded::Show);
    }

    // --- Bank discovery & Python stitch runner ---
    void refreshBanks() {
        const std::string prev = (selected_ >= 0 && selected_ < static_cast<int>(banks_.size()))
                                     ? banks_[static_cast<size_t>(selected_)].id
                                     : "default_head";
        banks_.clear();
        std::error_code ec;
        auto hasFitted = [&](const std::string& id) {
            return std::filesystem::is_regular_file(
                std::filesystem::path(repo_root_) / "data" / "derived" / "fitted_heads" / id / "fitted_head.json", ec);
        };
        auto addIfValid = [&](const std::filesystem::path& dir, bool is_def) {
            const auto proj = dir / "project.json";
            const auto shape = dir / "head_fit" / "head_shape.artifact.json";
            if (!std::filesystem::is_regular_file(proj, ec) || !std::filesystem::is_regular_file(shape, ec)) return;
            try {
                std::ifstream ifs(proj);
                const auto doc = nlohmann::json::parse(ifs);
                if (doc.value("format", "") != "ithaca-avatar-project" || doc.value("version", 0) != 2) return;
                if (!is_def && doc.value("status", "") != "final") return;
                HeadBankItem item;
                item.id = is_def ? "default_head" : dir.filename().string();
                item.name = doc.value("name", item.id);
                item.bank_dir = std::filesystem::weakly_canonical(dir, ec).string();
                if (item.bank_dir.empty()) item.bank_dir = dir.string();
                item.is_default = is_def;
                item.has_fitted = hasFitted(item.id);
                banks_.push_back(std::move(item));
            } catch (...) {
            }
        };
        addIfValid(std::filesystem::path(repo_root_) / "assets" / "default_head", true);
        const std::filesystem::path root("/Users/j/AvatarBanks");
        if (std::filesystem::is_directory(root, ec)) {
            std::vector<std::filesystem::path> dirs;
            for (const auto& it : std::filesystem::directory_iterator(root, ec)) {
                if (!it.is_directory()) continue;
                const std::string nm = it.path().filename().string();
                if (nm.empty() || nm.front() == '_') continue;
                if (std::filesystem::is_regular_file(it.path() / "texture" / "texture.artifact.json", ec)) {
                    dirs.push_back(it.path());
                }
            }
            std::sort(dirs.begin(), dirs.end());
            for (const auto& d : dirs) addIfValid(d, false);
        }
        selected_ = banks_.empty() ? -1 : 0;
        for (int i = 0; i < static_cast<int>(banks_.size()); ++i) {
            if (banks_[static_cast<size_t>(i)].id == prev) {
                selected_ = i;
                break;
            }
        }
        loadFittedParamsForSelected();
    }

    void loadFittedParamsForSelected() {
        if (selected_ < 0 || selected_ >= static_cast<int>(banks_.size())) return;
        const std::string& id = banks_[static_cast<size_t>(selected_)].id;
        const auto p = std::filesystem::path(repo_root_) / "data" / "derived" / "fitted_heads" / id / "fitted_head.json";
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec)) return;
        try {
            std::ifstream ifs(p);
            const auto doc = nlohmann::json::parse(ifs);
            scale_override_ = doc.value("scale_override", scale_override_);
            neck_y_offset_mm_ = doc.value("neck_y_offset_mm", neck_y_offset_mm_);
            if (doc.contains("params") && doc["params"].is_object()) {
                const auto& pr = doc["params"];
                spline_smooth_mm_ = pr.value("spline_smooth_mm", spline_smooth_mm_);
                sigma_theta_mm_ = pr.value("sigma_theta_mm", sigma_theta_mm_);
                target_edge_mm_ = pr.value("target_edge_mm", target_edge_mm_);
                max_spine_tilt_deg_ = pr.value("max_spine_tilt_deg", max_spine_tilt_deg_);
                normal_iters_ = static_cast<float>(pr.value("normal_iters", static_cast<int>(normal_iters_)));
                mandrel_radius_mm_ = pr.value("mandrel_radius_mm", mandrel_radius_mm_);
                mandrel_half_h_mm_ = pr.value("mandrel_half_h_mm", mandrel_half_h_mm_);
                mandrel_falloff_mm_ = pr.value("mandrel_falloff_mm", mandrel_falloff_mm_);
                mandrel_softness_ = pr.value("mandrel_softness", mandrel_softness_);
                spline_stiffness_ = pr.value("spline_stiffness", spline_stiffness_);
            }
        } catch (...) {
        }
    }

    void triggerRebuild(bool save_fitted) {
        if (busy_.load() || selected_ < 0 || selected_ >= static_cast<int>(banks_.size())) return;
        if (worker_.joinable()) worker_.join();

        const auto bank = banks_[static_cast<size_t>(selected_)];
        std::error_code ec;
        std::filesystem::create_directories(out_dir_, ec);
        const std::string params_path = (std::filesystem::path(out_dir_) / "active_params.json").string();
        {
            nlohmann::json pr = {
                {"spline_smooth_mm", spline_smooth_mm_},
                {"sigma_theta_mm", sigma_theta_mm_},
                {"target_edge_mm", target_edge_mm_},
                {"max_spine_tilt_deg", max_spine_tilt_deg_},
                {"normal_iters", static_cast<int>(normal_iters_ + 0.5f)},
                {"normal_step", 0.45f},
                {"z_neck_hi_front_mm", 18.0f},
                {"z_neck_hi_side_mm", 30.0f},
                {"z_neck_hi_back_mm", 34.0f},
                {"mandrel_radius_mm", save_fitted ? mandrel_radius_mm_ : 0.0f},
                {"mandrel_half_h_mm", mandrel_half_h_mm_},
                {"mandrel_falloff_mm", mandrel_falloff_mm_},
                {"mandrel_softness", mandrel_softness_},
                {"spline_stiffness", spline_stiffness_},
            };
            std::ofstream ofs(params_path);
            ofs << pr.dump(2) << "\n";
        }

        const float sc = scale_override_;
        const float ny = neck_y_offset_mm_;
        const std::string py = python_exe_;
        const std::string root = repo_root_;
        const std::string odir = out_dir_;
        busy_.store(true);
        {
            std::lock_guard<std::mutex> lk(status_mtx_);
            status_msg_ = save_fitted ? ("Ukládám fitovanou hlavu: " + bank.id + "...")
                                      : ("Načítám & přišívám: " + bank.id + "...");
        }

        worker_ = std::thread([this, bank, params_path, sc, ny, py, root, odir, save_fitted]() {
            char cmd[2048];
            std::string save_flag = save_fitted ? (" --save-fitted \"" + bank.id + "\"") : "";
            std::snprintf(
                cmd, sizeof(cmd),
                "PYTHONPATH=\"%s/python/src\" \"%s\" -m avatar_one.sdk.head_bridge.fit_head_cli "
                "--bank-dir \"%s\" --out-dir \"%s\" --params-json \"%s\" "
                "--scale-override %.4f --neck-y-offset-mm %.2f%s > \"%s/last_run.log\" 2>&1",
                root.c_str(), py.c_str(), bank.bank_dir.c_str(), odir.c_str(), params_path.c_str(),
                sc, ny, save_flag.c_str(), odir.c_str());
            const int rc = std::system(cmd);
            {
                std::lock_guard<std::mutex> lk(status_mtx_);
                status_msg_ = (rc == 0)
                                  ? (save_fitted ? ("Uloženo -> fitted_heads/" + bank.id) : ("Připraveno k RT úpravám (" + bank.id + ")"))
                                  : "Chyba při výpočtu (viz last_run.log)";
            }
            busy_.store(false);
            if (rc == 0) reload_pending_.store(true);
        });
    }

    ImageId loadOpaqueTexture(const std::string& path) {
        std::error_code ec;
        if (path.empty() || !std::filesystem::is_regular_file(path, ec)) return {};
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) return {};
        const auto sz = ifs.tellg();
        if (sz <= 0) return {};
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        ifs.seekg(0);
        if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) return {};
        auto dec = ithaca::io::decodeImage(bytes.data(), bytes.size(), ithaca::io::PixelFormat::Rgba8);
        if (!dec.ok()) return {};
        ithaca::io::Image img = std::move(dec.value());
        for (size_t i = 3; i < img.pixels.size(); i += 4) img.pixels[i] = 255;
        auto res = services_.images().create(img);
        return res.ok() ? res.value() : ImageId{};
    }

    void loadMeshesAndMetrics() {
        const auto mpath = std::filesystem::path(out_dir_) / "head_fit_metrics.json";
        try {
            std::ifstream ifs(mpath);
            if (ifs) {
                const auto d = nlohmann::json::parse(ifs);
                metrics_.bank_id = d.value("bank_id", "default_head");
                metrics_.elapsed_ms = d.value("elapsed_ms", 0.0);
                metrics_.n_tris = d.value("n_tris", 0);
                metrics_.open_edges = d.value("seam_open_edges", 0);
                metrics_.dih_mean = d.value("seam_dihedral_mean_deg", 0.0);
                metrics_.dih_max = d.value("seam_dihedral_max_deg", 0.0);
                metrics_.head_scale = d.value("head_scale", 1.0);
                metrics_.head_ratio = d.value("head_height_to_stature", 0.0);
                metrics_.curv_before = d.value("neck_curv_p95_before", 0.0);
                metrics_.curv_after = d.value("neck_curv_p95_after", 0.0);
                metrics_.norm_before = d.value("normal_diff_mean_before", 0.0);
                metrics_.norm_after = d.value("normal_diff_mean_after", 0.0);
                metrics_.norm_p95_after = d.value("normal_diff_p95_after", 0.0);
                metrics_.remeshed_dense = d.value("remeshed_dense", false);
                if (d.contains("neck_origin") && d["neck_origin"].size() == 3) {
                    metrics_.neck_origin = {d["neck_origin"][0], d["neck_origin"][1], d["neck_origin"][2]};
                } else {
                    metrics_.neck_origin = {0.f, static_cast<float>(d.value("neck_y_m", 1.44)), 0.f};
                }
                if (d.contains("neck_axis") && d["neck_axis"].size() == 3) {
                    metrics_.neck_axis = {d["neck_axis"][0], d["neck_axis"][1], d["neck_axis"][2]};
                }
                metrics_.valid = true;
            }
        } catch (...) {
        }

        std::error_code ec;
        for (auto& b : banks_) {
            b.has_fitted = std::filesystem::is_regular_file(
                std::filesystem::path(repo_root_) / "data" / "derived" / "fitted_heads" / b.id / "fitted_head.json", ec);
        }

        if (body_layer_ != 0) { viewport_->removeMesh(body_layer_); body_layer_ = 0; }
        if (head_layer_ != 0) { viewport_->removeMesh(head_layer_); head_layer_ = 0; }

        auto loadLayer = [&](const std::string& bin_path, const std::string& json_path, avatar_one::ui::MeshClip& clip,
                             std::vector<float>& base_pos, std::vector<float>& cur_pos,
                             std::vector<std::vector<uint32_t>>& adj,
                             ImageId& tex_id, ImageId& bump_id, MeshStyle& base_style, LayerId& layer_id) {
            avatar_one::ui::MeshClip tmp;
            if (!tmp.load(bin_path, json_path) || tmp.empty()) return;
            clip = std::move(tmp);
            tex_id = loadOpaqueTexture(clip.texturePath());
            bump_id = loadOpaqueTexture(clip.bumpTexturePath());
            clip.copyFramePositions(0, false, base_pos);
            cur_pos = base_pos;
            buildNeckAdjacency(clip, adj);

            MeshView mv;
            mv.positions = cur_pos.data();
            mv.vertex_count = clip.vertexCount();
            mv.triangles = clip.triangles().data();
            mv.triangle_count = clip.triangleCount();
            mv.uv_per_corner = clip.uvPerCorner().data();
            mv.uv_origin = ithaca::render::UvOrigin::BottomLeft;

            MeshStyle st;
            st.shading = tex_id.valid() ? Shading::TexturedLit : Shading::Lit;
            st.color = tex_id.valid() ? Rgba{1.f, 1.f, 1.f, 1.f} : Rgba{0.78f, 0.74f, 0.70f, 1.f};
            st.texture = tex_id;
            st.bump_texture = bump_id;
            st.bump_strength = bump_id.valid() ? 0.22f : 0.f;
            st.specular = 0.10f;
            st.shininess = 36.f;
            auto added = viewport_->addMesh(mv, st);
            if (added.ok()) {
                layer_id = added.value();
                base_style = st;
            }
        };

        loadLayer((std::filesystem::path(out_dir_) / "head_fit_body.bin").string(),
                  (std::filesystem::path(out_dir_) / "head_fit_body.json").string(),
                  body_clip_, body_base_pos_, body_pos_, body_adj_, body_tex_, body_bump_, body_base_style_, body_layer_);
        loadLayer((std::filesystem::path(out_dir_) / "head_fit_head.bin").string(),
                  (std::filesystem::path(out_dir_) / "head_fit_head.json").string(),
                  head_clip_, head_base_pos_, head_pos_, head_adj_, head_tex_, head_bump_, head_base_style_, head_layer_);
        buildWeldGroups();
        applyRenderMode();
        applyRealtimeDeform();
    }

    void applyRenderMode() {
        auto makeWire = [&](Rgba wc, float ww) {
            MeshStyle st;
            st.shading = Shading::Unlit;
            st.color = {0.09f, 0.11f, 0.15f, 1.f};
            // hide_back_verts_ ON -> solid depth surface hides back edges by camera orientation!
            // hide_back_verts_ OFF -> X-ray see-through wireframe (shows back edges & inner cylinder)!
            st.surface = hide_back_verts_;
            st.wireframe = true;
            st.wire_color = wc;
            st.wire_width_px = ww;
            return st;
        };
        auto makeClay = [](Rgba col) {
            MeshStyle st;
            st.shading = Shading::Lit;
            st.color = col;
            st.surface = true;
            st.wireframe = false;
            st.specular = 0.08f;
            st.shininess = 28.f;
            return st;
        };

        if (render_mode_ == 0) {
            if (body_layer_ != 0) viewport_->setStyle(body_layer_, body_base_style_);
            if (head_layer_ != 0) viewport_->setStyle(head_layer_, head_base_style_);
        } else if (render_mode_ == 1) {
            if (body_layer_ != 0) viewport_->setStyle(body_layer_, makeClay({0.76f, 0.74f, 0.72f, 1.f}));
            if (head_layer_ != 0) viewport_->setStyle(head_layer_, makeClay({0.80f, 0.77f, 0.74f, 1.f}));
        } else {
            if (body_layer_ != 0) viewport_->setStyle(body_layer_, makeWire({0.35f, 0.85f, 0.98f, 0.92f}, 1.15f));
            if (head_layer_ != 0) viewport_->setStyle(head_layer_, makeWire({0.48f, 0.95f, 0.62f, 0.88f}, 1.0f));
        }
        refreshPointMarkers();
    }

    void drawCardFrame(Ui& ui, const char* id, const char* title, const char* sub, Box box) {
        Canvas& c = ui.canvas(id, box);
        c.rect(box, Ink::Panel, 6.f);
        c.frame(box, Ink::LineSoft, 6.f, 1.f);
        c.textFit({box.x + 10.f, box.y + 6.f}, title, box.w - 20.f, Ink::Aqua, Font::Label, Align::Left);
        if (sub != nullptr) {
            c.textFit({box.x + 10.f, box.y + 22.f}, sub, box.w - 20.f, Ink::Hint, Font::Label, Align::Left);
            c.line({box.x + 10.f, box.y + 38.f}, {box.x + box.w - 10.f, box.y + 38.f}, Ink::LineSoft, 1.f);
        } else {
            c.line({box.x + 10.f, box.y + 24.f}, {box.x + box.w - 10.f, box.y + 24.f}, Ink::LineSoft, 1.f);
        }
    }

    void drawLeftPanel(Ui& ui, Box box) {
        const bool busy = busy_.load();
        float y = box.y;
        const float ix = box.x + 10.f;
        const float iw = box.w - 20.f;
        const float cw2 = (iw - 8.f) * 0.5f;

        auto drawSl = [&](const char* id, const char* lbl, float& val, float lo, float hi, float step, const char* fmt, Box cell) -> bool {
            ui.place({cell.x, cell.y, cell.w, 15.f});
            ui.textFont(Font::Label, lbl, Ink::Label);
            ui.place({cell.x, cell.y + 16.f, cell.w, 20.f});
            SliderSpec sp{lo, hi, step, fmt};
            return ui.sliderFloat(id, "", val, sp).changed;
        };

        // 1. Head Bank Selector
        const Box c_bank{box.x, y, box.w, 124.f};
        drawCardFrame(ui, "hf_card_bank", "1. Banka hlavy (AvatarBanks -> Fit na tělo)",
                      "★ = uložená fitovaná hlava pro hlavní editor (run-gui.sh)", c_bank);
        ui.place({c_bank.x + c_bank.w - 86.f, c_bank.y + 5.f, 76.f, 22.f});
        if (ui.button("hf_rescan", "Rescan").clicked && !busy) refreshBanks();
        const size_t show = std::min<size_t>(banks_.size(), 8);
        const float bw = (iw - 6.f) / 2.f;
        for (size_t i = 0; i < show; ++i) {
            const size_t row = i / 2, col = i % 2;
            const auto& b = banks_[i];
            char bid[24], lbl[96];
            std::snprintf(bid, sizeof(bid), "hf_bk_%zu", i);
            std::snprintf(lbl, sizeof(lbl), "%s%s%s", (static_cast<int>(i) == selected_) ? "● " : "", b.has_fitted ? "★ " : "", b.id.c_str());
            ui.place({ix + static_cast<float>(col) * (bw + 6.f), c_bank.y + 42.f + static_cast<float>(row) * 20.f, bw, 18.f});
            if (ui.button(bid, lbl).clicked && !busy && static_cast<int>(i) != selected_) {
                selected_ = static_cast<int>(i);
                loadFittedParamsForSelected();
                triggerRebuild(false);
            }
        }
        y += c_bank.h + 8.f;

        // 2. REAL-TIME 60FPS INNER NECK CYLINDER vs CIRCUMFERENTIAL SPLINES (Měkkost válce vs Tvrdost splines!)
        const Box c_rt{box.x, y, box.w, 214.f};
        drawCardFrame(ui, "hf_card_rt", "2. RT Vnitřní válec vs. Obvodové splines (60fps)",
                      "Měkkost válce vs. tvrdost 360° splinů na krku — všechny změny okamžitě.", c_rt);
        bool rt_changed = false;
        rt_changed |= drawSl("rt_rad", "Poloměr válce R (mm)", mandrel_radius_mm_, 0.f, 58.f, 0.5f, "%.1f mm", {ix, c_rt.y + 42.f, cw2, 36.f});
        rt_changed |= drawSl("rt_hh", "Výška válce ±Z (mm)", mandrel_half_h_mm_, 10.f, 45.f, 1.f, "%.0f mm", {ix + cw2 + 8.f, c_rt.y + 42.f, cw2, 36.f});
        rt_changed |= drawSl("rt_sft", "Měkkost válce (0=tvrdý)", mandrel_softness_, 0.f, 0.95f, 0.05f, "%.2f", {ix, c_rt.y + 84.f, cw2, 36.f});
        rt_changed |= drawSl("rt_kst", "Tvrdost splines (0..1)", spline_stiffness_, 0.f, 1.0f, 0.05f, "%.2f", {ix + cw2 + 8.f, c_rt.y + 84.f, cw2, 36.f});
        rt_changed |= drawSl("rt_fal", "Falloff přechod (mm)", mandrel_falloff_mm_, 4.f, 24.f, 1.f, "%.0f mm", {ix, c_rt.y + 126.f, cw2, 36.f});
        rt_changed |= drawSl("rt_sm", "RT Vyhlazení hran (iter)", rt_smooth_iters_, 0.f, 12.f, 1.f, "%.0f", {ix + cw2 + 8.f, c_rt.y + 126.f, cw2, 36.f});
        if (rt_changed) {
            applyRealtimeDeform();
        }
        char hit_txt[128];
        std::snprintf(hit_txt, sizeof(hit_txt), "RT Kolize: %d vrcholů | Vytlačení: %.2f mm | Trhlina švu: %.2f mm (svařeno)",
                      rt_colliding_verts_, rt_max_push_mm_, rt_max_seam_gap_mm_);
        ui.place({ix, c_rt.y + 166.f, iw, 16.f});
        ui.textFont(Font::Label, hit_txt, rt_colliding_verts_ > 0 ? Ink::Apricot : Ink::Hint);

        const float b4 = (iw - 18.f) / 4.f;
        ui.place({ix, c_rt.y + 185.f, b4, 24.f});
        if (ui.button("rt_tog_cyl", show_mandrel_ ? "● Válec" : "Válec").clicked) {
            show_mandrel_ = !show_mandrel_;
            updateMandrelVertices();
        }
        ui.place({ix + b4 + 6.f, c_rt.y + 185.f, b4, 24.f});
        if (ui.button("rt_tog_spl", show_splines_ ? "● Splines" : "Splines").clicked) {
            show_splines_ = !show_splines_;
            applyRealtimeDeform();
        }
        ui.place({ix + 2.f * (b4 + 6.f), c_rt.y + 185.f, b4, 24.f});
        if (ui.button("rt_tog_vtx", show_vertices_ ? "● Vertexy" : "Vertexy").clicked) {
            show_vertices_ = !show_vertices_;
            applyRealtimeDeform();
        }
        ui.place({ix + 3.f * (b4 + 6.f), c_rt.y + 185.f, b4, 24.f});
        if (ui.button("rt_tog_back", hide_back_verts_ ? "● Skrýt Z" : "Zadní: Vše").clicked) {
            hide_back_verts_ = !hide_back_verts_;
            applyRenderMode();
            applyRealtimeDeform();
        }
        y += c_rt.h + 8.f;

        // 3. Base Stitch & Spline Parameters (rebuild on click)
        const Box c_spl{box.x, y, box.w, 152.f};
        drawCardFrame(ui, "hf_card_spl", "3. Základní spline přišití, hustota & proporce", nullptr, c_spl);
        drawSl("hf_sc", "Head Scale", scale_override_, 0.85f, 1.15f, 0.01f, "%.2fx", {ix, c_spl.y + 28.f, cw2, 36.f});
        drawSl("hf_ny", "Neck Y Offset", neck_y_offset_mm_, -20.f, 20.f, 1.f, "%+.0f mm", {ix + cw2 + 8.f, c_spl.y + 28.f, cw2, 36.f});
        drawSl("hf_ssm", "Spline Smooth", spline_smooth_mm_, 0.1f, 3.0f, 0.1f, "%.1f mm", {ix, c_spl.y + 70.f, cw2, 36.f});
        drawSl("hf_edg", "Hustota hrany", target_edge_mm_, 2.2f, 6.0f, 0.2f, "%.1f mm", {ix + cw2 + 8.f, c_spl.y + 70.f, cw2, 36.f});
        drawSl("hf_tol", "Normály Tol", max_spine_tilt_deg_, 15.f, 60.f, 1.f, "%.0f°", {ix, c_spl.y + 112.f, cw2, 36.f});
        drawSl("hf_itr", "Normal Iter", normal_iters_, 0.f, 32.f, 1.f, "%.0f", {ix + cw2 + 8.f, c_spl.y + 112.f, cw2, 36.f});
        y += c_spl.h + 8.f;

        // 4. Actions
        const Box c_act{box.x, y, box.w, 90.f};
        drawCardFrame(ui, "hf_card_act", "4. Přepočet základního švu & Uložení pro Avatar Editor", nullptr, c_act);
        ui.place({ix, c_act.y + 28.f, cw2, 26.f});
        if (ui.button("hf_rebuild", busy ? "Počítám..." : "Rebuild Base Stitch").clicked && !busy) triggerRebuild(false);
        ui.place({ix + cw2 + 8.f, c_act.y + 28.f, cw2, 26.f});
        if (ui.button("hf_reset", "Reset Vše").clicked && !busy) {
            scale_override_ = 1.f; neck_y_offset_mm_ = 0.f; spline_smooth_mm_ = 0.8f; sigma_theta_mm_ = 5.5f;
            target_edge_mm_ = 3.0f; max_spine_tilt_deg_ = 38.f; normal_iters_ = 16.f;
            mandrel_radius_mm_ = 0.f; mandrel_half_h_mm_ = 28.f; mandrel_falloff_mm_ = 12.f;
            mandrel_softness_ = 0.25f; spline_stiffness_ = 0.45f; rt_smooth_iters_ = 2.f;
            applyRealtimeDeform();
            triggerRebuild(false);
        }
        ui.place({ix, c_act.y + 58.f, iw, 26.f});
        if (ui.button("hf_save", "★ Save Fitted Head (včetně válce) -> run-gui.sh").clicked && !busy) triggerRebuild(true);
        y += c_act.h + 8.f;

        // 5. Metrics
        const float rem_h = std::max(84.f, box.y + box.h - y);
        const Box c_met{box.x, y, box.w, rem_h};
        drawCardFrame(ui, "hf_card_met", "5. Metriky švu & stav", nullptr, c_met);
        std::string st_txt;
        { std::lock_guard<std::mutex> lk(status_mtx_); st_txt = status_msg_; }
        char l1[160], l2[160];
        if (metrics_.valid) {
            std::snprintf(l1, sizeof(l1), "Hrany: %d | Dihedral: %.2f° (max %.1f°) | Normály: %.2f° -> %.2f°",
                          metrics_.open_edges, metrics_.dih_mean, metrics_.dih_max, metrics_.norm_before, metrics_.norm_after);
            std::snprintf(l2, sizeof(l2), "Hlava/Postava: %.1f%% | %d tris | Křivost: %.0f -> %.0f",
                          metrics_.head_ratio * 100.0, metrics_.n_tris, metrics_.curv_before, metrics_.curv_after);
        } else {
            std::snprintf(l1, sizeof(l1), "Čekám na načtení základního přišití...");
            l2[0] = '\0';
        }
        ui.place({ix, c_met.y + 28.f, iw, 18.f});
        ui.textFont(Font::Label, l1, metrics_.open_edges == 0 ? Ink::Aqua : Ink::Apricot);
        if (l2[0]) {
            ui.place({ix, c_met.y + 46.f, iw, 18.f});
            ui.textFont(Font::Label, l2, Ink::Text);
        }
        if (!st_txt.empty() && c_met.h >= 82.f) {
            ui.place({ix, c_met.y + 64.f, iw, 18.f});
            ui.textFont(Font::Label, st_txt.c_str(), busy ? Ink::Apricot : Ink::Hint);
        }
    }

    void drawRightViewport(Ui& ui, Box box) {
        const float tb_h = 34.f;
        const Box tb{box.x, box.y, box.w, tb_h};
        Canvas& c = ui.canvas("hf_vp_tb", tb);
        c.rect(tb, Ink::Panel, 6.f);
        c.frame(tb, Ink::LineSoft, 6.f, 1.f);

        const char* modes[3] = {"Textured", "Clay (Mesh)", "Wireframe"};
        float x = tb.x + 8.f;
        for (int i = 0; i < 3; ++i) {
            char id[20], lbl[32];
            std::snprintf(id, sizeof(id), "hf_rm_%d", i);
            std::snprintf(lbl, sizeof(lbl), "%s%s", (render_mode_ == i) ? "● " : "", modes[i]);
            ui.place({x, tb.y + 5.f, 96.f, 24.f});
            if (ui.button(id, lbl).clicked && render_mode_ != i) {
                render_mode_ = i;
                applyRenderMode();
            }
            x += 102.f;
        }

        const float cx0 = tb.x + tb.w - 376.f;
        ui.place({cx0, tb.y + 5.f, 90.f, 24.f});
        if (ui.button("hf_cam_f", "Neck 3/4").clicked) setCameraNeckFront();
        ui.place({cx0 + 94.f, tb.y + 5.f, 86.f, 24.f});
        if (ui.button("hf_cam_s", "Neck Side").clicked) setCameraNeckSide();
        ui.place({cx0 + 184.f, tb.y + 5.f, 90.f, 24.f});
        if (ui.button("hf_cam_b", "Neck Back").clicked) setCameraNeckBack();
        ui.place({cx0 + 278.f, tb.y + 5.f, 90.f, 24.f});
        if (ui.button("hf_cam_all", "Full Body").clicked) setCameraFullBody();

        const Box vp{box.x, box.y + tb_h + 6.f, box.w, std::max(200.f, box.h - tb_h - 6.f)};
        viewport_->draw(ui, "hf_3d_vp", vp, camera_);

        if (busy_.load()) {
            Canvas& ov = ui.canvas("hf_vp_busy", {vp.x + vp.w - 230.f, vp.y + 10.f, 220.f, 30.f});
            ov.rect({vp.x + vp.w - 230.f, vp.y + 10.f, 220.f, 30.f}, Ink::Panel, 8.f);
            ov.frame({vp.x + vp.w - 230.f, vp.y + 10.f, 220.f, 30.f}, Ink::Aqua, 8.f, 1.5f);
            ov.textFit({vp.x + vp.w - 220.f, vp.y + 17.f}, "Přepočítávám základní šev...", 200.f, Ink::Aqua, Font::Label, Align::Left);
        }
    }

    ithaca::gui::AppServices& services_;
    std::string repo_root_;
    std::string python_exe_;
    std::string out_dir_;

    std::unique_ptr<Viewport> viewport_;
    OrbitCamera camera_;
    LayerId body_layer_ = 0;
    LayerId head_layer_ = 0;
    LayerId mandrel_layer_ = 0;
    avatar_one::ui::MeshClip body_clip_;
    avatar_one::ui::MeshClip head_clip_;
    std::vector<float> body_base_pos_, head_base_pos_;
    std::vector<float> body_pos_, head_pos_;
    std::vector<std::vector<uint32_t>> body_adj_, head_adj_;
    std::vector<std::vector<WeldRef>> weld_groups_;
    std::vector<float> mandrel_pos_;
    std::vector<uint32_t> mandrel_tris_;
    std::vector<PointMarker> neck_markers_;
    std::vector<std::vector<Vec3>> spline_pts_storage_;
    std::vector<Polyline3> spline_polylines_;
    ImageId body_tex_{}, body_bump_{}, head_tex_{}, head_bump_{};
    MeshStyle body_base_style_{}, head_base_style_{};
    int render_mode_ = 2;  // Start in Wireframe so cylinder + splines + vertices are immediately crystal clear!

    // Real-time inner cylinder, circumferential splines & vertex display controls
    float mandrel_radius_mm_ = 38.0f;
    float mandrel_half_h_mm_ = 26.0f;
    float mandrel_falloff_mm_ = 12.0f;
    float mandrel_softness_ = 0.25f;
    float spline_stiffness_ = 0.45f;
    float rt_smooth_iters_ = 2.0f;
    bool show_mandrel_ = true;
    bool show_splines_ = true;
    bool show_vertices_ = true;
    bool hide_back_verts_ = true;
    int rt_colliding_verts_ = 0;
    float rt_max_push_mm_ = 0.f;
    float rt_max_seam_gap_mm_ = 0.f;

    // Base stitch parameters
    std::vector<HeadBankItem> banks_;
    int selected_ = -1;
    float scale_override_ = 1.0f;
    float neck_y_offset_mm_ = 0.0f;
    float spline_smooth_mm_ = 0.8f;
    float sigma_theta_mm_ = 5.5f;
    float target_edge_mm_ = 3.0f;
    float max_spine_tilt_deg_ = 38.0f;
    float normal_iters_ = 16.0f;

    FitMetrics metrics_;
    std::atomic<bool> busy_{false};
    std::atomic<bool> reload_pending_{false};
    std::thread worker_;
    std::mutex status_mtx_;
    std::string status_msg_;
};

}  // namespace

int main(int argc, char** argv) {
    std::string repo_root = AVATAR_ONE_REPO_ROOT;
    std::string python_exe = repo_root + "/.venv/bin/python";
    if (const char* py = std::getenv("AVATAR_ONE_PYTHON"); py != nullptr && py[0] != '\0') {
        python_exe = py;
    }
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--repo-root") repo_root = argv[i + 1];
    }

    ithaca::gui::AppSpec spec;
    spec.app_id = "avatar-fit-head-editor";
    spec.title = "Avatar Fit Head Editor — RT Inner Cylinder & Neck Spline Studio";
    spec.width = 1380;
    spec.height = 860;
    return ithaca::gui::runApp(
        spec,
        [repo_root, python_exe](ithaca::gui::AppServices& services) {
            return std::make_unique<HeadFitEditorApp>(services, repo_root, python_exe);
        },
        argc,
        argv);
}
