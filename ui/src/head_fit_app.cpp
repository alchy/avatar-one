// @component avatar-fit-head-editor
// @purpose   HeadFitEditorApp lifecycle, camera presets, AvatarBanks discovery, CLI stitch runner, and mesh layer loading.
// @depends   avatar-one-ui-core, gui, view, view3d
#include "avatar_one/head_fit_app.h"

#include <ithaca/process/process.h>
#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <utility>

namespace avatar_one::ui {

using namespace ithaca::view;
using namespace ithaca::view3d;

namespace {

class FileLineSink final : public ithaca::process::ILineSink {
public:
    explicit FileLineSink(const std::filesystem::path& log_path)
        : ofs_(log_path, std::ios::trunc) {}

    void onStdoutLine(std::string_view line) override {
        if (ofs_) ofs_ << line << "\n";
    }

    void onStderrLine(std::string_view line) override {
        if (ofs_) ofs_ << line << "\n";
    }

private:
    std::ofstream ofs_;
};

}  // namespace

HeadFitEditorApp::HeadFitEditorApp(
    ithaca::gui::AppServices& services,
    std::string repo_root,
    std::string python_exe)
    : services_(services),
      repo_root_(std::move(repo_root)),
      python_exe_(std::move(python_exe)) {
    services_.setFramePacing({/*swap_interval=*/0, /*max_fps=*/60.0f});
    services_.setWindowVisible(true);
    out_dir_ = (std::filesystem::path(repo_root_) / "data" / "derived" / "head_fit_editor").string();
    viewport_ = std::make_unique<Viewport>(services_);
    buildMandrelTopology();
    setCameraNeckFront();
    refreshBanks();
    triggerRebuild(/*save_fitted=*/false);
}

HeadFitEditorApp::~HeadFitEditorApp() {
    cancel_.store(true);
    if (worker_.joinable()) worker_.join();
}

void HeadFitEditorApp::releaseTextures() {
    auto rel = [&](ImageId& id) {
        if (id.valid()) {
            services_.images().release(id);
            id = {};
        }
    };
    rel(body_tex_);
    rel(body_bump_);
    rel(head_tex_);
    rel(head_bump_);
}

void HeadFitEditorApp::onShutdown() {
    cancel_.store(true);
    if (worker_.joinable()) worker_.join();
    if (viewport_) {
        if (body_layer_ != 0) { viewport_->removeMesh(body_layer_); body_layer_ = 0; }
        if (head_layer_ != 0) { viewport_->removeMesh(head_layer_); head_layer_ = 0; }
        if (mandrel_layer_ != 0) { viewport_->removeMesh(mandrel_layer_); mandrel_layer_ = 0; }
        viewport_.reset();
    }
    releaseTextures();
}

void HeadFitEditorApp::setCameraNeckFront() {
    camera_.target = {metrics_.neck_origin.x, metrics_.neck_origin.y + 0.02f, metrics_.neck_origin.z};
    camera_.distance = 0.50f;
    camera_.yaw = 0.52f;
    camera_.pitch = 0.08f;
}

void HeadFitEditorApp::setCameraNeckSide() {
    camera_.target = {metrics_.neck_origin.x, metrics_.neck_origin.y + 0.02f, metrics_.neck_origin.z};
    camera_.distance = 0.50f;
    camera_.yaw = 1.52f;
    camera_.pitch = 0.06f;
}

void HeadFitEditorApp::setCameraNeckBack() {
    camera_.target = {metrics_.neck_origin.x, metrics_.neck_origin.y + 0.02f, metrics_.neck_origin.z};
    camera_.distance = 0.50f;
    camera_.yaw = 2.55f;
    camera_.pitch = 0.10f;
}

void HeadFitEditorApp::setCameraFullBody() {
    camera_.target = {0.f, 0.92f, 0.f};
    camera_.distance = 2.35f;
    camera_.yaw = 0.30f;
    camera_.pitch = 0.10f;
}

void HeadFitEditorApp::refreshBanks() {
    const std::string prev = (selected_ >= 0 && selected_ < static_cast<int>(banks_.size()))
                                 ? banks_[static_cast<size_t>(selected_)].id
                                 : "default_head";
    banks_ = HeadBankRegistry::discover(repo_root_, /*prefer_fitted_dir=*/false);
    selected_ = banks_.empty() ? -1 : 0;
    for (int i = 0; i < static_cast<int>(banks_.size()); ++i) {
        if (banks_[static_cast<size_t>(i)].id == prev) {
            selected_ = i;
            break;
        }
    }
    loadFittedParamsForSelected();
}

void HeadFitEditorApp::loadFittedParamsForSelected() {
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

void HeadFitEditorApp::triggerRebuild(bool save_fitted) {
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
    cancel_.store(false);
    busy_.store(true);
    {
        std::lock_guard<std::mutex> lk(status_mtx_);
        status_msg_ = save_fitted ? ("Ukládám fitovanou hlavu: " + bank.id + "...")
                                  : ("Načítám & přišívám: " + bank.id + "...");
    }

    worker_ = std::thread([this, bank, params_path, sc, ny, py, root, odir, save_fitted]() {
        char sc_buf[32];
        char ny_buf[32];
        std::snprintf(sc_buf, sizeof(sc_buf), "%.4f", sc);
        std::snprintf(ny_buf, sizeof(ny_buf), "%.2f", ny);

        ithaca::process::ProcessSpec spec;
        spec.args = {
            py,
            "-m",
            "avatar_one.sdk.head_bridge.fit_head_cli",
            "--bank-dir",
            bank.bank_dir,
            "--out-dir",
            odir,
            "--params-json",
            params_path,
            "--scale-override",
            sc_buf,
            "--neck-y-offset-mm",
            ny_buf,
        };
        if (save_fitted) {
            spec.args.push_back("--save-fitted");
            spec.args.push_back(bank.id);
        }
        spec.working_dir = root;

        std::string py_path = (std::filesystem::path(root) / "python" / "src").string();
        if (const char* cur = std::getenv("PYTHONPATH"); cur != nullptr && cur[0] != '\0') {
            py_path += ":" + std::string(cur);
        }
        spec.env.emplace_back("PYTHONPATH", py_path);
        spec.env.emplace_back("PYTHONUNBUFFERED", "1");
        spec.merge_stderr = true;

        int rc = -1;
        const auto log_path = std::filesystem::path(odir) / "last_run.log";
        ithaca::process::Process proc;
        const auto st = proc.start(spec);
        if (st.ok()) {
            FileLineSink sink(log_path);
            const auto res = proc.wait(sink, &cancel_);
            rc = res.ok() ? res.value().code : -1;
        } else {
            std::ofstream err_ofs(log_path, std::ios::trunc);
            err_ofs << "[process start error] " << st.message << "\n";
        }
        {
            std::lock_guard<std::mutex> lk(status_mtx_);
            status_msg_ = (rc == 0)
                              ? (save_fitted ? ("Uloženo -> fitted_heads/" + bank.id) : ("Připraveno k RT úpravám (" + bank.id + ")"))
                              : "Chyba při výpočtu (viz last_run.log)";
        }
        busy_.store(false);
        if (rc == 0 && !cancel_.load()) reload_pending_.store(true);
    });
}

ImageId HeadFitEditorApp::loadOpaqueTexture(const std::string& path) {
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

void HeadFitEditorApp::loadMeshesAndMetrics() {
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

    for (auto& b : banks_) {
        const std::string fd = HeadBankRegistry::findFittedDir(repo_root_, b.id);
        b.fitted_dir = fd;
        b.is_fitted = !fd.empty();
    }

    if (body_layer_ != 0) { viewport_->removeMesh(body_layer_); body_layer_ = 0; }
    if (head_layer_ != 0) { viewport_->removeMesh(head_layer_); head_layer_ = 0; }
    releaseTextures();

    auto loadLayer = [&](const std::string& bin_path, const std::string& json_path, MeshClip& clip,
                         std::vector<float>& base_pos, std::vector<float>& cur_pos,
                         std::vector<std::vector<uint32_t>>& adj,
                         ImageId& tex_id, ImageId& bump_id, MeshStyle& base_style, LayerId& layer_id) {
        MeshClip tmp;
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

void HeadFitEditorApp::applyRenderMode() {
    auto makeWire = [&](Rgba wc, float ww) {
        MeshStyle st;
        st.shading = Shading::Unlit;
        st.color = {0.09f, 0.11f, 0.15f, 1.f};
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

}  // namespace avatar_one::ui
