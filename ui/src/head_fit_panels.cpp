// @component avatar-fit-head-editor
// @purpose   UI control panels, seam metrics cards, 3D viewport toolbar, and main() entry point for avatar-fit-head-editor.
// @depends   avatar-one-ui-core, gui, view, view3d
#include "avatar_one/head_fit_app.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>

namespace avatar_one::ui {

using namespace ithaca::view;

void HeadFitEditorApp::draw(Ui& ui) {
    if (reload_pending_.exchange(false)) {
        loadMeshesAndMetrics();
    }
    const Box root = ui.area();
    const float pad = 10.f;
    const float left_w = 410.f;
    const Box left{root.x + pad, root.y + pad, left_w, root.h - 2.f * pad};
    const Box right{
        left.x + left.w + pad,
        root.y + pad,
        std::max(260.f, root.w - left_w - 3.f * pad),
        root.h - 2.f * pad};

    drawLeftPanel(ui, left);
    drawRightViewport(ui, right);
}

void HeadFitEditorApp::drawCardFrame(Ui& ui, const char* id, const char* title, const char* sub, Box box) {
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

void HeadFitEditorApp::drawLeftPanel(Ui& ui, Box box) {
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
        std::snprintf(lbl, sizeof(lbl), "%s%s%s", (static_cast<int>(i) == selected_) ? "● " : "", b.is_fitted ? "★ " : "", b.id.c_str());
        ui.place({ix + static_cast<float>(col) * (bw + 6.f), c_bank.y + 42.f + static_cast<float>(row) * 20.f, bw, 18.f});
        if (ui.button(bid, lbl).clicked && !busy && static_cast<int>(i) != selected_) {
            selected_ = static_cast<int>(i);
            loadFittedParamsForSelected();
            triggerRebuild(false);
        }
    }
    y += c_bank.h + 8.f;

    // 2. Real-Time 60fps Inner Neck Cylinder vs Circumferential Splines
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

    // 3. Base Stitch & Spline Parameters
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
    {
        std::lock_guard<std::mutex> lk(status_mtx_);
        st_txt = status_msg_;
    }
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

void HeadFitEditorApp::drawRightViewport(Ui& ui, Box box) {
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
    (void)viewport_->draw(ui, "hf_3d_vp", vp, camera_);

    if (busy_.load()) {
        Canvas& ov = ui.canvas("hf_vp_busy", {vp.x + vp.w - 230.f, vp.y + 10.f, 220.f, 30.f});
        ov.rect({vp.x + vp.w - 230.f, vp.y + 10.f, 220.f, 30.f}, Ink::Panel, 8.f);
        ov.frame({vp.x + vp.w - 230.f, vp.y + 10.f, 220.f, 30.f}, Ink::Aqua, 8.f, 1.5f);
        ov.textFit({vp.x + vp.w - 220.f, vp.y + 17.f}, "Přepočítávám základní šev...", 200.f, Ink::Aqua, Font::Label, Align::Left);
    }
}

}  // namespace avatar_one::ui

int main(int argc, char** argv) {
    std::string repo_root = AVATAR_ONE_REPO_ROOT;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--repo-root") repo_root = argv[i + 1];
    }
    std::string python_exe;
    if (const char* py = std::getenv("AVATAR_ONE_PYTHON"); py != nullptr && py[0] != '\0') {
        python_exe = py;
    } else {
        const auto venv_py = std::filesystem::path(repo_root) / ".venv" / "bin" / "python";
        std::error_code ec;
        python_exe = std::filesystem::exists(venv_py, ec) ? venv_py.string() : std::string("python3");
    }

    ithaca::gui::AppSpec spec;
    spec.app_id = "avatar-fit-head-editor";
    spec.title = "Avatar Fit Head Editor — RT Inner Cylinder & Neck Spline Studio";
    spec.width = 1380;
    spec.height = 860;
    spec.swap_interval = 0;
    return ithaca::gui::runApp(
        spec,
        [repo_root, python_exe](ithaca::gui::AppServices& services) {
            return std::make_unique<avatar_one::ui::HeadFitEditorApp>(services, repo_root, python_exe);
        },
        argc,
        argv);
}
