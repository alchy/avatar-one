// @component avatar-one-ui-panels
// @purpose   Shared card/slider UI helpers and pipeline fit step panels 1..4 (Video, Contours, MotionFit, HeadUV).
// @depends   avatar-one-ui-core, head-hook, view
#include "avatar_one/editor_panels.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace avatar_one::ui {

using namespace ithaca::view;

namespace {

std::string resolveOutPath(const std::string& repo_root, const std::string& rel) {
    if (repo_root.empty()) return rel;
    return (std::filesystem::path(repo_root) / rel).string();
}

}  // namespace

bool drawMatrixSlider(
    Ui& ui,
    const char* id,
    const char* label,
    float& val,
    SliderSpec spec,
    Box cell) {
    char header[96];
    std::snprintf(header, sizeof(header), "%s", label);
    ui.place({cell.x, cell.y, cell.w, 15.f});
    ui.textFont(Font::Label, header, Ink::Label);
    ui.place({cell.x, cell.y + 16.f, cell.w, 20.f});
    return ui.sliderFloat(id, "", val, spec).changed;
}

Box drawGroupCard(Ui& ui, const char* id, const char* title, const char* subtitle, Box box) {
    Canvas& c = ui.canvas(id, box);
    c.rect(box, Ink::Panel, 6.f);
    c.frame(box, Ink::LineSoft, 6.f, 1.f);
    c.textFit({box.x + 10.f, box.y + 5.f}, title, box.w - 20.f, Ink::Aqua, Font::Label, Align::Left);
    float top_off = 25.f;
    if (subtitle != nullptr && subtitle[0] != '\0') {
        c.textFit({box.x + 10.f, box.y + 21.f}, subtitle, box.w - 20.f, Ink::Hint, Font::Label, Align::Left);
        c.line({box.x + 10.f, box.y + 37.f}, {box.x + box.w - 10.f, box.y + 37.f}, Ink::LineSoft, 1.f);
        top_off = 42.f;
    } else {
        c.line({box.x + 10.f, box.y + 22.f}, {box.x + box.w - 10.f, box.y + 22.f}, Ink::LineSoft, 1.f);
        top_off = 27.f;
    }
    return {box.x + 10.f, box.y + top_off, std::max(10.f, box.w - 20.f), std::max(10.f, box.h - top_off - 6.f)};
}

void drawStepVideo(Ui& ui, Box box, bool busy, PanelContext& ctx) {
    const Box c1 = drawGroupCard(
        ui, "card_src_videos",
        "1. Přidat nebo najít zdrojová videa",
        "Vyber MP4/MOV z disku (spustí extrakci) nebo naskenuj složku data/. Další krok -> 2. Contours.",
        {box.x, box.y, box.w, 104.f});
    const float b4 = std::min(156.f, (c1.w - 18.f) / 4.f);
    ui.place({c1.x, c1.y, b4, 24.f});
    if (ui.button("btn_import_vid", "+ Add Video").clicked && !busy) {
        ctx.openImportDialog();
    }
    ui.place({c1.x + (b4 + 6.f), c1.y, b4, 24.f});
    if (ui.button("btn_scan_clips", "Scan Videos").clicked && !busy) {
        ctx.startAction("scan-clips", {"scan-clips"});
    }
    ui.place({c1.x + 2.f * (b4 + 6.f), c1.y, b4, 24.f});
    if (ui.button("btn_go_contours", "Další: 2. Contours ->").clicked) {
        ctx.applyTabViewDefaults(1);
    }
    ui.place({c1.x + 3.f * (b4 + 6.f), c1.y, b4, 24.f});
    if (ui.button("btn_sdk_ver", "SDK Info").clicked && !busy) {
        ctx.startAction("version", {"--version"});
    }

    const float fy = c1.y + 30.f;
    const char* f_ids[4] = {"flt_all", "flt_body", "flt_head", "flt_gest"};
    const char* f_vals[4] = {"all", "body_motion", "face_head", "gesture"};
    const char* f_lbls[4] = {"All", "Body", "Head", "Gesture"};
    for (int i = 0; i < 4; ++i) {
        char lbl[24];
        std::snprintf(lbl, sizeof(lbl), ctx.catalog.category_filter == f_vals[i] ? "[%s]" : "%s", f_lbls[i]);
        ui.place({c1.x + static_cast<float>(i) * 68.f, fy, 64.f, 22.f});
        if (ui.button(f_ids[i], lbl).clicked) {
            ctx.catalog.category_filter = f_vals[i];
            ctx.video_page = 0;
        }
    }
    ui.place({c1.x + 276.f, fy, 66.f, 22.f});
    if (ui.button("btn_chk_all", "Chk All").clicked) {
        ctx.catalog.checkAllFiltered(true);
    }
    ui.place({c1.x + 346.f, fy, 48.f, 22.f});
    if (ui.button("btn_chk_clr", "Clr").clicked) {
        ctx.catalog.checkAllFiltered(false);
    }

    const auto filt = ctx.catalog.filteredIndices();
    constexpr int kPerPage = 7;
    const int total_pages = std::max(1, (static_cast<int>(filt.size()) + kPerPage - 1) / kPerPage);
    ctx.video_page = std::clamp(ctx.video_page, 0, total_pages - 1);

    ui.place({c1.x + 400.f, fy, 42.f, 22.f});
    if (ui.button("btn_vpg_prev", "<Pg").clicked && ctx.video_page > 0) {
        --ctx.video_page;
    }
    char pglbl[32];
    std::snprintf(pglbl, sizeof(pglbl), "%d/%d", ctx.video_page + 1, total_pages);
    ui.place({c1.x + 446.f, fy + 2.f, 44.f, 18.f});
    ui.text(pglbl);
    ui.place({c1.x + 492.f, fy, 42.f, 22.f});
    if (ui.button("btn_vpg_next", "Pg>").clicked && ctx.video_page + 1 < total_pages) {
        ++ctx.video_page;
    }

    const float list_y = box.y + 110.f;
    const float list_h = std::max(120.f, box.h - 110.f);
    const Box c2 = drawGroupCard(
        ui, "card_clip_browser",
        "2. Vyber klip ke zpracování",
        "Klik na řádek načte jeho 3D mesh + video z oddělené cache (nikdy staré video). [x] = zařadit do tréninku.",
        {box.x, list_y, box.w, list_h});
    if (ctx.catalog.clips.empty()) {
        ui.place({c2.x, c2.y + 8.f, c2.w, 22.f});
        ui.textFont(Font::Label, "Zatím žádné klipy — klikni 'Scan Videos' nebo '+ Add Video'.", Ink::Hint);
        return;
    }
    const int start_row = ctx.video_page * kPerPage;
    const int end_row = std::min<int>(static_cast<int>(filt.size()), start_row + kPerPage);
    float ry = c2.y;
    for (int row = start_row; row < end_row && ry + 24.f <= c2.y + c2.h + 4.f; ++row) {
        const int ci = filt[static_cast<size_t>(row)];
        const auto& c = ctx.catalog.clips[static_cast<size_t>(ci)];
        char chk_id[32], cid[32], clbl[180];
        std::snprintf(chk_id, sizeof(chk_id), "chk_%d", ci);
        std::snprintf(cid, sizeof(cid), "clip_row_%d", ci);
        std::snprintf(clbl, sizeof(clbl), "%s[%s] %s (%d fr, Q%.0f)",
                      ci == ctx.catalog.selected_index ? "> " : "  ",
                      c.category.c_str(), c.name.c_str(), c.frames, c.quality_score);
        ui.place({c2.x, ry, 36.f, 22.f});
        if (ui.button(chk_id, c.checked ? "[x]" : "[ ]").clicked) {
            ctx.catalog.toggleChecked(ci);
        }
        ui.place({c2.x + 40.f, ry, std::max(120.f, c2.w - 40.f), 22.f});
        if (ui.button(cid, clbl).clicked) {
            ctx.selectClipEntry(ci, busy, false);
        }
        ry += 25.f;
    }
}

void drawStepContours(Ui& ui, Box box, bool busy, PanelContext& ctx) {
    const ClipEntry* sel = ctx.catalog.selected();
    const Box c1 = drawGroupCard(
        ui, "card_cnt_extract",
        "1. Extrakce 2D kloubů a kamery (RTMW)",
        "Z originálního videa vytáhne 2D pozice kloubů a matici kamery. Stačí spustit 1x pro nové video.",
        {box.x, box.y, box.w, 82.f});
    const float b2 = (c1.w - 8.f) * 0.5f;
    ui.place({c1.x, c1.y, b2, 26.f});
    if (ui.button("btn_reextract", "Extract 2D + Cam z videa").clicked && !busy && sel != nullptr && !sel->video_path.empty()) {
        ctx.startAction("import-video", {"import-video", "--video", sel->video_path, "--extract"});
    }
    ui.place({c1.x + b2 + 8.f, c1.y, b2, 26.f});
    if (ui.button("btn_cnt_next", "Další krok: 3. Motion Fit ->").clicked) {
        ctx.applyTabViewDefaults(2);
    }

    const Box c2 = drawGroupCard(
        ui, "card_cnt_build",
        "2. Zaměření kontur siluety, DIS pixel-flow a 3D meshe",
        "Vytvoří čistou siluetu postavy, mapu pohybu pixelů (DIS) a vygeneruje 3D mesh (Wireframe/Textured/Contour).",
        {box.x, box.y + 88.f, box.w, 82.f});
    ui.place({c2.x, c2.y, b2, 26.f});
    if (ui.button("btn_build_cnt", "Build Contour + 3D Mesh").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        ctx.selectClipEntry(ctx.catalog.selected_index, busy, /*force_rebuild=*/true);
    }
    ui.place({c2.x + b2 + 8.f, c2.y, b2, 26.f});
    if (ui.button("btn_build_mirror", "Build Orig + Mirror Loop").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        ctx.loading_clip_label = sel->name + " (orig+mirror)";
        ctx.clearActivePreview();
        std::vector<std::string> args = {
            "export-preview",
            "--arrays", sel->arrays_path,
            "--with-mirror",
            "--avatar", ctx.current_avatar_id,
            "--out", ctx.preview_json_path,
        };
        if (ctx.head_mod != nullptr && !ctx.head_mod->activeBankDir().empty()) {
            args.push_back("--head-bank");
            args.push_back(ctx.head_mod->activeBankDir());
        }
        ctx.startAction("export-preview", args);
    }

    const Box c3 = drawGroupCard(
        ui, "card_cnt_inspect",
        "3. Vizuální kontrola 1:1 proti videu",
        "Přepne pravé okno na Contour (3D silueta nahoře + video s konturou dole) nebo srovná kameru 1:1.",
        {box.x, box.y + 176.f, box.w, 82.f});
    const float b3 = (c3.w - 12.f) / 3.f;
    ui.place({c3.x, c3.y, b3, 26.f});
    if (ui.button("btn_cnt_split", "Open Contour Split").clicked) {
        ctx.view_mode = ViewMode::Contour;
        ctx.markSceneStyleDirty();
        ctx.show_video_compare = true;
    }
    ui.place({c3.x + (b3 + 6.f), c3.y, b3, 26.f});
    if (ui.button("btn_cnt_wire", "Open Wireframe").clicked) {
        ctx.view_mode = ViewMode::Wireframe;
        ctx.markSceneStyleDirty();
    }
    ui.place({c3.x + 2.f * (b3 + 6.f), c3.y, b3, 26.f});
    if (ui.button("btn_cnt_cam11", "Reset Cam 1:1").clicked) {
        ctx.controls.treadmill_mode = false;
        ctx.controls.cam_yaw_deg = 0.0f;
        ctx.controls.cam_pitch_deg = 0.0f;
    }

    const Box c4 = drawGroupCard(
        ui, "card_cnt_summary",
        "4. Diagnostika kontury a klidu (DIS pixel-flow)",
        nullptr,
        {box.x, box.y + 264.f, box.w, 72.f});
    char l1[200], l2[200];
    std::snprintf(l1, sizeof(l1), "Fit ID: %s  |  Snímky: %d (%.1f fps)  |  Video overlay: %s  |  3D Mesh: %s",
                  ctx.preview_clip.fit_id.empty() ? "žádný" : ctx.preview_clip.fit_id.c_str(),
                  ctx.preview_clip.frameCount(), ctx.preview_clip.fps,
                  ctx.has_overlay_image ? "ANO" : "NE",
                  ctx.has_mesh_3d ? "OK" : "CHYBÍ");
    if (ctx.preview_clip.diag3d.valid) {
        std::snprintf(l2, sizeof(l2), "Překryv siluety IoU: %.1f%%  |  2D chyba kloubů: %.1f px  |  Falešný pohyb (DIS): %.1f%%",
                      ctx.preview_clip.mean_iou_pct, ctx.preview_clip.mean_kp_err_px, ctx.preview_clip.diag3d.falesny_pohyb_pct);
    } else {
        std::snprintf(l2, sizeof(l2), "Klikni 'Build Contour + 3D Mesh' výše pro výpočet IoU siluety a DIS toku.");
    }
    ui.place({c4.x, c4.y, c4.w, 18.f});
    ui.textFont(Font::Label, l1, Ink::Text);
    ui.place({c4.x, c4.y + 20.f, c4.w, 18.f});
    ui.textFont(Font::Label, l2, Ink::Hint);
}

void drawStepMotionFit(Ui& ui, Box box, bool busy, PanelContext& ctx) {
    const ClipEntry* sel = ctx.catalog.selected();
    const Box c1 = drawGroupCard(
        ui, "card_mot_st1",
        "1. Přesný 3D fit pohybu — Spacetime/1 (doporučeno)",
        "Optimalizuje 3D kostru proti videu, podlaze a 17 fyzikálním pravidlům (trvá ~20–40s, nejvyšší přesnost).",
        {box.x, box.y, box.w, 82.f});
    const float b2 = (c1.w - 8.f) * 0.5f;
    ui.place({c1.x, c1.y, b2, 26.f});
    if (ui.button("btn_fit_motion", "Run Spacetime/1 (Full)").clicked && !busy) {
        std::vector<std::string> args = {"fit-motion"};
        if (sel != nullptr && !sel->arrays_path.empty()) {
            args.push_back("--arrays");
            args.push_back(sel->arrays_path);
            args.push_back("--in-place");
        }
        ctx.startAction("fit-motion", args);
    }
    ui.place({c1.x + b2 + 8.f, c1.y, b2, 26.f});
    if (ui.button("btn_fit_motion_props", "Spacetime/1 + Proportions").clicked && !busy) {
        std::vector<std::string> args = {"fit-motion", "--fit-proportions"};
        if (sel != nullptr && !sel->arrays_path.empty()) {
            args.push_back("--arrays");
            args.push_back(sel->arrays_path);
            args.push_back("--in-place");
        }
        ctx.startAction("fit-motion", args);
    }

    auto startPanelInfer = [&](const char* refine_steps) {
        std::vector<std::string> args = {
            "infer-nn", "--arrays", sel->arrays_path, "--refine", refine_steps, "--out", ctx.preview_json_path,
        };
        if (!sel->video_path.empty()) {
            args.push_back("--video");
            args.push_back(sel->video_path);
        }
        if (ctx.current_avatar_id != nullptr && ctx.current_avatar_id[0] != '\0') {
            args.push_back("--avatar");
            args.push_back(ctx.current_avatar_id);
        }
        if (ctx.head_mod != nullptr && !ctx.head_mod->activeBankDir().empty()) {
            args.push_back("--head-bank");
            args.push_back(ctx.head_mod->activeBankDir());
        }
        ctx.startAction("infer-nn", args);
    };

    const Box c2 = drawGroupCard(
        ui, "card_mot_fn",
        "2. Rychlý 3D fit neuronovou sítí — FitNet",
        "Okamžitý odhad pózy z natrénované sítě FitNet. '0 IK' = čistý výstup sítě, '+35 IK' = dotažení na klouby.",
        {box.x, box.y + 88.f, box.w, 82.f});
    ui.place({c2.x, c2.y, b2, 26.f});
    if (ui.button("btn_wf_fn_fast", "FitNet Fast (0 IK)").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        startPanelInfer("0");
    }
    ui.place({c2.x + b2 + 8.f, c2.y, b2, 26.f});
    if (ui.button("btn_wf_fn_ik", "FitNet + 35 IK Refine").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        startPanelInfer("35");
    }

    const Box c3 = drawGroupCard(
        ui, "card_mot_body",
        "3. Celková uniformní škála & gesta",
        "Optimalizuje celkovou uniformní škálu 3D těla (proporce při NONUNIFORM_SHAPE=1) a extrahuje knihovnu gest.",
        {box.x, box.y + 176.f, box.w, 82.f});
    const float b3 = (c3.w - 12.f) / 3.f;
    ui.place({c3.x, c3.y, b3, 26.f});
    if (ui.button("btn_fit_body", "Fit Body Shape").clicked && !busy) {
        std::vector<std::string> args = {"fit-body", "--out-dir", resolveOutPath(ctx.repo_root, "data/derived/editor/body")};
        if (sel != nullptr && !sel->arrays_path.empty()) {
            args.push_back("--arrays");
            args.push_back(sel->arrays_path);
        }
        ctx.startAction("fit-body", args);
    }
    ui.place({c3.x + (b3 + 6.f), c3.y, b3, 26.f});
    if (ui.button("btn_mot_wire", "Show Wireframe").clicked) {
        ctx.view_mode = ViewMode::Wireframe;
        ctx.markSceneStyleDirty();
    }
    ui.place({c3.x + 2.f * (b3 + 6.f), c3.y, b3, 26.f});
    if (ui.button("btn_mot_mesh", "Show Just Meshes").clicked) {
        ctx.view_mode = ViewMode::JustMeshes;
        ctx.markSceneStyleDirty();
    }

    const Box c4 = drawGroupCard(
        ui, "card_mot_diag",
        "4. 3D diagnostika postoje (rovnováha, podlaha, paže, twist)",
        nullptr,
        {box.x, box.y + 264.f, box.w, 72.f});
    char d1[220], d2[220];
    if (ctx.preview_clip.diag3d.valid) {
        const auto& d = ctx.preview_clip.diag3d;
        std::snprintf(d1, sizeof(d1), "Nohy dZ: %.0f / %.0f cm  |  Podlaha Y: %.1f cm  |  Ruce dZ: %.0f / %.0f cm",
                      d.foot_dz_l_cm, d.foot_dz_r_cm, d.foot_y_cm, d.hand_dz_l_cm, d.hand_dz_r_cm);
        std::snprintf(d2, sizeof(d2), "Kyčle: %.0f°  |  Lokty: %.0f°  |  Ramena protr.: %.0f°  |  Zkroucení trupu: %.0f° (max %.0f°)",
                      d.hip_fl_deg, d.elb_fl_deg, d.protr_deg, d.twist_med_deg, d.twist_max_deg);
    } else {
        std::snprintf(d1, sizeof(d1), "Zatím bez 3D diagnostiky — spusť Spacetime/1 nebo FitNet výše.");
        d2[0] = '\0';
    }
    ui.place({c4.x, c4.y, c4.w, 18.f});
    ui.textFont(Font::Label, d1, Ink::Text);
    if (d2[0] != '\0') {
        ui.place({c4.x, c4.y + 20.f, c4.w, 18.f});
        ui.textFont(Font::Label, d2, Ink::Hint);
    }
}

void drawStepHeadUV(Ui& ui, Box box, bool busy, PanelContext& ctx) {
    const ClipEntry* sel = ctx.catalog.selected();

    const bool head_on = (ctx.head_mod != nullptr && ctx.head_mod->enabled());
    const float bank_h = head_on ? 104.f : 56.f;
    if (ctx.head_mod != nullptr) {
        if (ctx.head_mod->drawBankSelectorCard(ui, {box.x, box.y, box.w, bank_h}, busy) &&
            !busy && sel != nullptr && !sel->arrays_path.empty()) {
            ctx.selectClipEntry(ctx.catalog.selected_index, busy, /*force_rebuild=*/true);
        }
    }
    const float cur_y = box.y + bank_h + 6.f;

    const Box c2 = drawGroupCard(
        ui, "card_body_uv",
        "1. Zapečení UV textury celého těla z videa",
        "Přenese reálný vzhled a oblečení z videa na 3D mesh (1K rychlé / 2K detailní). Přepínač mění identitu.",
        {box.x, cur_y, box.w, 80.f});
    const float b3 = (c2.w - 12.f) / 3.f;
    ui.place({c2.x, c2.y, b3, 26.f});
    if (ui.button("btn_bake_body", "Bake Body UV (1K)").clicked && !busy) {
        std::vector<std::string> args = {"bake-body", "--resolution", "1024"};
        if (sel != nullptr && !sel->arrays_path.empty()) {
            args.push_back("--arrays");
            args.push_back(sel->arrays_path);
        }
        ctx.startAction("bake-body", args);
    }
    ui.place({c2.x + (b3 + 6.f), c2.y, b3, 26.f});
    if (ui.button("btn_bake_body_2k", "Bake Body UV (2K)").clicked && !busy) {
        std::vector<std::string> args = {"bake-body", "--resolution", "2048"};
        if (sel != nullptr && !sel->arrays_path.empty()) {
            args.push_back("--arrays");
            args.push_back(sel->arrays_path);
        }
        ctx.startAction("bake-body", args);
    }
    char av_btn[40];
    std::snprintf(av_btn, sizeof(av_btn), "Avatar: %s", ctx.current_avatar_id);
    ui.place({c2.x + 2.f * (b3 + 6.f), c2.y, b3, 26.f});
    if (ui.button("btn_head_avatar", av_btn).clicked) {
        ctx.cycleAvatar(busy);
    }

    if (!head_on) {
        return;
    }

    const Box c1 = drawGroupCard(
        ui, "card_head_fit",
        "2. Lokální fit hlavy a 3D náhled mimiky (fallback)",
        "Volitelný lokální fit hlavy, pokud nechceš použít zapečenou banku z AvatarBanks výše.",
        {box.x, cur_y + 86.f, box.w, 80.f});
    const float b2 = (c1.w - 8.f) * 0.5f;
    ui.place({c1.x, c1.y, b2, 26.f});
    if (ui.button("btn_fit_head", "Fit Head + 4K UV").clicked && !busy) {
        std::vector<std::string> args = {
            "fit-head",
            "--out-dir", resolveOutPath(ctx.repo_root, "data/derived/editor"),
            "--bake-res", "1024",
        };
        if (sel != nullptr) {
            if (!sel->meta_dir.empty()) {
                args.push_back("--meta-dir");
                args.push_back(sel->meta_dir);
            }
            if (!sel->video_path.empty()) {
                args.push_back("--video");
                args.push_back(sel->video_path);
            }
        }
        ctx.startAction("fit-head", args);
    }
    ui.place({c1.x + b2 + 8.f, c1.y, b2, 26.f});
    if (ui.button("btn_apply_mimic", "Render Mimic -> 3D").clicked && !busy) {
        char j_s[16], sm_s[16], br_s[16], bl_s[16], gy_s[16], gp_s[16];
        std::snprintf(j_s, sizeof(j_s), "%.3f", ctx.controls.jaw_open);
        std::snprintf(sm_s, sizeof(sm_s), "%.3f", ctx.controls.smile);
        std::snprintf(br_s, sizeof(br_s), "%.3f", ctx.controls.brow_raise);
        std::snprintf(bl_s, sizeof(bl_s), "%.3f", ctx.controls.blink);
        std::snprintf(gy_s, sizeof(gy_s), "%.3f", ctx.controls.gaze_yaw);
        std::snprintf(gp_s, sizeof(gp_s), "%.3f", ctx.controls.gaze_pitch);
        ctx.startAction("render-head", {
            "render-head",
            "--jaw-open", j_s,
            "--smile", sm_s,
            "--brow-raise", br_s,
            "--blink", bl_s,
            "--gaze-yaw", gy_s,
            "--gaze-pitch", gp_s,
        });
    }

    const Box c3 = drawGroupCard(
        ui, "card_head_insp",
        "3. Inspekce hlavy v pravém okně",
        nullptr,
        {box.x, cur_y + 172.f, box.w, 84.f});
    const float b4 = (c3.w - 18.f) / 4.f;
    const char* hv_ids[4] = {"hv_3d", "hv_ren", "hv_uv", "hv_pts"};
    const char* hv_lbls[4] = {"3D Viewport", "Head Render", "4K UV Atlas", "3D Points"};
    for (int i = 0; i < 4; ++i) {
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), ctx.head_view_mode == i ? "[%s]" : "%s", hv_lbls[i]);
        ui.place({c3.x + static_cast<float>(i) * (b4 + 6.f), c3.y, b4, 24.f});
        if (ui.button(hv_ids[i], lbl).clicked) {
            ctx.head_view_mode = i;
        }
    }
    char hbuf[220];
    if (ctx.head_summary.loaded) {
        std::snprintf(hbuf, sizeof(hbuf), "Hlava [%s]: holdout_lm=%.2f px | sdf=%.2f px | flips=%d | 4K pokrytí=%.1f%%",
                      ctx.head_summary.subject.c_str(), ctx.head_summary.holdout_lm_px, ctx.head_summary.sdf_px,
                      ctx.head_summary.flips, ctx.head_summary.bake_coverage * 100.0);
    } else {
        std::snprintf(hbuf, sizeof(hbuf), "Aktivní banka hlavy: %s", ctx.head_mod->activeBankLabel().c_str());
    }
    ui.place({c3.x, c3.y + 30.f, c3.w, 18.f});
    ui.textFont(Font::Label, hbuf, ctx.head_summary.loaded ? Ink::Text : Ink::Hint);
}

}  // namespace avatar_one::ui
