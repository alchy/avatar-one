// @component avatar-one-ui-panels
// @purpose   The 6 workflow step panels (Video, Contours, MotionFit, HeadUV, TrainRL, Studio) over ithaca::view::Ui.
// @depends   avatar-one-ui-core, head-hook, view
#include "avatar_one/editor_panels.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace avatar_one::ui {

using namespace ithaca::view;

namespace {

std::string resolveOutPath(const std::string& repo_root, const std::string& rel) {
    if (repo_root.empty()) return rel;
    return (std::filesystem::path(repo_root) / rel).string();
}

void drawGestureController(Ui& ui, Box box, bool busy, PanelContext& ctx) {
    float y = box.y;
    const float gap = 10.f;
    const float cw = (box.w - gap) * 0.5f;
    const float col1 = box.x;
    const float col2 = box.x + cw + gap;

    // Row 0: Treadmill toggle + Avatar switcher | Walk speed
    const float half_c1 = (cw - 6.f) * 0.5f;
    ui.place({col1, y + 12.f, half_c1, 24.f});
    if (ui.button("btn_treadmill", ctx.controls.treadmill_mode ? "Treadmill: ON" : "Treadmill: OFF").clicked) {
        ctx.controls.treadmill_mode = !ctx.controls.treadmill_mode;
    }
    char av_btn[32];
    std::snprintf(av_btn, sizeof(av_btn), "Avatar: %s", ctx.current_avatar_id + 7);
    ui.place({col1 + half_c1 + 6.f, y + 12.f, half_c1, 24.f});
    if (ui.button("btn_studio_avatar", av_btn).clicked) {
        ctx.cycleAvatar(busy);
    }
    drawMatrixSlider(ui, "sl_walk_spd", "Walk speed (x)", ctx.controls.walk_speed,
                     SliderSpec{0.f, 2.5f, 1.f, "%.2fx"}, {col2, y, cw, 38.f});
    y += 42.f;

    // Clean 2x3 matrix of sliders (labels above bars -> zero overlap!)
    drawMatrixSlider(ui, "sl_arm_l", "Arm L lift", ctx.controls.arm_l_lift,
                     SliderSpec{-0.5f, 1.f, 0.f, "%.2f"}, {col1, y, cw, 38.f});
    drawMatrixSlider(ui, "sl_arm_r", "Arm R lift", ctx.controls.arm_r_lift,
                     SliderSpec{-0.5f, 1.f, 0.f, "%.2f"}, {col2, y, cw, 38.f});
    y += 42.f;

    drawMatrixSlider(ui, "sl_arm_spr", "Arm spread", ctx.controls.arm_spread,
                     SliderSpec{-0.4f, 0.8f, 0.f, "%.2f"}, {col1, y, cw, 38.f});
    drawMatrixSlider(ui, "sl_jaw", "Jaw open", ctx.controls.jaw_open,
                     SliderSpec{0.f, 1.f, 0.f, "%.2f"}, {col2, y, cw, 38.f});
    y += 42.f;

    drawMatrixSlider(ui, "sl_smile", "Smile", ctx.controls.smile,
                     SliderSpec{0.f, 1.f, 0.15f, "%.2f"}, {col1, y, cw, 38.f});
    drawMatrixSlider(ui, "sl_brow", "Brow raise", ctx.controls.brow_raise,
                     SliderSpec{-1.f, 1.f, 0.f, "%.2f"}, {col2, y, cw, 38.f});
    y += 42.f;

    // Gesture matrix row (5 equal cells)
    const char* g_ids[5] = {"g_nod", "g_shake", "g_shrug", "g_tilt", "g_open"};
    const char* g_names[5] = {"nod", "shake", "shrug", "tilt", "open_hands"};
    const float bw = (box.w - 24.f) / 5.f;
    for (int i = 0; i < 5; ++i) {
        ui.place({box.x + static_cast<float>(i) * (bw + 6.f), y, bw, 24.f});
        if (ui.button(g_ids[i], g_names[i]).clicked) {
            ctx.controls.triggerGesture(g_names[i]);
        }
    }
    y += 30.f;

    // Multi-cue Behavior editor row (4 aligned buttons)
    char cue_btn[64];
    std::snprintf(cue_btn, sizeof(cue_btn), "+ Cue (%zu)", ctx.controls.cues.size());
    const float b4 = (box.w - 18.f) / 4.f;
    ui.place({box.x, y, b4, 24.f});
    if (ui.button("btn_add_cue", cue_btn).clicked) {
        ctx.controls.addCurrentCue();
    }
    ui.place({box.x + (b4 + 6.f), y, b4, 24.f});
    if (ui.button("btn_undo_cue", "Undo Cue").clicked) {
        ctx.controls.removeLastCue();
    }
    ui.place({box.x + 2.f * (b4 + 6.f), y, b4, 24.f});
    if (ui.button("btn_reset_expr", "Reset All").clicked) {
        ctx.controls.resetExpression();
        ctx.controls.clearCues();
        ctx.controls.walk_speed = 1.0f;
        ctx.controls.arm_l_lift = 0.0f;
        ctx.controls.arm_r_lift = 0.0f;
        ctx.controls.arm_spread = 0.0f;
    }
    ui.place({box.x + 3.f * (b4 + 6.f), y, b4, 24.f});
    if (ui.button("btn_export_beh", "Run Cues -> 3D").clicked && !busy) {
        const std::filesystem::path out_file = resolveOutPath(ctx.repo_root, "out/editor_behavior.json");
        std::error_code ec;
        std::filesystem::create_directories(out_file.parent_path(), ec);
        std::ofstream ofs(out_file);
        if (ofs) {
            ofs << ctx.controls.toBehaviorJson("Interactive cue from avatar-one-gui");
            ofs.close();
            ctx.controls.behavior_path = out_file.string();
            std::vector<std::string> args = {"run-behavior", "--program", ctx.controls.behavior_path, "--out", ctx.preview_json_path};
            if (const ClipEntry* sel = ctx.catalog.selected(); sel != nullptr && !sel->arrays_path.empty()) {
                args.push_back("--clip");
                args.push_back(sel->arrays_path);
            }
            ctx.startAction("run-behavior", args);
        }
    }
    y += 30.f;

    // Real extracted gestures from preview_frames.json / gestures.json
    if (!ctx.gestures.items.empty()) {
        const size_t max_show = std::min<size_t>(ctx.gestures.items.size(), 4);
        const float gw = (box.w - 6.f * static_cast<float>(max_show - 1)) / static_cast<float>(max_show);
        for (size_t i = 0; i < max_show; ++i) {
            const auto& g = ctx.gestures.items[i];
            char gid[32];
            char glbl[64];
            std::snprintf(gid, sizeof(gid), "eg_%zu", i);
            std::snprintf(glbl, sizeof(glbl), "%s [%d-%d]", g.name.c_str(), g.start_frame, g.end_frame);
            ui.place({box.x + static_cast<float>(i) * (gw + 6.f), y, gw, 24.f});
            if (ui.button(gid, glbl).clicked && !ctx.preview_clip.empty()) {
                ctx.playback.playRange(g.start_frame, g.end_frame, ctx.preview_clip);
            }
        }
    }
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
    // Card 1: Add / Scan source videos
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

    // Card 2: Clip Browser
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
    // Card 1: 2D Pose & Camera Extraction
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

    // Card 2: Silhouette, DIS Flow & 3D Mesh Build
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
        ctx.startAction("export-preview", {
            "export-preview",
            "--arrays", sel->arrays_path,
            "--with-mirror",
            "--avatar", ctx.current_avatar_id,
            "--out", ctx.preview_json_path,
        });
    }

    // Card 3: 1:1 Contour Inspection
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

    // Card 4: Diagnostics Summary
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
    // Card 1: Spacetime/1 Precise Motion Solver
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

    // Card 2: Fast FitNet Neural Inference
    const Box c2 = drawGroupCard(
        ui, "card_mot_fn",
        "2. Rychlý 3D fit neuronovou sítí — FitNet",
        "Okamžitý odhad pózy z natrénované sítě FitNet. '0 IK' = čistý výstup sítě, '+35 IK' = dotažení na klouby.",
        {box.x, box.y + 88.f, box.w, 82.f});
    ui.place({c2.x, c2.y, b2, 26.f});
    if (ui.button("btn_wf_fn_fast", "FitNet Fast (0 IK)").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        ctx.startAction("infer-nn", {"infer-nn", "--arrays", sel->arrays_path, "--refine", "0", "--out", ctx.preview_json_path});
    }
    ui.place({c2.x + b2 + 8.f, c2.y, b2, 26.f});
    if (ui.button("btn_wf_fn_ik", "FitNet + 35 IK Refine").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        ctx.startAction("infer-nn", {"infer-nn", "--arrays", sel->arrays_path, "--refine", "35", "--out", ctx.preview_json_path});
    }

    // Card 3: Body Shape & Proportions
    const Box c3 = drawGroupCard(
        ui, "card_mot_body",
        "3. Tvar a proporce postavy (délky kostí & šířka)",
        "Přizpůsobí rozměry 3D těla konkrétní osobě ve videu. Výsledek zkontroluj v režimu Just Meshes / Wireframe.",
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

    // Card 4: 3D Posture Diagnostics Summary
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

    // Card 0 (Hook): Připojení fitované hlavy (připravené přes ./run-gui-head.sh) nebo Disabled Notice (--no-head)
    const bool head_on = (ctx.head_mod != nullptr && ctx.head_mod->enabled());
    const float bank_h = head_on ? 104.f : 56.f;
    if (ctx.head_mod != nullptr) {
        if (ctx.head_mod->drawBankSelectorCard(ui, {box.x, box.y, box.w, bank_h}, busy) &&
            !busy && sel != nullptr && !sel->arrays_path.empty()) {
            ctx.selectClipEntry(ctx.catalog.selected_index, busy, /*force_rebuild=*/true);
        }
    }
    const float cur_y = box.y + bank_h + 6.f;

    // Card 1: Full-Body UV Texture Baking (always available — belongs to body!)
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

    // If head module is disabled (--no-head), hide all head-specific fit/inspector controls!
    if (!head_on) {
        return;
    }

    // Card 3: Legacy / Local Head Fit & Mimic Render (only when head module is enabled)
    const Box c1 = drawGroupCard(
        ui, "card_head_fit",
        "3. Lokální fit hlavy a 3D náhled mimiky (fallback)",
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

    // Card 4: Head Inspector Mode & Metrics
    const Box c3 = drawGroupCard(
        ui, "card_head_insp",
        "4. Inspekce hlavy v pravém okně",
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

void drawStepTrainRL(Ui& ui, Box box, bool busy, PanelContext& ctx) {
    const ClipEntry* sel = ctx.catalog.selected();
    const auto checked = ctx.catalog.checkedArraysPaths();
    const float b2 = (box.w - 28.f) * 0.5f;

    // Card 1: FitNet Cumulative Training
    const Box c1 = drawGroupCard(
        ui, "card_tr_nn",
        "1. Kumulativní učení sítě FitNet (17 fyzikálních pravidel)",
        "Doučuje FitNet na všech klipech (+ [x] ze seznamu) se zrcadlením, couváním, DIS tokem a gravitační rovnováhou.",
        {box.x, box.y, box.w, 82.f});
    char tlbl[64];
    if (!checked.empty()) {
        std::snprintf(tlbl, sizeof(tlbl), "Train FitNet (+%zu označených)", checked.size());
    } else {
        std::snprintf(tlbl, sizeof(tlbl), "Train FitNet (All, 200 kroků)");
    }
    ui.place({c1.x, c1.y, b2, 26.f});
    if (ui.button("btn_train_nn", tlbl).clicked && !busy) {
        std::vector<std::string> args = {"train-nn", "--all", "--steps", "200"};
        if (!checked.empty()) {
            args.push_back("--arrays");
            for (const auto& p : checked) args.push_back(p);
        }
        ctx.startAction("train-nn", args);
    }
    ui.place({c1.x + b2 + 8.f, c1.y, b2, 26.f});
    if (ui.button("btn_infer_nn", "Otestovat FitNet na klipu -> 3D").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        ctx.startAction("infer-nn", {"infer-nn", "--arrays", sel->arrays_path, "--out", ctx.preview_json_path});
    }

    // Card 2: MotionGen Generator Training
    const Box c2 = drawGroupCard(
        ui, "card_tr_mg",
        "2. Generátor syntetické chůze — MotionGen",
        "Natrénuje generátor pro plynulou chůzi ovládanou slidery rychlosti a rukou v kroku 6. 3D Studio.",
        {box.x, box.y + 88.f, box.w, 82.f});
    ui.place({c2.x, c2.y, b2, 26.f});
    if (ui.button("btn_train_mg", "Train MotionGen (300 kroků)").clicked && !busy) {
        ctx.startAction("gen-motion", {
            "gen-motion", "--train-all", "--train-steps", "300",
            "--frames", "60", "--out", ctx.preview_json_path,
        });
    }
    ui.place({c2.x + b2 + 8.f, c2.y, b2, 26.f});
    if (ui.button("btn_cmp_st", "Načíst uložený ST/1 fit").clicked && !busy) {
        ctx.preview_json_path = resolveOutPath(ctx.repo_root, "data/derived/editor/preview_frames.json");
        ctx.preview_mesh_bin_path = resolveOutPath(ctx.repo_root, "data/derived/editor/preview_mesh.bin");
        ctx.preview_mesh_json_path = resolveOutPath(ctx.repo_root, "data/derived/editor/preview_mesh.json");
        ctx.reloadSavedFit();
    }

    // Card 3: Physics Muscle RL
    const Box c3 = drawGroupCard(
        ui, "card_tr_rl",
        "3. Fyzikální RL chůze s 20 pseudo-svaly + prodloužená CoM spline",
        "Učí síly 20 svalů tak, aby avatar pokračoval po CoM dráze bez pádu a skluzu (ukládá zvlášť do preview_muscle_rl).",
        {box.x, box.y + 176.f, box.w, 82.f});
    const std::string rl_out = resolveOutPath(ctx.repo_root, "data/derived/editor/preview_muscle_rl.json");
    ui.place({c3.x, c3.y, b2, 26.f});
    if (ui.button("btn_rl_80", "Train Muscle RL (40 epizod)").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        ctx.preview_json_path = rl_out;
        const auto rl_dir = std::filesystem::path(rl_out).parent_path();
        ctx.preview_mesh_bin_path = (rl_dir / "preview_mesh.bin").string();
        ctx.preview_mesh_json_path = (rl_dir / "preview_mesh.json").string();
        ctx.startAction("train-muscle-rl", {
            "train-muscle-rl",
            "--arrays", sel->arrays_path,
            "--episodes", "40",
            "--steps", "90",
            "--out", rl_out,
        });
    }
    ui.place({c3.x + b2 + 8.f, c3.y, b2, 26.f});
    if (ui.button("btn_rl_160", "Train Muscle RL (120 epizod)").clicked && !busy && sel != nullptr && !sel->arrays_path.empty()) {
        ctx.preview_json_path = rl_out;
        const auto rl_dir = std::filesystem::path(rl_out).parent_path();
        ctx.preview_mesh_bin_path = (rl_dir / "preview_mesh.bin").string();
        ctx.preview_mesh_json_path = (rl_dir / "preview_mesh.json").string();
        ctx.startAction("train-muscle-rl", {
            "train-muscle-rl",
            "--arrays", sel->arrays_path,
            "--episodes", "120",
            "--steps", "120",
            "--out", rl_out,
        });
    }
}

void drawStepStudio(Ui& ui, Box box, bool busy, PanelContext& ctx) {
    const ClipEntry* sel = ctx.catalog.selected();
    // Card 1: Neural Synthesis & Export
    const Box c1 = drawGroupCard(
        ui, "card_stu_export",
        "1. Syntéza pohybu a export hotového avatara (MP4 / GLB)",
        "Vygeneruj novou sekvenci nebo vyexportuj hotový 3D avatar (GLB s napojenou hlavou / MP4 video).",
        {box.x, box.y, box.w, 82.f});
    const float b5 = (c1.w - 20.f) / 5.f;
    ui.place({c1.x, c1.y, b5, 24.f});
    if (ui.button("btn_gen_motion", "Gen Neural").clicked && !busy) {
        char ws[16], al[16], ar[16];
        std::snprintf(ws, sizeof(ws), "%.2f", ctx.controls.walk_speed);
        std::snprintf(al, sizeof(al), "%.2f", ctx.controls.arm_l_lift);
        std::snprintf(ar, sizeof(ar), "%.2f", ctx.controls.arm_r_lift);
        ctx.startAction("gen-motion", {
            "gen-motion",
            "--walk-speed", ws,
            "--arm-l", al,
            "--arm-r", ar,
            "--frames", "60",
            "--out", ctx.preview_json_path,
        });
    }
    ui.place({c1.x + (b5 + 5.f), c1.y, b5, 24.f});
    if (ui.button("btn_run_beh", "Studio Cue").clicked && !busy) {
        std::vector<std::string> args = {
            "run-behavior",
            "--program", resolveOutPath(ctx.repo_root, "examples/behaviors/studio_welcome.json"),
            "--out", ctx.preview_json_path,
        };
        if (sel != nullptr && !sel->arrays_path.empty()) {
            args.push_back("--clip");
            args.push_back(sel->arrays_path);
        }
        ctx.startAction("run-behavior", args);
    }
    ui.place({c1.x + 2.f * (b5 + 5.f), c1.y, b5, 24.f});
    if (ui.button("btn_rt_demo", "RT Demo").clicked && !busy) {
        ctx.startAction("runtime-demo", {"runtime-demo", "--frames", "60"});
    }
    ui.place({c1.x + 3.f * (b5 + 5.f), c1.y, b5, 24.f});
    if (ui.button("btn_export_mp4", "Export MP4").clicked && !busy) {
        std::vector<std::string> args = {"export-video", "--avatar", ctx.current_avatar_id};
        if (sel != nullptr && !sel->arrays_path.empty()) {
            args.push_back("--arrays");
            args.push_back(sel->arrays_path);
        }
        ctx.startAction("export-video", args);
    }
    ui.place({c1.x + 4.f * (b5 + 5.f), c1.y, b5, 24.f});
    if (ui.button("btn_export_glb", "Export GLB").clicked && !busy) {
        ctx.startAction("export-glb", {
            "export-glb",
            "--avatar", ctx.current_avatar_id,
            "--graft-head",
        });
    }

    // Card 2: Interactive Pose, Mimic & Gesture Controller
    const Box c2 = drawGroupCard(
        ui, "card_stu_pose",
        "2. Živé ovládání pozice, mimiky a gest",
        nullptr,
        {box.x, box.y + 88.f, box.w, std::max(250.f, box.h - 88.f)});
    drawGestureController(ui, c2, busy, ctx);
}

}  // namespace avatar_one::ui
