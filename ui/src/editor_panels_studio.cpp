// @component avatar-one-ui-panels
// @purpose   Pipeline training, physics muscle RL, and interactive 3D Studio panels (steps 5..6) over ithaca::view::Ui.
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

void drawStepTrainRL(Ui& ui, Box box, bool busy, PanelContext& ctx) {
    const ClipEntry* sel = ctx.catalog.selected();
    const auto checked = ctx.catalog.checkedArraysPaths();
    const float b2 = (box.w - 28.f) * 0.5f;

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

    const Box c2 = drawGroupCard(
        ui, "card_stu_pose",
        "2. Živé ovládání pozice, mimiky a gest",
        nullptr,
        {box.x, box.y + 88.f, box.w, std::max(250.f, box.h - 88.f)});
    drawGestureController(ui, c2, busy, ctx);
}

}  // namespace avatar_one::ui
