// @component avatar-one-ui-app
// @purpose   AvatarOneApp live job progress banner, IoU/keypoint fit quality bars, loss curve sparkline, and computing badge.
// @depends   avatar-one-ui-core, gui, view
#include "avatar_one/avatar_one_app.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace avatar_one::ui {

using namespace ithaca::view;

namespace {

double effectiveJobProgress(const WorkflowState& snap) {
    double p = snap.training().progress;
    for (const auto& st : snap.stages()) {
        if (st.status == "running" || st.status == "ok" || st.status == "done" || st.status == "check") {
            p = std::max(p, st.progress);
        }
    }
    return std::clamp(p, 0.0, 1.0);
}

std::string activeStageDetail(const WorkflowState& snap) {
    const auto& stages = snap.stages();
    for (auto it = stages.rbegin(); it != stages.rend(); ++it) {
        if (it->status == "running" && !it->detail.empty()) {
            return it->stage + " — " + it->detail;
        }
    }
    if (!snap.training().active_detail.empty()) {
        return snap.training().active_detail;
    }
    if (!stages.empty() && !stages.back().detail.empty()) {
        return stages.back().stage + " — " + stages.back().detail;
    }
    return "Processing pipeline stage...";
}

}  // namespace

void AvatarOneApp::drawViewportComputingBadge(Canvas* ov, Box vp_box, const WorkflowState& snap, bool busy) {
    if (!ov || !busy) return;
    const double elapsed = std::max(0.0, last_time_ - job_start_time_);
    const double prog = effectiveJobProgress(snap);
    char txt[160];
    if (prog > 0.01) {
        std::snprintf(txt, sizeof(txt), "COMPUTING: %s (%3.0f%% · %.1fs)",
                      active_action_label_.c_str(), prog * 100.0, elapsed);
    } else {
        std::snprintf(txt, sizeof(txt), "COMPUTING: %s (%.1fs)",
                      active_action_label_.c_str(), elapsed);
    }
    const float pill_w = std::min(vp_box.w - 24.f, std::max(210.f, ov->textWidth(txt, Font::Label) + 42.f));
    const Box pill{vp_box.x + vp_box.w - pill_w - 10.f, vp_box.y + 10.f, pill_w, 28.f};
    ov->glow(pill, Paint(Ink::Apricot, 0.35f), 8.f, 0.55f);
    ov->rect(pill, Paint(Ink::Panel, 0.92f), 14.f);
    ov->frame(pill, Ink::Apricot, 14.f, 1.5f);
    const float t = static_cast<float>(last_time_);
    const float a0 = t * 5.0f;
    ov->arc({pill.x + 16.f, pill.y + 14.f}, 6.5f, a0, a0 + 4.3f, Ink::Apricot, 2.2f);
    ov->textFit({pill.x + 28.f, pill.y + 7.f}, txt, pill_w - 36.f, Ink::Text, Font::Label, Align::Left);
}

void AvatarOneApp::drawLiveProgressMonitor(Ui& ui, Box box, const WorkflowState& snap, bool busy) {
    Canvas& c = ui.canvas("live_progress_monitor", box);
    c.rect(box, Ink::Panel, 6.f);
    c.frame(box, busy ? Ink::Apricot : Ink::LineSoft, 6.f, busy ? 1.5f : 1.f);

    const float pad = 10.f;
    float y = box.y + pad;
    const float w = box.w - 2.f * pad;
    const int last_rc = runner_.lastExitCode();
    const double prog = effectiveJobProgress(snap);
    const float t = static_cast<float>(last_time_);

    const Box banner{box.x + pad, y, w, 52.f};
    if (busy) {
        const double elapsed = std::max(0.0, last_time_ - job_start_time_);
        c.glow(banner, Paint(Ink::Apricot, 0.35f), 10.f, 0.55f);
        c.rect(banner, Paint(Ink::Apricot, 0.14f), 6.f);
        c.frame(banner, Ink::Apricot, 6.f, 1.6f);

        const float a0 = t * 4.8f;
        c.arc({banner.x + 20.f, banner.y + 22.f}, 9.5f, a0, a0 + 4.3f, Ink::Apricot, 2.6f);

        char top_txt[200];
        if (prog > 0.01) {
            std::snprintf(top_txt, sizeof(top_txt), "COMPUTING: %s  |  %3.0f%%  |  %.1fs",
                          active_action_label_.c_str(), prog * 100.0, elapsed);
        } else {
            std::snprintf(top_txt, sizeof(top_txt), "COMPUTING: %s  |  working...  |  %.1fs",
                          active_action_label_.c_str(), elapsed);
        }
        const bool can_follow_live = (active_action_tag_ == "infer-nn");
        const float text_right_margin = can_follow_live ? 262.f : 150.f;
        const std::string detail = activeStageDetail(snap);
        c.textFit({banner.x + 38.f, banner.y + 6.f}, top_txt, w - text_right_margin, Ink::Text, Font::Label, Align::Left);
        c.textFit({banner.x + 38.f, banner.y + 23.f}, detail.c_str(), w - text_right_margin, Ink::Apricot, Font::Label, Align::Left);

        if (can_follow_live) {
            ui.place({banner.x + banner.w - 220.f, banner.y + 8.f, 110.f, 26.f});
            if (ui.button("btn_follow_live", live_preview_.followLive() ? "Live: ON" : "Live: OFF").clicked) {
                live_preview_.toggleFollowLive();
            }
        }
        ui.place({banner.x + banner.w - 104.f, banner.y + 8.f, 96.f, 26.f});
        if (ui.button("btn_cancel", "Cancel Job").clicked) {
            runner_.cancel();
        }

        const Box pb{banner.x + 8.f, banner.y + banner.h - 10.f, banner.w - 16.f, 6.f};
        c.rect(pb, Ink::Trough, 3.f);
        if (prog > 0.01) {
            c.rect({pb.x, pb.y, pb.w * static_cast<float>(prog), pb.h}, Ink::Apricot, 3.f);
        } else {
            const float run_w = pb.w * 0.28f;
            const float phase = std::fmod(t * 0.65f, 1.0f);
            const float rx = pb.x + (pb.w - run_w) * (0.5f - 0.5f * std::cos(phase * 6.2831853f));
            c.rect({rx, pb.y, run_w, pb.h}, Ink::Apricot, 3.f);
        }
    } else if (last_rc != 0) {
        c.rect(banner, Paint(Ink::Rose, 0.14f), 6.f);
        c.frame(banner, Ink::Rose, 6.f, 1.4f);
        char etxt[200];
        std::snprintf(etxt, sizeof(etxt), "FAILED: %s (exit code %d) — see log tail on the right",
                      last_failed_tag_.empty() ? "workflow" : last_failed_tag_.c_str(), last_rc);
        c.textFit({banner.x + 12.f, banner.y + 16.f}, etxt, w - 24.f, Ink::Rose, Font::Label, Align::Left);
    } else if ((last_time_ - job_done_time_) < 5.0 && !last_done_label_.empty()) {
        c.rect(banner, Paint(Ink::Sage, 0.14f), 6.f);
        c.frame(banner, Ink::Sage, 6.f, 1.4f);
        char dtxt[200];
        std::snprintf(dtxt, sizeof(dtxt), "DONE: %s completed in %.1fs",
                      last_done_label_.c_str(), last_job_duration_);
        c.textFit({banner.x + 12.f, banner.y + 16.f}, dtxt, w - 24.f, Ink::Sage, Font::Label, Align::Left);
    } else {
        c.rect(banner, Ink::Trough, 6.f);
        c.frame(banner, Ink::LineSoft, 6.f, 1.f);
        const auto& tr = snap.training();
        char itxt[200];
        if (tr.total_steps > 0) {
            std::snprintf(itxt, sizeof(itxt), "READY (IDLE)  |  FitNet cumul %d steps (%d runs, %d clips)  |  Select any action above",
                          tr.total_steps, tr.runs, tr.n_clips);
        } else {
            std::snprintf(itxt, sizeof(itxt), "READY (IDLE)  |  Select a step and click any action to run live in editor");
        }
        c.textFit({banner.x + 12.f, banner.y + 16.f}, itxt, w - 24.f, Ink::Hint, Font::Label, Align::Left);
    }
    y += 58.f;

    float cur_iou = preview_clip_.mean_iou_pct;
    float cur_kp = preview_clip_.mean_kp_err_px;
    if (!preview_clip_.empty()) {
        const int idx = std::clamp(playback_.frame_index, 0, preview_clip_.frameCount() - 1);
        const auto& fr = preview_clip_.frames[static_cast<size_t>(idx)];
        if (fr.iou_pct > 0.0f) cur_iou = fr.iou_pct;
        if (fr.kp_err_px > 0.0f) cur_kp = fr.kp_err_px;
    }
    char fit_hdr[180];
    if (has_prev_fit_metrics_) {
        const float d_iou = preview_clip_.mean_iou_pct - prev_iou_pct_;
        const float d_kp = preview_clip_.mean_kp_err_px - prev_kp_err_px_;
        std::snprintf(fit_hdr, sizeof(fit_hdr),
                      "Fit [%s]  IoU %.1f%% (%+.1f%%) | kp %.1fpx (%+.1f) | coll %.1fmm | foot %.1fmm",
                      preview_clip_.solver.empty() ? "none" : preview_clip_.solver.c_str(),
                      cur_iou, d_iou, cur_kp, d_kp,
                      preview_clip_.collision_mm, preview_clip_.footprint_err_mm);
    } else {
        std::snprintf(fit_hdr, sizeof(fit_hdr),
                      "Fit [%s]  IoU %.1f%% (avg %.1f%%) | kp %.1fpx | coll %.1fmm | foot %.1fmm",
                      preview_clip_.solver.empty() ? "none" : preview_clip_.solver.c_str(),
                      cur_iou, preview_clip_.mean_iou_pct, cur_kp,
                      preview_clip_.collision_mm, preview_clip_.footprint_err_mm);
    }
    c.textFit({box.x + pad, y}, fit_hdr, w, Ink::Text, Font::Label, Align::Left);
    y += 18.f;

    const float bar_w = (w - 12.f) * 0.5f;
    const float bar_h = 8.f;
    const Box iou_bg{box.x + pad, y, bar_w, bar_h};
    c.rect(iou_bg, Ink::Trough, 4.f);
    const float iou_frac = std::clamp(cur_iou / 100.0f, 0.0f, 1.0f);
    const Ink iou_ink = (cur_iou >= 75.0f) ? Ink::Sage : (cur_iou >= 55.0f ? Ink::Apricot : Ink::Rose);
    if (iou_frac > 0.01f) {
        c.rect({iou_bg.x, iou_bg.y, bar_w * iou_frac, bar_h}, iou_ink, 4.f);
    }
    const Box kp_bg{box.x + pad + bar_w + 12.f, y, bar_w, bar_h};
    c.rect(kp_bg, Ink::Trough, 4.f);
    const float kp_score = std::clamp(1.0f - (cur_kp / 25.0f), 0.05f, 1.0f);
    const Ink kp_ink = (cur_kp <= 5.0f) ? Ink::Sage : (cur_kp <= 12.0f ? Ink::Apricot : Ink::Rose);
    c.rect({kp_bg.x, kp_bg.y, bar_w * kp_score, bar_h}, kp_ink, 4.f);
    y += 14.f;

    const float bot_h = std::max(54.f, (box.y + box.h - pad) - y);
    const float half_w = (w - 10.f) * 0.5f;
    const Box spark{box.x + pad, y, half_w, bot_h};
    const Box log_box{box.x + pad + half_w + 10.f, y, half_w, bot_h};

    c.rect(spark, Ink::Trough, 4.f);
    c.frame(spark, Ink::LineSoft, 4.f, 1.f);
    const auto& tr = snap.training();
    char sp_hdr[96];
    if (!tr.loss_history.empty()) {
        std::snprintf(sp_hdr, sizeof(sp_hdr), "Loss: %.4f -> %.4f (step %d/%d)",
                      tr.loss_history.front(), tr.loss_history.back(), tr.step, tr.steps);
    } else {
        std::snprintf(sp_hdr, sizeof(sp_hdr), "Loss Curve (runs during NN / RL training)");
    }
    c.textFit({spark.x + 6.f, spark.y + 4.f}, sp_hdr, spark.w - 12.f, Ink::Hint, Font::Label, Align::Left);
    if (tr.loss_history.size() >= 2) {
        float lo = tr.loss_history.front();
        float hi = tr.loss_history.front();
        for (float v : tr.loss_history) {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        const float span = std::max(hi - lo, 1e-4f);
        const size_t n = tr.loss_history.size();
        for (size_t i = 1; i < n; ++i) {
            const float x0 = spark.x + 6.f + (spark.w - 12.f) * (static_cast<float>(i - 1) / static_cast<float>(n - 1));
            const float x1 = spark.x + 6.f + (spark.w - 12.f) * (static_cast<float>(i) / static_cast<float>(n - 1));
            const float y0 = spark.y + spark.h - 6.f - (spark.h - 26.f) * ((tr.loss_history[i - 1] - lo) / span);
            const float y1 = spark.y + spark.h - 6.f - (spark.h - 26.f) * ((tr.loss_history[i] - lo) / span);
            c.line(Vec{x0, y0}, Vec{x1, y1}, Ink::Aqua, 2.0f);
        }
    }

    c.rect(log_box, Ink::Trough, 4.f);
    c.frame(log_box, Ink::LineSoft, 4.f, 1.f);
    float ly = log_box.y + 4.f;
    const auto& stages = snap.stages();
    const size_t st_start = stages.size() > 3 ? stages.size() - 3 : 0;
    for (size_t i = st_start; i < stages.size() && ly + 15.f <= log_box.y + log_box.h - 2.f; ++i) {
        const auto& st = stages[i];
        char sline[180];
        std::snprintf(sline, sizeof(sline), "[%s %3.0f%%] %s: %s",
                      st.status.c_str(), st.progress * 100.0, st.stage.c_str(), st.detail.c_str());
        const Ink ink = (st.status == "running") ? Ink::Apricot : (st.status == "ok" ? Ink::Sage : Ink::Text);
        c.textFit({log_box.x + 6.f, ly}, sline, log_box.w - 12.f, ink, Font::Label, Align::Left);
        ly += 15.f;
    }
    const auto& logs = snap.logLines();
    const size_t lg_start = logs.size() > 4 ? logs.size() - 4 : 0;
    for (size_t i = lg_start; i < logs.size() && ly + 14.f <= log_box.y + log_box.h - 2.f; ++i) {
        c.textFit({log_box.x + 6.f, ly}, logs[i].c_str(), log_box.w - 12.f, Ink::Hint, Font::Label, Align::Left);
        ly += 14.f;
    }
}

}  // namespace avatar_one::ui
