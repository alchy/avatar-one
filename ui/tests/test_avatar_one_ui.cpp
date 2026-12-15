// @component avatar-one-ui-tests
// @purpose   Headless CTest/doctest suite for ithaca-job-events/1, AvatarIntent/1, and WorkflowRunner.
// @depends   avatar-one-ui-core
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "avatar_one/editor_controls.h"
#include "avatar_one/job_event.h"
#include "avatar_one/preview_data.h"
#include "avatar_one/workflow_runner.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>

using namespace avatar_one::ui;

TEST_CASE("parseJobEventLine parses ithaca-job-events/1 NDJSON with metrics") {
    const std::string line =
        R"({"schema":"ithaca-job-events/1","ts":1797374000.5,"stage":"fit.head","status":"done","progress":1.0,"detail":"0 flips","metrics":{"holdout_lm_px":9.84,"sdf_px":8.90}})";
    JobEvent ev;
    REQUIRE(parseJobEventLine(line, ev));
    CHECK(ev.stage == "fit.head");
    CHECK(ev.status == "done");
    CHECK(ev.progress == doctest::Approx(1.0));
    CHECK(ev.detail == "0 flips");
    CHECK(ev.metrics.at("holdout_lm_px") == doctest::Approx(9.84));
    CHECK(ev.metrics.at("sdf_px") == doctest::Approx(8.90));

    WorkflowState st;
    st.applyEvent(ev);
    bool found = false;
    for (const auto& s : st.stages()) {
        if (s.stage == "fit.head") {
            found = true;
            CHECK(s.status == "done");
            CHECK(s.progress == doctest::Approx(1.0));
        }
    }
    CHECK(found);
}

TEST_CASE("parseAvatarIntentLine parses ithaca-avatar-intent/1 NDJSON from avatar-brain") {
    const std::string line =
        R"({"format":"ithaca-avatar-intent/1","turn_id":"t42","ts_s":12.5,"phase":"speaking","spoken_text":"Ahoj","gesture_hint":"nod","gaze_hint":"user","confidence":0.94})";
    AvatarIntentSummary intent;
    REQUIRE(parseAvatarIntentLine(line, intent));
    CHECK(intent.turn_id == "t42");
    CHECK(intent.phase == "speaking");
    CHECK(intent.gesture_hint == "nod");
    CHECK(intent.gaze_hint == "user");
    CHECK(intent.confidence == doctest::Approx(0.94));

    WorkflowState st;
    st.applyIntent(intent);
    CHECK(st.hasIntent());
    CHECK(st.lastIntent().spoken_text == "Ahoj");
}

TEST_CASE("WorkflowRunner invokes python -m avatar_one.sdk.workflow --version") {
    WorkflowConfig cfg;
    // Empty python_exe lets WorkflowRunner auto-detect AVATAR_ONE_PYTHON -> <repo>/.venv/bin/python -> python3
#ifdef AVATAR_ONE_REPO_ROOT
    cfg.repo_root = AVATAR_ONE_REPO_ROOT;
#endif
    WorkflowRunner runner(cfg);
    WorkflowState st;
    const auto res = runner.runSync({"--version"}, &st);
    CHECK(res.exit_code == 0);
    REQUIRE(!res.stdout_lines.empty());
    CHECK(res.stdout_lines.front().find("avatar-one sdk") != std::string::npos);
}

TEST_CASE("WorkflowRunner invokes runtime-demo and streams ithaca-job-events/1 + AvatarIntent/1") {
    WorkflowConfig cfg;
    // Empty python_exe lets WorkflowRunner auto-detect AVATAR_ONE_PYTHON -> <repo>/.venv/bin/python -> python3
#ifdef AVATAR_ONE_REPO_ROOT
    cfg.repo_root = AVATAR_ONE_REPO_ROOT;
#endif
    WorkflowRunner runner(cfg);
    WorkflowState st;
    const auto res = runner.runSync({"runtime-demo", "--frames", "12"}, &st);
    CHECK(res.exit_code == 0);
    CHECK(st.hasIntent());
    bool has_runtime_done = false;
    for (const auto& s : st.stages()) {
        if (s.stage.find("runtime") != std::string::npos && (s.status == "done" || s.status == "ok")) {
            has_runtime_done = true;
        }
    }
    CHECK(has_runtime_done);
}

TEST_CASE("FaceGestureState animates gestures, resets expression, and exports ithaca-behavior/1 JSON") {
    FaceGestureState fg;
    fg.jaw_open = 0.45f;
    fg.smile = 0.7f;
    fg.brow_raise = 0.25f;
    fg.blink = 0.1f;
    fg.gaze_yaw = 0.2f;
    fg.gaze_pitch = -0.1f;

    fg.triggerGesture("nod");
    CHECK(fg.active_gesture == "nod");
    fg.tick(0.35f);
    float yaw = 0.0f, pitch = 0.0f, roll = 0.0f, shoulder = 0.0f, hand = 0.0f;
    fg.currentGesturePose(yaw, pitch, roll, shoulder, hand);
    CHECK(pitch != doctest::Approx(0.0f));

    fg.triggerGesture("shrug");
    fg.tick(0.4f);
    fg.currentGesturePose(yaw, pitch, roll, shoulder, hand);
    CHECK(shoulder > 0.05f);

    const std::string json = fg.toBehaviorJson("Test pozdrav");
    CHECK(json.find("\"ithaca-behavior/1\"") != std::string::npos);
    CHECK(json.find("\"cues\"") != std::string::npos);
    CHECK(json.find("\"shrug\"") != std::string::npos);
    CHECK(json.find("Test pozdrav") != std::string::npos);

    for (int i = 0; i < 20; ++i) {
        fg.tick(0.1f);
    }
    CHECK(fg.active_gesture == "none");

    fg.resetExpression();
    CHECK(fg.jaw_open == doctest::Approx(0.0f));
    CHECK(fg.blink == doctest::Approx(0.0f));
}

TEST_CASE("WorkflowRunner invokes list-actions and returns ithaca-actions/1") {
    WorkflowConfig cfg;
#ifdef AVATAR_ONE_REPO_ROOT
    cfg.repo_root = AVATAR_ONE_REPO_ROOT;
#endif
    WorkflowRunner runner(cfg);
    WorkflowState st;
    const auto res = runner.runSync({"list-actions"}, &st);
    CHECK(res.exit_code == 0);
    std::string joined;
    for (const auto& l : res.stdout_lines) joined += l;
    CHECK(joined.find("ithaca-actions/1") != std::string::npos);
    CHECK(joined.find("fit-head") != std::string::npos);
    CHECK(joined.find("run-behavior") != std::string::npos);
}

TEST_CASE("WorkflowRunner invokes run-behavior on exported FaceGestureState JSON") {
    WorkflowConfig cfg;
#ifdef AVATAR_ONE_REPO_ROOT
    cfg.repo_root = AVATAR_ONE_REPO_ROOT;
#endif
    FaceGestureState fg;
    fg.smile = 0.6f;
    fg.jaw_open = 0.5f;
    fg.triggerGesture("nod");
    const auto tmp_path = std::filesystem::temp_directory_path() / "avatar_one_ui_test_behavior.json";
    {
        std::ofstream ofs(tmp_path);
        REQUIRE(ofs.good());
        ofs << fg.toBehaviorJson("Test C++ roundtrip");
    }

    WorkflowRunner runner(cfg);
    WorkflowState st;
    const auto res = runner.runSync({"run-behavior", "--program", tmp_path.string(), "--fps", "10"}, &st);
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);

    CHECK(res.exit_code == 0);
    CHECK(st.hasIntent());
    CHECK(st.lastIntent().gesture_hint == "nod");
}

TEST_CASE("ClipCatalog, PreviewClip (ithaca-preview/1), PlaybackState, and multi-cue Behavior draft") {
    ClipCatalog cat;
    const std::string clips_json = R"({
        "format": "ithaca-clips/1",
        "count": 2,
        "clips": [
            {"id": "101/0-105", "video": "101-shortclip", "segment": "0-105", "frames": 105, "arrays_path": "/tmp/a.npz"},
            {"id": "011/0-90", "video": "011-intro", "segment": "0-90", "frames": 90, "arrays_path": "/tmp/b.npz"}
        ]
    })";
    REQUIRE(cat.parseScanClipsJson(clips_json));
    REQUIRE(cat.clips.size() == 2);
    REQUIRE(cat.selected() != nullptr);
    CHECK(cat.selected()->frames == 105);
    cat.selectNext();
    CHECK(cat.selected()->frames == 90);
    cat.selectPrev();
    CHECK(cat.selected()->frames == 105);

    PreviewClip clip;
    const std::string prev_json = R"({
        "format": "ithaca-preview/1",
        "label": "101-shortclip",
        "fps": 30.0,
        "keypoint_names": ["pelvis", "head"],
        "edges": [[0, 1]],
        "frames": [
            {
                "frame": 0,
                "kp": [[0.0, 0.9, 0.0], [0.0, 1.7, 0.0]],
                "capsules": [[0.0, 0.9, 0.0, 0.0, 1.4, 0.0, 0.14]],
                "overlay_image": "data/derived/editor/overlay_frames/f_0000.jpg",
                "outline_2d": [[0.4, 0.2], [0.6, 0.2], [0.6, 0.8], [0.4, 0.8]],
                "face": {"jaw_open": 0.2, "smile": 0.5}
            },
            {"frame": 1, "kp": [[0.0, 0.9, 0.0], [0.02, 1.7, 0.0]], "face": {"jaw_open": 0.6, "smile": 0.7}},
            {"frame": 2, "kp": [[0.0, 0.9, 0.0], [0.04, 1.7, 0.0]], "face": {"jaw_open": 0.1, "smile": 0.4}}
        ],
        "gestures": [{"id": "arm_gesture_1", "kind": "open_hands", "start_frame": 1, "end_frame": 2}]
    })";
    REQUIRE(clip.parseFromJson(prev_json));
    CHECK(clip.frameCount() == 3);
    CHECK(clip.head_joint_index == 1);
    REQUIRE(clip.frames[0].capsules.size() == 1);
    CHECK(clip.frames[0].capsules[0].r == doctest::Approx(0.14f));
    CHECK(clip.frames[0].overlay_image == "data/derived/editor/overlay_frames/f_0000.jpg");
    CHECK(clip.frames[0].outline_2d.size() == 4);
    REQUIRE(clip.gestures.size() == 1);
    CHECK(clip.gestures[0].start_frame == 1);

    PlaybackState pb;
    pb.playRange(1, 2, clip);
    CHECK(pb.frame_index == 1);
    pb.tick(0.033f, clip);
    CHECK(pb.frame_index == 2);

    FaceGestureState fg;
    fg.triggerGesture("nod");
    fg.addCurrentCue("Prvni veta");
    fg.triggerGesture("shrug");
    fg.addCurrentCue("Druha veta");
    const std::string multi_json = fg.toBehaviorJson();
    CHECK(multi_json.find("Prvni veta") != std::string::npos);
    CHECK(multi_json.find("Druha veta") != std::string::npos);
}

TEST_CASE("WorkflowRunner live scan-clips and export-preview produce parseable ithaca-clips/1 and ithaca-preview/1") {
    WorkflowConfig cfg;
#ifdef AVATAR_ONE_REPO_ROOT
    cfg.repo_root = AVATAR_ONE_REPO_ROOT;
#endif
    WorkflowRunner runner(cfg);
    WorkflowState st;
    const auto res = runner.runSync({"scan-clips"}, &st);
    CHECK(res.exit_code == 0);

    const auto clips_path = std::filesystem::path(cfg.repo_root) / "data/derived/editor/clips_index.json";
    REQUIRE(std::filesystem::exists(clips_path));
    ClipCatalog cat;
    REQUIRE(cat.loadFromFile(clips_path.string()));
    if (!cat.clips.empty() && !cat.clips[0].arrays_path.empty()) {
        const auto tmp_prev = std::filesystem::temp_directory_path() / "avatar_one_ui_test_preview.json";
        const auto res2 = runner.runSync({"export-preview", "--arrays", cat.clips[0].arrays_path, "--out", tmp_prev.string()}, &st);
        CHECK(res2.exit_code == 0);
        PreviewClip clip;
        const bool ok = clip.loadFromFile(tmp_prev.string());
        std::error_code ec;
        std::filesystem::remove(tmp_prev, ec);
        REQUIRE(ok);
        CHECK(clip.frameCount() > 0);
        CHECK(clip.frames[0].joints.size() >= 15);
    }
}
