// @component avatar-one-ui-tests
// @purpose   Headless CTest/doctest suite for ithaca-job-events/1, AvatarIntent/1, and WorkflowRunner.
// @depends   avatar-one-ui-core
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "avatar_one/editor_controls.h"
#include "avatar_one/job_event.h"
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
