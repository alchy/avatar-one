// @component avatar-one-ui-tests
// @purpose   Headless CTest/doctest suite for ithaca-job-events/1, AvatarIntent/1, and WorkflowRunner.
// @depends   avatar-one-ui-core
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "avatar_one/contracts.h"
#include "avatar_one/editor_controls.h"
#include "avatar_one/editor_ctl.h"
#include "avatar_one/head_bank_registry.h"
#include "avatar_one/job_event.h"
#include "avatar_one/mesh_clip.h"
#include "avatar_one/pipeline_hash.h"
#include "avatar_one/preview_data.h"
#include "avatar_one/workflow_runner.h"

#include <ithaca/process/process.h>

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
    const auto tmp_clips = std::filesystem::temp_directory_path() / "avatar_one_ui_test_clips_index.json";
    std::error_code ec;
    std::filesystem::remove(tmp_clips, ec);
    const auto res = runner.runSync({"scan-clips", "--out", tmp_clips.string()}, &st);
    CHECK(res.exit_code == 0);

    REQUIRE(std::filesystem::exists(tmp_clips));
    ClipCatalog cat;
    const bool loaded_clips = cat.loadFromFile(tmp_clips.string());
    std::filesystem::remove(tmp_clips, ec);
    REQUIRE(loaded_clips);
    if (!cat.clips.empty() && !cat.clips[0].arrays_path.empty()) {
        const auto tmp_prev = std::filesystem::temp_directory_path() / "avatar_one_ui_test_preview.json";
        const auto res2 = runner.runSync({"export-preview", "--arrays", cat.clips[0].arrays_path, "--out", tmp_prev.string()}, &st);
        CHECK(res2.exit_code == 0);
        PreviewClip clip;
        const bool ok = clip.loadFromFile(tmp_prev.string());
        std::filesystem::remove(tmp_prev, ec);
        REQUIRE(ok);
        CHECK(clip.frameCount() > 0);
        CHECK(clip.frames[0].joints.size() >= 15);
    }
}

TEST_CASE("Milestone 3: category filter, multi-select, treadmill scroll, contact_feet, and 0.45s smoothstep motion blending") {
    ClipCatalog cat;
    const std::string j = R"({
        "format": "ithaca-clips/1",
        "clips": [
            {"id": "c1", "video": "001-walk", "category": "body_motion", "arrays_path": "/tmp/walk.npz", "frames": 60},
            {"id": "c2", "video": "011-head", "category": "face_head", "arrays_path": "/tmp/head.npz", "frames": 90},
            {"id": "c3", "video": "101-gest", "category": "gesture", "arrays_path": "/tmp/gest.npz", "frames": 45}
        ]
    })";
    REQUIRE(cat.parseScanClipsJson(j));
    cat.category_filter = "face_head";
    REQUIRE(cat.filteredIndices().size() == 1);
    CHECK(cat.filteredIndices()[0] == 1);
    cat.checkAllFiltered(true);
    const auto checked = cat.checkedArraysPaths();
    REQUIRE(checked.size() == 1);
    CHECK(checked[0] == "/tmp/head.npz");

    PreviewClip clip;
    const std::string pjson = R"({
        "format": "ithaca-preview/1",
        "label": "walk",
        "solver": "spacetime/1",
        "mean_iou_pct": 83.4,
        "mean_kp_err_px": 6.9,
        "collision_mm": 1.2,
        "footprint_err_mm": 4.5,
        "fps": 30.0,
        "keypoint_names": ["pelvis", "ankle_l", "ankle_r"],
        "edges": [[0, 1], [0, 2]],
        "footprints": [
            {"frame": 0, "foot": "L", "xz": [0.10, 0.00], "slip_mm": 2.1},
            {"frame": 1, "foot": "R", "xz": [-0.10, 0.35], "slip_mm": 3.4}
        ],
        "frames": [
            {"frame": 0, "kp": [[-0.4, 1.0, 0.0], [0.1, 0.05, 0.0], [-0.1, 0.05, 0.0]], "contact_feet": [1.0, 0.0], "root_vel_xz": [0.0, 1.2]},
            {"frame": 1, "kp": [[0.4, 1.0, 0.04], [0.1, 0.05, 0.0], [-0.1, 0.10, 0.05]], "contact_feet": [1.0, 0.0], "root_vel_xz": [0.0, 1.2]}
        ]
    })";
    REQUIRE(clip.parseFromJson(pjson));
    CHECK(clip.solver == "spacetime/1");
    CHECK(clip.mean_iou_pct == doctest::Approx(83.4f));
    CHECK(clip.mean_kp_err_px == doctest::Approx(6.9f));
    CHECK(clip.collision_mm == doctest::Approx(1.2f));
    CHECK(clip.footprint_err_mm == doctest::Approx(4.5f));
    REQUIRE(clip.footprints.size() == 2);
    CHECK(clip.footprints[0].foot == 0);
    CHECK(clip.footprints[1].foot == 1);
    CHECK(clip.footprints[1].z == doctest::Approx(0.35f));
    CHECK(clip.center_x == doctest::Approx(0.0f));
    CHECK(clip.left_foot_index == 1);
    CHECK(clip.right_foot_index == 2);
    CHECK(clip.frames[0].contact_feet[0] == doctest::Approx(1.0f));
    CHECK(clip.frames[0].root_vel_xz[1] == doctest::Approx(1.2f));

    PreviewFrame prev;
    prev.joints = {{0.0f, 2.0f, 0.0f}, {0.1f, 0.05f, 0.0f}, {-0.1f, 0.05f, 0.0f}};
    PlaybackState pb;
    pb.startTransitionFrom(prev, clip, 0.45f);
    CHECK(pb.blending);
    // Advance half of 0.45s in clamped 0.075s steps (3 * 0.075 = 0.225s -> u=0.5 -> smoothstep=0.5)
    for (int i = 0; i < 3; ++i) pb.tick(0.075f, clip, 1.0f);
    const PreviewFrame mid = pb.sampleFrame(clip);
    CHECK(mid.joints[0][1] == doctest::Approx(1.5f).epsilon(0.05));
    CHECK(pb.treadmill_z > 0.1f);
}

TEST_CASE("Milestone 3.5: EditorCtl NDJSON file-tail commands, ViewMode parsing, and ctl_state.json writer") {
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto ctl_path = tmp_dir / "avatar_one_test_ctl.ndjson";
    const auto st_path = tmp_dir / "avatar_one_test_ctl_state.json";
    std::error_code ec;
    std::filesystem::remove(ctl_path, ec);
    std::filesystem::remove(st_path, ec);

    EditorCtl ctl(ctl_path.string(), st_path.string());
    CHECK(ctl.pollCommands().empty());

    {
        std::ofstream ofs(ctl_path, std::ios::app);
        ofs << R"({"cmd":"tab","index":4})" << "\n";
        ofs << R"({"cmd":"view_mode","mode":"textured"})" << "\n";
        ofs << R"({"cmd":"set","treadmill":true,"walk_speed":1.25,"arm_l_lift":0.5,"cam_yaw":25.0})" << "\n";
    }
    const auto cmds1 = ctl.pollCommands();
    REQUIRE(cmds1.size() == 3);
    CHECK(cmds1[0].cmd == "tab");
    CHECK(cmds1[0].tab_index == 4);
    ViewMode vm = ViewMode::Ragdoll;
    REQUIRE(parseViewMode(cmds1[1].mode, vm));
    CHECK(vm == ViewMode::Textured);
    CHECK(cmds1[2].has_walk_speed);
    CHECK(cmds1[2].walk_speed == doctest::Approx(1.25f));
    CHECK(cmds1[2].arm_l_lift == doctest::Approx(0.5f));

    // Polling again with no new bytes returns empty
    CHECK(ctl.pollCommands().empty());

    // Appending one more command returns only the new command
    {
        std::ofstream ofs(ctl_path, std::ios::app);
        ofs << R"({"cmd":"gesture","name":"nod"})" << "\n";
    }
    const auto cmds2 = ctl.pollCommands();
    REQUIRE(cmds2.size() == 1);
    CHECK(cmds2[0].cmd == "gesture");
    CHECK(cmds2[0].name == "nod");

    EditorCtlStateSnapshot snap;
    snap.tab_index = 4;
    snap.view_mode = ViewMode::Textured;
    snap.commands_processed = 4;
    REQUIRE(ctl.writeState(snap));
    REQUIRE(std::filesystem::exists(st_path));

    // seek_to_end=true skips historical commands on app startup and only reads newly appended lines
    EditorCtl ctl_fresh(ctl_path.string(), st_path.string(), /*seek_to_end=*/true);
    CHECK(ctl_fresh.pollCommands().empty());
    {
        std::ofstream ofs(ctl_path, std::ios::app);
        ofs << R"({"cmd":"tab","index":1})" << "\n";
    }
    const auto cmds_fresh = ctl_fresh.pollCommands();
    REQUIRE(cmds_fresh.size() == 1);
    CHECK(cmds_fresh[0].cmd == "tab");
    CHECK(cmds_fresh[0].tab_index == 1);

    std::filesystem::remove(ctl_path, ec);
    std::filesystem::remove(st_path, ec);
}

TEST_CASE("MeshClip loads ITHM v1 binary mesh + preview_mesh.json and supports treadmill centering") {
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto bin_path = tmp_dir / "avatar_one_test_mesh.bin";
    const auto json_path = tmp_dir / "avatar_one_test_mesh.json";

    // Write minimal 2-frame, 3-vertex, 1-triangle ITHM v1 file
    {
        std::ofstream ofs(bin_path, std::ios::binary);
        REQUIRE(ofs.good());
        const char magic[4] = {'I', 'T', 'H', 'M'};
        const uint32_t hdr[4] = {1u, 2u, 3u, 1u};  // ver=1, T=2, Nv=3, Nt=1
        const uint32_t F[3] = {0u, 1u, 2u};
        const float UV[6] = {0.0f, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f};
        const float V[18] = {
            // frame 0: centered around x=0
            -0.5f, 0.0f, 0.0f,   0.5f, 0.0f, 0.0f,   0.0f, 1.0f, 0.0f,
            // frame 1: shifted +2.0m in x
             1.5f, 0.0f, 0.0f,   2.5f, 0.0f, 0.0f,   2.0f, 1.0f, 0.0f,
        };
        ofs.write(magic, 4);
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(F), sizeof(F));
        ofs.write(reinterpret_cast<const char*>(UV), sizeof(UV));
        ofs.write(reinterpret_cast<const char*>(V), sizeof(V));
    }
    {
        std::ofstream jfs(json_path);
        jfs << R"({"format":"ithaca-mesh/1","fps":24.0,"texture_path":"data/derived/editor/body_texture_uv.png"})";
    }

    MeshClip mc;
    REQUIRE(mc.load(bin_path.string(), json_path.string()));
    CHECK(mc.frameCount() == 2);
    CHECK(mc.vertexCount() == 3);
    CHECK(mc.triangleCount() == 1);
    CHECK(mc.fps() == doctest::Approx(24.0f));
    CHECK(mc.texturePath() == "data/derived/editor/body_texture_uv.png");
    REQUIRE(mc.uvPerCorner().size() == 6);
    CHECK(mc.uvPerCorner()[5] == doctest::Approx(1.0f));

    std::vector<float> buf;
    mc.copyFramePositions(1, false, buf);
    REQUIRE(buf.size() == 9);
    CHECK(buf[6] == doctest::Approx(2.0f));

    mc.copyFramePositions(1, true, buf);
    CHECK(buf[6] == doctest::Approx(0.0f));  // recentered horizontally on treadmill!

    std::error_code ec;
    std::filesystem::remove(bin_path, ec);
    std::filesystem::remove(json_path, ec);
}

TEST_CASE("Schema format validation rejects mismatched format while tolerating legacy missing format") {
    ClipCatalog cat;
    CHECK_FALSE(cat.parseScanClipsJson(R"({"format":"wrong-format/9","clips":[]})"));
    CHECK(cat.parseScanClipsJson(R"({"clips":[]})"));

    PreviewClip clip;
    CHECK_FALSE(clip.parseFromJson(
        R"({"format":"wrong-preview/9","frames":[{"kp":[[0,0,0]]}]})"));
    CHECK(clip.parseFromJson(
        R"({"frames":[{"kp":[[0,0,0]]}]})"));

    HeadFitSummary hfs;
    CHECK_FALSE(hfs.parseFromJson(
        R"({"format":"wrong-head/9","subject":"demo"})"));
    CHECK(hfs.parseFromJson(
        R"({"format":"ithaca-head-summary/1","subject":"demo","holdout_lm_px":4.2,"sdf_px":3.1,"flips":0,"bake_coverage":0.9,"n_views":4})"));
    CHECK(hfs.subject == "demo");
    CHECK(hfs.n_views == 4);
}

TEST_CASE("Cross-language pipeline_hash: C++ computePipelineFingerprint matches Python compute_pipeline_fingerprint") {
    std::string repo_root = ".";
#ifdef AVATAR_ONE_REPO_ROOT
    repo_root = AVATAR_ONE_REPO_ROOT;
#endif
    auto runPyHash = [&](const std::string& target_root) -> std::string {
        WorkflowConfig cfg;
        cfg.repo_root = repo_root;
        auto spec = buildWorkflowSpec(cfg, {});
        // Replace `-m avatar_one.sdk.workflow` with `-c "..."`
        const std::string py_exe = spec.args.front();
        spec.args = {
            py_exe,
            "-c",
            "import sys; from avatar_one.sdk.runtime.preview import compute_pipeline_fingerprint; "
            "print(compute_pipeline_fingerprint(sys.argv[1]))",
            target_root,
        };
        ithaca::process::Process proc;
        REQUIRE(proc.start(spec).ok());
        struct CaptureSink final : ithaca::process::ILineSink {
            std::string first_line;
            void onStdoutLine(std::string_view line) override {
                if (first_line.empty() && !line.empty()) first_line = std::string(line);
            }
            void onStderrLine(std::string_view) override {}
        } sink;
        const auto res = proc.wait(sink, nullptr);
        REQUIRE(res.ok());
        REQUIRE(res.value().code == 0);
        return sink.first_line;
    };

    // 1) Real repository root
    const std::string cpp_hash = computePipelineFingerprint(repo_root);
    const std::string py_hash = runPyHash(repo_root);
    CHECK(cpp_hash.size() == 16);
    CHECK(cpp_hash == py_hash);

    // 2) Synthetic repo with >128 KB fitnet_teacher.pt to verify head+tail 64 KB chunk hashing parity
    const auto tmp_repo = std::filesystem::temp_directory_path() / "avatar_one_pipeline_hash_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_repo, ec);
    std::filesystem::create_directories(tmp_repo / "data/derived/editor", ec);
    std::filesystem::create_directories(tmp_repo / "python/src/avatar_one/sdk/nn/refine_stages", ec);
    {
        std::ofstream f(tmp_repo / "python/src/avatar_one/sdk/nn/infer.py", std::ios::binary);
        f << "# synthetic infer\n";
    }
    {
        std::ofstream f2(tmp_repo / "python/src/avatar_one/sdk/nn/refine_stages/segment.py", std::ios::binary);
        f2 << "# synthetic refine segment\n";
    }
    {
        std::ofstream ckpt(tmp_repo / "data/derived/editor/fitnet_teacher.pt", std::ios::binary);
        std::string payload(150000, '\x5A');
        payload[0] = 'A';
        payload[65535] = 'B';
        payload[75000] = 'M';  // middle byte (outside head/tail 64 KB)
        payload[149999] = 'Z';
        ckpt.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }
    const std::string cpp_tmp = computePipelineFingerprint(tmp_repo.string());
    const std::string py_tmp = runPyHash(tmp_repo.string());
    CHECK(cpp_tmp.size() == 16);
    CHECK(cpp_tmp == py_tmp);

    // Mutating the last byte (in tail 64 KB) must change the fingerprint identically in both
    {
        std::fstream ckpt(tmp_repo / "data/derived/editor/fitnet_teacher.pt", std::ios::in | std::ios::out | std::ios::binary);
        ckpt.seekp(149999);
        ckpt.put('Y');
    }
    const std::string cpp_tmp2 = computePipelineFingerprint(tmp_repo.string());
    const std::string py_tmp2 = runPyHash(tmp_repo.string());
    CHECK(cpp_tmp2 != cpp_tmp);
    CHECK(cpp_tmp2 == py_tmp2);

    std::filesystem::remove_all(tmp_repo, ec);
}
