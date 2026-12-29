// @component avatar-one-ui-core
// @purpose   JSON schema parsers and file loaders for ithaca-clips/1, ithaca-preview/1, gestures, and ithaca-head-summary/1.
// @depends   io, core
#include "avatar_one/preview_data.h"
#include "avatar_one/contracts.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>

namespace avatar_one::ui {

namespace {

std::string readFileText(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string toLower(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::string getStr(const nlohmann::json& j, const char* key, const std::string& fallback = {}) {
    if (auto it = j.find(key); it != j.end() && it->is_string()) {
        return it->get<std::string>();
    }
    return fallback;
}

double getNum(const nlohmann::json& j, const char* key, double fallback = 0.0) {
    if (auto it = j.find(key); it != j.end() && it->is_number()) {
        return it->get<double>();
    }
    return fallback;
}

int getInt(const nlohmann::json& j, const char* key, int fallback = 0) {
    if (auto it = j.find(key); it != j.end() && it->is_number_integer()) {
        return it->get<int>();
    }
    if (auto it = j.find(key); it != j.end() && it->is_number()) {
        return static_cast<int>(std::lround(it->get<double>()));
    }
    return fallback;
}

bool parseVec3(const nlohmann::json& arr, std::array<float, 3>& out) {
    if (!arr.is_array() || arr.size() < 3) return false;
    if (!arr[0].is_number() || !arr[1].is_number() || !arr[2].is_number()) return false;
    out[0] = static_cast<float>(arr[0].get<double>());
    out[1] = static_cast<float>(arr[1].get<double>());
    out[2] = static_cast<float>(arr[2].get<double>());
    return true;
}

bool parseVec2(const nlohmann::json& arr, std::array<float, 2>& out) {
    if (!arr.is_array() || arr.size() < 2) return false;
    if (!arr[0].is_number() || !arr[1].is_number()) return false;
    out[0] = static_cast<float>(arr[0].get<double>());
    out[1] = static_cast<float>(arr[1].get<double>());
    return true;
}

bool hasCompatibleFormat(const nlohmann::json& j, const char* expected) {
    if (!j.is_object() || !j.contains("format")) return true;
    return j["format"].is_string() && j["format"].get<std::string>() == expected;
}

}  // namespace

bool ClipCatalog::parseScanClipsJson(const std::string& json_text) {
    try {
        const auto j = nlohmann::json::parse(json_text);
        if (j.is_object() && !hasCompatibleFormat(j, contracts::kClipsFormat)) {
            return false;
        }
        const nlohmann::json* arr = nullptr;
        if (j.is_object() && j.contains("clips") && j["clips"].is_array()) {
            arr = &j["clips"];
        } else if (j.is_object() && j.contains("items") && j["items"].is_array()) {
            arr = &j["items"];
        } else if (j.is_array()) {
            arr = &j;
        } else {
            return false;
        }
        clips.clear();
        for (const auto& item : *arr) {
            if (!item.is_object()) continue;
            ClipEntry e;
            e.id = getStr(item, "id");
            e.name = getStr(item, "name");
            if (e.name.empty()) {
                const std::string vid = getStr(item, "video");
                const std::string seg = getStr(item, "segment");
                if (!vid.empty() && !seg.empty()) {
                    e.name = vid + " [" + seg + "]";
                } else {
                    e.name = !e.id.empty() ? e.id : vid;
                }
            }
            e.category = getStr(item, "category", "body_motion");
            e.arrays_path = getStr(item, "arrays_path", getStr(item, "arrays"));
            e.video_path = getStr(item, "video_path", getStr(item, "video"));
            e.meta_dir = getStr(item, "meta_dir", getStr(item, "meta"));
            e.frames = getInt(item, "frames", getInt(item, "n_frames", 0));
            e.fps = static_cast<float>(getNum(item, "fps", 30.0));
            e.quality_score = static_cast<float>(getNum(item, "quality_score", 0.0));
            e.locomotion_m = static_cast<float>(getNum(item, "locomotion_m", 0.0));
            e.head_yaw_span_deg = static_cast<float>(getNum(item, "head_yaw_span_deg", 0.0));
            if (e.name.empty() && !e.arrays_path.empty()) {
                e.name = e.arrays_path;
            }
            if (e.id.empty()) e.id = e.name;
            if (!e.name.empty()) {
                clips.push_back(std::move(e));
            }
        }
        if (clips.empty()) {
            selected_index = -1;
        } else if (selected_index < 0 || selected_index >= static_cast<int>(clips.size())) {
            selected_index = 0;
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool ClipCatalog::loadFromFile(const std::string& path) {
    const std::string text = readFileText(path);
    if (text.empty()) return false;
    return parseScanClipsJson(text);
}

bool PreviewClip::parseFromJson(const std::string& json_text) {
    try {
        const auto j = nlohmann::json::parse(json_text);
        if (!j.is_object()) return false;
        if (!hasCompatibleFormat(j, contracts::kPreviewFormat)) return false;

        PreviewClip parsed;
        parsed.source_name = getStr(j, "label", getStr(j, "source", getStr(j, "name", "clip")));
        parsed.solver = getStr(j, "solver");
        parsed.fit_id = getStr(j, "fit_id", parsed.source_name + "@" + parsed.solver);
        parsed.fps = static_cast<float>(getNum(j, "fps", 30.0));
        if (parsed.fps <= 1e-3f) parsed.fps = 30.0f;
        parsed.mean_iou_pct = static_cast<float>(getNum(j, "mean_iou_pct", getNum(j, "iou_pct", 0.0)));
        parsed.mean_kp_err_px = static_cast<float>(getNum(j, "mean_kp_err_px", getNum(j, "kp_err_px", 0.0)));
        parsed.collision_mm = static_cast<float>(getNum(j, "collision_mm", 0.0));
        parsed.footprint_err_mm = static_cast<float>(getNum(j, "footprint_err_mm", 0.0));
        if (j.contains("diagnostics_3d") && j["diagnostics_3d"].is_object()) {
            const auto& d3 = j["diagnostics_3d"];
            parsed.diag3d.valid = true;
            parsed.diag3d.foot_dz_l_cm = static_cast<float>(getNum(d3, "foot_dz_l_cm", 0.0));
            parsed.diag3d.foot_dz_r_cm = static_cast<float>(getNum(d3, "foot_dz_r_cm", 0.0));
            parsed.diag3d.foot_y_cm = static_cast<float>(getNum(d3, "foot_y_cm", 0.0));
            parsed.diag3d.hand_dz_l_cm = static_cast<float>(getNum(d3, "hand_dz_l_cm", 0.0));
            parsed.diag3d.hand_dz_r_cm = static_cast<float>(getNum(d3, "hand_dz_r_cm", 0.0));
            parsed.diag3d.hip_fl_deg = static_cast<float>(getNum(d3, "hip_fl_deg", 0.0));
            parsed.diag3d.elb_fl_deg = static_cast<float>(getNum(d3, "elb_fl_deg", 0.0));
            parsed.diag3d.protr_deg = static_cast<float>(getNum(d3, "protr_deg", 0.0));
            parsed.diag3d.twist_med_deg = static_cast<float>(getNum(d3, "twist_med_deg", 0.0));
            parsed.diag3d.twist_max_deg = static_cast<float>(getNum(d3, "twist_max_deg", 0.0));
            parsed.diag3d.falesny_pohyb_pct = static_cast<float>(getNum(d3, "falesny_pohyb_pct", 0.0));
        }
        if (j.contains("metrics") && j["metrics"].is_object()) {
            const auto& mt = j["metrics"];
            if (parsed.mean_iou_pct <= 0.0f) {
                parsed.mean_iou_pct = static_cast<float>(getNum(mt, "iou_pct", getNum(mt, "mean_iou_pct", 0.0)));
            }
            if (parsed.mean_kp_err_px <= 0.0f) {
                parsed.mean_kp_err_px = static_cast<float>(getNum(mt, "kp_err_px", getNum(mt, "mean_kp_err_px", 0.0)));
            }
            if (parsed.collision_mm <= 0.0f) {
                parsed.collision_mm = static_cast<float>(getNum(mt, "collision_mm", 0.0));
            }
            if (parsed.footprint_err_mm <= 0.0f) {
                parsed.footprint_err_mm = static_cast<float>(getNum(mt, "footprint_err_mm", 0.0));
            }
        }

        const char* jn_key = j.contains("keypoint_names") ? "keypoint_names" : (j.contains("joint_names") ? "joint_names" : nullptr);
        if (jn_key != nullptr && j[jn_key].is_array()) {
            for (const auto& nm : j[jn_key]) {
                if (!nm.is_string()) continue;
                const std::string s = nm.get<std::string>();
                const std::string lo = toLower(s);
                const int idx = static_cast<int>(parsed.joint_names.size());
                if (parsed.head_joint_index < 0 && (lo == "head" || lo == "nose" || lo.find("head") != std::string::npos)) {
                    parsed.head_joint_index = idx;
                }
                if (parsed.left_foot_index < 0 && (lo.find("ankle_l") != std::string::npos || lo.find("l_ankle") != std::string::npos || lo.find("foot_l") != std::string::npos || lo.find("left_ankle") != std::string::npos || lo.find("left_foot") != std::string::npos)) {
                    parsed.left_foot_index = idx;
                }
                if (parsed.right_foot_index < 0 && (lo.find("ankle_r") != std::string::npos || lo.find("r_ankle") != std::string::npos || lo.find("foot_r") != std::string::npos || lo.find("right_ankle") != std::string::npos || lo.find("right_foot") != std::string::npos)) {
                    parsed.right_foot_index = idx;
                }
                if (parsed.left_elbow_index < 0 && (lo.find("elbow_l") != std::string::npos || lo.find("l_elbow") != std::string::npos || lo.find("left_elbow") != std::string::npos)) {
                    parsed.left_elbow_index = idx;
                }
                if (parsed.right_elbow_index < 0 && (lo.find("elbow_r") != std::string::npos || lo.find("r_elbow") != std::string::npos || lo.find("right_elbow") != std::string::npos)) {
                    parsed.right_elbow_index = idx;
                }
                if (parsed.left_wrist_index < 0 && (lo.find("wrist_l") != std::string::npos || lo.find("l_wrist") != std::string::npos || lo.find("left_wrist") != std::string::npos)) {
                    parsed.left_wrist_index = idx;
                }
                if (parsed.right_wrist_index < 0 && (lo.find("wrist_r") != std::string::npos || lo.find("r_wrist") != std::string::npos || lo.find("right_wrist") != std::string::npos)) {
                    parsed.right_wrist_index = idx;
                }
                parsed.joint_names.push_back(s);
            }
        }

        const char* edge_key = j.contains("edges") ? "edges" : (j.contains("bones") ? "bones" : nullptr);
        if (edge_key != nullptr && j[edge_key].is_array()) {
            for (const auto& ed : j[edge_key]) {
                if (ed.is_array() && ed.size() >= 2 && ed[0].is_number_integer() && ed[1].is_number_integer()) {
                    parsed.edges.emplace_back(ed[0].get<int>(), ed[1].get<int>());
                }
            }
        }

        if (j.contains("frames") && j["frames"].is_array()) {
            int idx = 0;
            for (const auto& fr : j["frames"]) {
                if (!fr.is_object()) continue;
                PreviewFrame pf;
                pf.source_frame = getInt(fr, "frame", idx);
                pf.t_s = static_cast<float>(getNum(fr, "t_s", static_cast<double>(idx) / parsed.fps));

                const nlohmann::json* jarr = nullptr;
                if (fr.contains("kp") && fr["kp"].is_array()) {
                    jarr = &fr["kp"];
                } else if (fr.contains("joints") && fr["joints"].is_array()) {
                    jarr = &fr["joints"];
                } else if (fr.contains("joints_3d") && fr["joints_3d"].is_array()) {
                    jarr = &fr["joints_3d"];
                } else if (fr.contains("positions") && fr["positions"].is_array()) {
                    jarr = &fr["positions"];
                }
                if (jarr != nullptr) {
                    pf.joints.reserve(jarr->size());
                    for (const auto& pt : *jarr) {
                        std::array<float, 3> v{0.f, 0.f, 0.f};
                        if (parseVec3(pt, v)) pf.joints.push_back(v);
                    }
                }

                if (fr.contains("capsules") && fr["capsules"].is_array()) {
                    pf.capsules.reserve(fr["capsules"].size());
                    for (const auto& cap : fr["capsules"]) {
                        if (cap.is_array() && cap.size() >= 7 &&
                            cap[0].is_number() && cap[1].is_number() && cap[2].is_number() &&
                            cap[3].is_number() && cap[4].is_number() && cap[5].is_number() &&
                            cap[6].is_number()) {
                            Capsule3D c3;
                            c3.ax = static_cast<float>(cap[0].get<double>());
                            c3.ay = static_cast<float>(cap[1].get<double>());
                            c3.az = static_cast<float>(cap[2].get<double>());
                            c3.bx = static_cast<float>(cap[3].get<double>());
                            c3.by = static_cast<float>(cap[4].get<double>());
                            c3.bz = static_cast<float>(cap[5].get<double>());
                            c3.r = static_cast<float>(cap[6].get<double>());
                            pf.capsules.push_back(c3);
                        }
                    }
                }

                pf.overlay_image = getStr(fr, "overlay_image");
                pf.aligned_avatar_image = getStr(fr, "aligned_avatar_image");
                pf.textured_image = getStr(fr, "textured_image");
                if (fr.contains("iou_pct") && fr["iou_pct"].is_number()) {
                    pf.iou_pct = static_cast<float>(fr["iou_pct"].get<double>());
                }
                if (fr.contains("kp_err_px") && fr["kp_err_px"].is_number()) {
                    pf.kp_err_px = static_cast<float>(fr["kp_err_px"].get<double>());
                }
                if (fr.contains("outline_2d") && fr["outline_2d"].is_array()) {
                    pf.outline_2d.reserve(fr["outline_2d"].size());
                    for (const auto& pt : fr["outline_2d"]) {
                        std::array<float, 2> uv{0.f, 0.f};
                        if (parseVec2(pt, uv)) pf.outline_2d.push_back(uv);
                    }
                }

                if (fr.contains("contact_feet")) {
                    (void)parseVec2(fr["contact_feet"], pf.contact_feet);
                }
                if (fr.contains("root_vel_xz")) {
                    (void)parseVec2(fr["root_vel_xz"], pf.root_vel_xz);
                }

                if (fr.contains("face") && fr["face"].is_object()) {
                    const auto& fc = fr["face"];
                    pf.face.has_face_channels = true;
                    pf.face.jaw_open = static_cast<float>(getNum(fc, "jaw_open", 0.0));
                    pf.face.smile = static_cast<float>(getNum(fc, "smile", 0.15));
                    const double br_l = getNum(fc, "brow_raise_l", getNum(fc, "brow_raise", 0.0));
                    const double br_r = getNum(fc, "brow_raise_r", br_l);
                    pf.face.brow_raise = static_cast<float>(0.5 * (br_l + br_r));
                    pf.face.blink = static_cast<float>(getNum(fc, "blink", 0.0));
                    pf.face.gaze_yaw = static_cast<float>(getNum(fc, "gaze_yaw", getNum(fc, "gaze_yaw_rad", 0.0)));
                    pf.face.gaze_pitch = static_cast<float>(getNum(fc, "gaze_pitch", getNum(fc, "gaze_pitch_rad", 0.0)));
                    pf.face.spoken_text = getStr(fc, "spoken_text");
                    pf.face.gesture = getStr(fc, "gesture");
                }
                if (pf.face.spoken_text.empty()) pf.face.spoken_text = getStr(fr, "spoken_text");
                if (pf.face.gesture.empty()) pf.face.gesture = getStr(fr, "gesture");

                if (!pf.joints.empty()) {
                    parsed.frames.push_back(std::move(pf));
                }
                ++idx;
            }
        }

        for (size_t i = 1; i < parsed.frames.size(); ++i) {
            auto& cur = parsed.frames[i];
            const auto& prev = parsed.frames[i - 1];
            if (cur.root_vel_xz[0] == 0.0f && cur.root_vel_xz[1] == 0.0f &&
                !cur.joints.empty() && !prev.joints.empty()) {
                cur.root_vel_xz[0] = (cur.joints[0][0] - prev.joints[0][0]) * parsed.fps;
                cur.root_vel_xz[1] = (cur.joints[0][2] - prev.joints[0][2]) * parsed.fps;
            }
        }

        if (j.contains("gestures") && j["gestures"].is_array()) {
            for (const auto& g : j["gestures"]) {
                if (!g.is_object()) continue;
                ExtractedGesture eg;
                eg.kind = getStr(g, "kind", getStr(g, "gesture", "gesture"));
                eg.name = getStr(g, "id", getStr(g, "name", eg.kind));
                eg.start_frame = getInt(g, "start_frame", getInt(g, "frame_start", 0));
                eg.end_frame = getInt(g, "end_frame", getInt(g, "frame_end", eg.start_frame + 30));
                eg.t_start_s = static_cast<float>(getNum(g, "t_start_s", getNum(g, "start_s", 0.0)));
                eg.t_end_s = static_cast<float>(getNum(g, "t_end_s", getNum(g, "end_s", 0.0)));
                const float dur_s = static_cast<float>(getNum(g, "duration_s", 0.0));
                if (eg.t_end_s <= 0.0f && dur_s > 0.0f) eg.t_end_s = eg.t_start_s + dur_s;
                eg.confidence = static_cast<float>(getNum(g, "confidence", getNum(g, "score", 1.0)));
                parsed.gestures.push_back(std::move(eg));
            }
        }

        if (j.contains("footprints") && j["footprints"].is_array()) {
            for (const auto& fp : j["footprints"]) {
                if (!fp.is_object()) continue;
                FootprintMark fm;
                fm.frame = getInt(fp, "frame", 0);
                if (fp.contains("foot") && fp["foot"].is_string()) {
                    const std::string fs = toLower(fp["foot"].get<std::string>());
                    fm.foot = (fs == "r" || fs == "right") ? 1 : 0;
                } else {
                    fm.foot = getInt(fp, "foot", 0) != 0 ? 1 : 0;
                }
                std::array<float, 2> xz{0.f, 0.f};
                if (fp.contains("xz") && parseVec2(fp["xz"], xz)) {
                    fm.x = xz[0];
                    fm.z = xz[1];
                } else if (fp.contains("pos") && parseVec2(fp["pos"], xz)) {
                    fm.x = xz[0];
                    fm.z = xz[1];
                } else {
                    fm.x = static_cast<float>(getNum(fp, "x", 0.0));
                    fm.z = static_cast<float>(getNum(fp, "z", 0.0));
                }
                fm.slip_mm = static_cast<float>(getNum(fp, "slip_mm", 0.0));
                parsed.footprints.push_back(fm);
            }
        }

        if (j.contains("joint_splines") && j["joint_splines"].is_array()) {
            for (const auto& sp : j["joint_splines"]) {
                if (!sp.is_object()) continue;
                JointSpline3D js;
                js.name = getStr(sp, "name", "");
                js.mean_smooth = static_cast<float>(getNum(sp, "mean_smooth", 0.5));
                js.mean_sil_change = static_cast<float>(getNum(sp, "mean_sil_change", 0.0));
                if (sp.contains("smooth_strength") && sp["smooth_strength"].is_array()) {
                    js.smooth_strength.reserve(sp["smooth_strength"].size());
                    for (const auto& sv : sp["smooth_strength"]) {
                        if (sv.is_number()) js.smooth_strength.push_back(sv.get<float>());
                    }
                }
                if (sp.contains("vel_change") && sp["vel_change"].is_array()) {
                    js.vel_change.reserve(sp["vel_change"].size());
                    for (const auto& vv : sp["vel_change"]) {
                        if (vv.is_number()) js.vel_change.push_back(vv.get<float>());
                    }
                }
                if (sp.contains("points") && sp["points"].is_array()) {
                    js.points.reserve(sp["points"].size());
                    for (const auto& pt : sp["points"]) {
                        std::array<float, 3> v3{0.f, 0.f, 0.f};
                        if (parseVec3(pt, v3)) {
                            js.points.push_back(v3);
                        }
                    }
                }
                if (js.points.size() >= 2) {
                    parsed.joint_splines.push_back(std::move(js));
                }
            }
        }

        if (parsed.frames.empty()) return false;

        if (parsed.footprints.empty() && (parsed.left_foot_index >= 0 || parsed.right_foot_index >= 0)) {
            int last_f[2] = {-10, -10};
            const int f_idx[2] = {parsed.left_foot_index, parsed.right_foot_index};
            for (int t = 0; t < static_cast<int>(parsed.frames.size()); ++t) {
                const auto& fr = parsed.frames[static_cast<size_t>(t)];
                for (int side = 0; side < 2; ++side) {
                    if (f_idx[side] >= 0 && f_idx[side] < static_cast<int>(fr.joints.size()) &&
                        fr.contact_feet[static_cast<size_t>(side)] > 0.5f && (t - last_f[side]) >= 6) {
                        FootprintMark fm;
                        fm.frame = t;
                        fm.foot = side;
                        fm.x = fr.joints[static_cast<size_t>(f_idx[side])][0];
                        fm.z = fr.joints[static_cast<size_t>(f_idx[side])][2];
                        parsed.footprints.push_back(fm);
                        last_f[side] = t;
                    }
                }
            }
        }

        float min_rx = 1e9f, max_rx = -1e9f, min_rz = 1e9f, max_rz = -1e9f;
        for (const auto& fr : parsed.frames) {
            if (!fr.joints.empty()) {
                min_rx = std::min(min_rx, fr.joints[0][0]);
                max_rx = std::max(max_rx, fr.joints[0][0]);
                min_rz = std::min(min_rz, fr.joints[0][2]);
                max_rz = std::max(max_rz, fr.joints[0][2]);
            }
        }
        if (min_rx <= max_rx) {
            parsed.center_x = 0.5f * (min_rx + max_rx);
            parsed.center_z = 0.5f * (min_rz + max_rz);
        }

        *this = std::move(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

bool PreviewClip::loadFromFile(const std::string& path) {
    const std::string text = readFileText(path);
    if (text.empty()) return false;
    return parseFromJson(text);
}

bool ExtractedGestureList::parseFromJson(const std::string& json_text) {
    try {
        const auto j = nlohmann::json::parse(json_text);
        if (j.is_object() && !hasCompatibleFormat(j, contracts::kGestureLibFormat)) {
            return false;
        }
        const nlohmann::json* arr = nullptr;
        if (j.is_object() && j.contains("gestures") && j["gestures"].is_array()) {
            arr = &j["gestures"];
        } else if (j.is_array()) {
            arr = &j;
        } else {
            return false;
        }
        items.clear();
        for (const auto& g : *arr) {
            if (!g.is_object()) continue;
            ExtractedGesture eg;
            eg.kind = getStr(g, "kind", getStr(g, "gesture", "gesture"));
            eg.name = getStr(g, "id", getStr(g, "name", eg.kind));
            eg.start_frame = getInt(g, "start_frame", getInt(g, "frame_start", 0));
            eg.end_frame = getInt(g, "end_frame", getInt(g, "frame_end", eg.start_frame + 30));
            eg.t_start_s = static_cast<float>(getNum(g, "t_start_s", getNum(g, "start_s", 0.0)));
            eg.t_end_s = static_cast<float>(getNum(g, "t_end_s", getNum(g, "end_s", 0.0)));
            const float dur_s = static_cast<float>(getNum(g, "duration_s", 0.0));
            if (eg.t_end_s <= 0.0f && dur_s > 0.0f) eg.t_end_s = eg.t_start_s + dur_s;
            eg.confidence = static_cast<float>(getNum(g, "confidence", getNum(g, "score", 1.0)));
            items.push_back(std::move(eg));
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool ExtractedGestureList::loadFromFile(const std::string& path) {
    const std::string text = readFileText(path);
    if (text.empty()) return false;
    return parseFromJson(text);
}

bool HeadFitSummary::parseFromJson(const std::string& json_text) {
    try {
        const auto j = nlohmann::json::parse(json_text);
        if (!j.is_object()) return false;
        if (!hasCompatibleFormat(j, contracts::kHeadSummaryFormat)) return false;
        HeadFitSummary out;
        out.loaded = true;
        out.subject = getStr(j, "subject", getStr(j, "name", "head"));
        out.holdout_lm_px = getNum(j, "holdout_lm_px", getNum(j, "lm_px", 0.0));
        out.sdf_px = getNum(j, "sdf_px", getNum(j, "holdout_sdf_px", 0.0));
        out.flips = getInt(j, "flips", getInt(j, "n_flips", 0));
        out.bake_coverage = getNum(j, "bake_coverage", getNum(j, "coverage", 0.0));
        out.n_views = getInt(j, "n_views", getInt(j, "views", 0));
        if (j.contains("preview_points") && j["preview_points"].is_array()) {
            for (const auto& pt : j["preview_points"]) {
                std::array<float, 3> v{0.f, 0.f, 0.f};
                if (parseVec3(pt, v)) out.preview_points.push_back(v);
            }
        }
        *this = std::move(out);
        return true;
    } catch (...) {
        return false;
    }
}

bool HeadFitSummary::loadFromFile(const std::string& path) {
    const std::string text = readFileText(path);
    if (text.empty()) return false;
    return parseFromJson(text);
}

}  // namespace avatar_one::ui
