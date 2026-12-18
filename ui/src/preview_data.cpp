// @component avatar-one-ui-core
// @purpose   JSON loaders for scan-clips, ithaca-preview/1 (capsules/contacts/treadmill), and 0.45s smoothstep motion blending.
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

float lerpf(float a, float b, float w) {
    return a + (b - a) * w;
}

bool hasCompatibleFormat(const nlohmann::json& j, const char* expected) {
    if (!j.is_object() || !j.contains("format")) return true;  // tolerate missing format for legacy cache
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

const ClipEntry* ClipCatalog::selected() const {
    if (selected_index < 0 || selected_index >= static_cast<int>(clips.size())) return nullptr;
    return &clips[static_cast<size_t>(selected_index)];
}

void ClipCatalog::selectNext() {
    const auto idx = filteredIndices();
    if (idx.empty()) return;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (idx[i] == selected_index) {
            selected_index = idx[(i + 1) % idx.size()];
            return;
        }
    }
    selected_index = idx.front();
}

void ClipCatalog::selectPrev() {
    const auto idx = filteredIndices();
    if (idx.empty()) return;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (idx[i] == selected_index) {
            selected_index = idx[(i + idx.size() - 1) % idx.size()];
            return;
        }
    }
    selected_index = idx.front();
}

std::vector<int> ClipCatalog::filteredIndices() const {
    std::vector<int> out;
    out.reserve(clips.size());
    for (int i = 0; i < static_cast<int>(clips.size()); ++i) {
        if (category_filter == "all" || clips[static_cast<size_t>(i)].category == category_filter) {
            out.push_back(i);
        }
    }
    return out;
}

std::vector<std::string> ClipCatalog::checkedArraysPaths() const {
    std::vector<std::string> out;
    for (const auto& c : clips) {
        if (c.checked && !c.arrays_path.empty()) {
            out.push_back(c.arrays_path);
        }
    }
    return out;
}

void ClipCatalog::toggleChecked(int idx) {
    if (idx < 0 || idx >= static_cast<int>(clips.size())) return;
    clips[static_cast<size_t>(idx)].checked = !clips[static_cast<size_t>(idx)].checked;
}

void ClipCatalog::checkAllFiltered(bool value) {
    for (int i : filteredIndices()) {
        clips[static_cast<size_t>(i)].checked = value;
    }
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

        // Derive root_vel_xz from root displacement if not explicitly provided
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

        // Derive fallback footprints from contact_feet + ankle positions if not explicitly provided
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

        // Compute horizontal trajectory midpoint for 1:1 non-treadmill video comparison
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

void PlaybackState::resetForClip(const PreviewClip& clip) {
    time_s = 0.0f;
    frame_index = 0;
    range_start = 0;
    range_end = clip.frameCount() > 0 ? clip.frameCount() - 1 : -1;
    playing = !clip.empty();
}

void PlaybackState::startTransitionFrom(const PreviewFrame& prev_frame, const PreviewClip& new_clip, float duration_s) {
    resetForClip(new_clip);
    if (!prev_frame.joints.empty() && duration_s > 1e-3f) {
        blend_from_frame = prev_frame;
        blend_time_s = 0.0f;
        blend_duration_s = duration_s;
        blending = true;
    } else {
        blending = false;
    }
}

void PlaybackState::playRange(int start_frame, int end_frame, const PreviewClip& clip) {
    if (clip.empty()) return;
    const int max_f = clip.frameCount() - 1;
    range_start = std::clamp(start_frame, 0, max_f);
    range_end = std::clamp(end_frame < range_start ? max_f : end_frame, range_start, max_f);
    frame_index = range_start;
    time_s = static_cast<float>(range_start) / clip.fps;
    playing = true;
}

void PlaybackState::setFrame(int idx, const PreviewClip& clip) {
    if (clip.empty()) {
        frame_index = 0;
        time_s = 0.0f;
        return;
    }
    frame_index = std::clamp(idx, 0, clip.frameCount() - 1);
    time_s = static_cast<float>(frame_index) / clip.fps;
}

void PlaybackState::tick(float dt_s, const PreviewClip& clip, float walk_speed) {
    if (clip.empty() || dt_s <= 0.0f) return;
    const float clamped_dt = std::min(dt_s, 0.1f);
    const float speed = std::clamp(walk_speed, 0.0f, 3.0f);

    if (blending) {
        blend_time_s += clamped_dt;
        if (blend_time_s >= blend_duration_s) {
            blending = false;
            blend_time_s = 0.0f;
        }
    }

    if (!playing || speed <= 1e-4f) return;

    const int max_f = clip.frameCount() - 1;
    const int r0 = std::clamp(range_start, 0, max_f);
    const int r1 = std::clamp(range_end < 0 ? max_f : range_end, r0, max_f);
    const float t0 = static_cast<float>(r0) / clip.fps;
    const float t1 = static_cast<float>(r1) / clip.fps;

    time_s += clamped_dt * speed;
    if (time_s > t1) {
        if (loop && t1 > t0) {
            // Smooth C1 cross-fade across the loop seam so non-cyclic clips never snap abruptly
            if ((r1 - r0) >= 6 && !clip.frames[static_cast<size_t>(r1)].joints.empty()) {
                blend_from_frame = clip.frames[static_cast<size_t>(r1)];
                blend_time_s = 0.0f;
                blend_duration_s = 0.25f;
                blending = true;
            }
            time_s = t0 + std::fmod(time_s - t0, t1 - t0);
        } else {
            time_s = t1;
            playing = false;
        }
    }
    frame_index = std::clamp(static_cast<int>(std::floor(time_s * clip.fps + 0.5f)), r0, r1);

    // Advance infinite treadmill scroll from current root_vel_xz * walk_speed
    const auto& fr = clip.frames[static_cast<size_t>(frame_index)];
    treadmill_x += fr.root_vel_xz[0] * speed * clamped_dt;
    treadmill_z += fr.root_vel_xz[1] * speed * clamped_dt;
}

PreviewFrame PlaybackState::sampleFrame(const PreviewClip& clip) const {
    if (clip.empty()) return PreviewFrame{};
    const int idx = std::clamp(frame_index, 0, clip.frameCount() - 1);
    const PreviewFrame& dst = clip.frames[static_cast<size_t>(idx)];
    if (!blending || blend_duration_s <= 1e-4f || blend_from_frame.joints.size() != dst.joints.size()) {
        return dst;
    }

    const float u = std::clamp(blend_time_s / blend_duration_s, 0.0f, 1.0f);
    const float w = u * u * (3.0f - 2.0f * u);  // C1 smoothstep 0 -> 1

    PreviewFrame out = dst;
    for (size_t i = 0; i < out.joints.size(); ++i) {
        for (int k = 0; k < 3; ++k) {
            out.joints[i][static_cast<size_t>(k)] = lerpf(
                blend_from_frame.joints[i][static_cast<size_t>(k)],
                dst.joints[i][static_cast<size_t>(k)],
                w);
        }
    }
    if (blend_from_frame.capsules.size() == dst.capsules.size()) {
        for (size_t i = 0; i < out.capsules.size(); ++i) {
            const auto& a = blend_from_frame.capsules[i];
            const auto& b = dst.capsules[i];
            out.capsules[i].ax = lerpf(a.ax, b.ax, w);
            out.capsules[i].ay = lerpf(a.ay, b.ay, w);
            out.capsules[i].az = lerpf(a.az, b.az, w);
            out.capsules[i].bx = lerpf(a.bx, b.bx, w);
            out.capsules[i].by = lerpf(a.by, b.by, w);
            out.capsules[i].bz = lerpf(a.bz, b.bz, w);
            out.capsules[i].r = lerpf(a.r, b.r, w);
        }
    }
    out.face.jaw_open = lerpf(blend_from_frame.face.jaw_open, dst.face.jaw_open, w);
    out.face.smile = lerpf(blend_from_frame.face.smile, dst.face.smile, w);
    out.face.brow_raise = lerpf(blend_from_frame.face.brow_raise, dst.face.brow_raise, w);
    out.face.blink = lerpf(blend_from_frame.face.blink, dst.face.blink, w);
    out.face.gaze_yaw = lerpf(blend_from_frame.face.gaze_yaw, dst.face.gaze_yaw, w);
    out.face.gaze_pitch = lerpf(blend_from_frame.face.gaze_pitch, dst.face.gaze_pitch, w);
    return out;
}

bool ExtractedGestureList::parseFromJson(const std::string& json_text) {
    try {
        const auto j = nlohmann::json::parse(json_text);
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
