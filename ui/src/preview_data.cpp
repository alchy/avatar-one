// @component avatar-one-ui-core
// @purpose   JSON loaders for scan-clips, preview_frames.json, gestures.json, head_fit_summary.json, and timeline playback.
// @depends   io, core
#include "avatar_one/preview_data.h"

#include <nlohmann/json.hpp>

#include <algorithm>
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

}  // namespace

bool ClipCatalog::parseScanClipsJson(const std::string& json_text) {
    try {
        const auto j = nlohmann::json::parse(json_text);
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
            e.arrays_path = getStr(item, "arrays_path", getStr(item, "arrays"));
            e.video_path = getStr(item, "video_path", getStr(item, "video"));
            e.meta_dir = getStr(item, "meta_dir", getStr(item, "meta"));
            e.frames = getInt(item, "frames", getInt(item, "n_frames", 0));
            e.fps = static_cast<float>(getNum(item, "fps", 30.0));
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
    if (clips.empty()) return;
    selected_index = (selected_index + 1) % static_cast<int>(clips.size());
}

void ClipCatalog::selectPrev() {
    if (clips.empty()) return;
    const int n = static_cast<int>(clips.size());
    selected_index = (selected_index - 1 + n) % n;
}

bool PreviewClip::parseFromJson(const std::string& json_text) {
    try {
        const auto j = nlohmann::json::parse(json_text);
        if (!j.is_object()) return false;

        PreviewClip parsed;
        parsed.source_name = getStr(j, "label", getStr(j, "source", getStr(j, "name", "clip")));
        parsed.fps = static_cast<float>(getNum(j, "fps", 30.0));
        if (parsed.fps <= 1e-3f) parsed.fps = 30.0f;

        const char* jn_key = j.contains("keypoint_names") ? "keypoint_names" : (j.contains("joint_names") ? "joint_names" : nullptr);
        if (jn_key != nullptr && j[jn_key].is_array()) {
            for (const auto& nm : j[jn_key]) {
                if (nm.is_string()) {
                    const std::string s = nm.get<std::string>();
                    if (parsed.head_joint_index < 0 &&
                        (s == "head" || s == "Head" || s == "nose" || s.find("head") != std::string::npos)) {
                        parsed.head_joint_index = static_cast<int>(parsed.joint_names.size());
                    }
                    parsed.joint_names.push_back(s);
                }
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
                        if (parseVec3(pt, v)) {
                            pf.joints.push_back(v);
                        }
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
                if (fr.contains("outline_2d") && fr["outline_2d"].is_array()) {
                    pf.outline_2d.reserve(fr["outline_2d"].size());
                    for (const auto& pt : fr["outline_2d"]) {
                        if (pt.is_array() && pt.size() >= 2 && pt[0].is_number() && pt[1].is_number()) {
                            pf.outline_2d.push_back({
                                static_cast<float>(pt[0].get<double>()),
                                static_cast<float>(pt[1].get<double>()),
                            });
                        }
                    }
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
        } else if (j.contains("joints") && j["joints"].is_array()) {
            // Alternative compact layout: joints: (T, J, 3) + optional face: (T,)
            const auto& all_j = j["joints"];
            const nlohmann::json* all_f = (j.contains("face") && j["face"].is_array()) ? &j["face"] : nullptr;
            for (size_t t = 0; t < all_j.size(); ++t) {
                if (!all_j[t].is_array()) continue;
                PreviewFrame pf;
                pf.t_s = static_cast<float>(t) / parsed.fps;
                for (const auto& pt : all_j[t]) {
                    std::array<float, 3> v{0.f, 0.f, 0.f};
                    if (parseVec3(pt, v)) pf.joints.push_back(v);
                }
                if (all_f != nullptr && t < all_f->size() && (*all_f)[t].is_object()) {
                    const auto& fc = (*all_f)[t];
                    pf.face.has_face_channels = true;
                    pf.face.jaw_open = static_cast<float>(getNum(fc, "jaw_open", 0.0));
                    pf.face.smile = static_cast<float>(getNum(fc, "smile", 0.15));
                    const double br_l = getNum(fc, "brow_raise_l", getNum(fc, "brow_raise", 0.0));
                    const double br_r = getNum(fc, "brow_raise_r", br_l);
                    pf.face.brow_raise = static_cast<float>(0.5 * (br_l + br_r));
                    pf.face.blink = static_cast<float>(getNum(fc, "blink", 0.0));
                    pf.face.gaze_yaw = static_cast<float>(getNum(fc, "gaze_yaw", 0.0));
                    pf.face.gaze_pitch = static_cast<float>(getNum(fc, "gaze_pitch", 0.0));
                    pf.face.spoken_text = getStr(fc, "spoken_text");
                    pf.face.gesture = getStr(fc, "gesture");
                }
                if (!pf.joints.empty()) parsed.frames.push_back(std::move(pf));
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

        if (parsed.frames.empty()) return false;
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

void PlaybackState::tick(float dt_s, const PreviewClip& clip) {
    if (!playing || clip.empty() || dt_s <= 0.0f) return;
    const int max_f = clip.frameCount() - 1;
    const int r0 = std::clamp(range_start, 0, max_f);
    const int r1 = std::clamp(range_end < 0 ? max_f : range_end, r0, max_f);
    const float t0 = static_cast<float>(r0) / clip.fps;
    const float t1 = static_cast<float>(r1) / clip.fps;

    time_s += std::min(dt_s, 0.1f);
    if (time_s > t1) {
        if (loop && t1 > t0) {
            time_s = t0 + std::fmod(time_s - t0, t1 - t0);
        } else {
            time_s = t1;
            playing = false;
        }
    }
    frame_index = std::clamp(static_cast<int>(std::floor(time_s * clip.fps + 0.5f)), r0, r1);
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
            eg.name = getStr(g, "name", eg.kind);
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
