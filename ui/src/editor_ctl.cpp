// @component avatar-one-ui-core
// @purpose   NDJSON file-tail parser and JSON state writer for avatar-one-gui Control API.
// @depends   io, core
#include "avatar_one/editor_ctl.h"
#include "avatar_one/contracts.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>

namespace avatar_one::ui {

const char* viewModeToString(ViewMode mode) {
    switch (mode) {
        case ViewMode::Wireframe: return "wireframe";
        case ViewMode::Textured: return "textured";
        case ViewMode::Contour: return "contour";
        case ViewMode::JustMeshes: return "just_meshes";
    }
    return "contour";
}

bool parseViewMode(const std::string& name, ViewMode& out) {
    if (name == "wireframe" || name == "wire" || name == "ragdoll" || name == "rag-doll" || name == "3d") {
        out = ViewMode::Wireframe;
        return true;
    }
    if (name == "textured" || name == "textured_avatar" || name == "textured_3d" || name == "avatar") {
        out = ViewMode::Textured;
        return true;
    }
    if (name == "contour" || name == "video_compare" || name == "video" || name == "compare") {
        out = ViewMode::Contour;
        return true;
    }
    if (name == "just_meshes" || name == "meshes" || name == "mesh" || name == "clay" || name == "outline") {
        out = ViewMode::JustMeshes;
        return true;
    }
    return false;
}

EditorCtl::EditorCtl(std::string ctl_ndjson_path, std::string state_json_path, bool seek_to_end)
    : ctl_path_(std::move(ctl_ndjson_path)), state_path_(std::move(state_json_path)) {
    if (seek_to_end && !ctl_path_.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(ctl_path_, ec)) {
            const auto fsize = static_cast<std::streamoff>(std::filesystem::file_size(ctl_path_, ec));
            if (!ec && fsize > 0) {
                read_offset_ = fsize;
            }
        }
    }
}

bool EditorCtl::parseCommandLine(const std::string& line, EditorCommand& out) {
    const size_t first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos || line[first] != '{') return false;
    try {
        const auto j = nlohmann::json::parse(line.substr(first));
        if (!j.is_object()) return false;
        if (!j.contains("cmd") || !j["cmd"].is_string()) return false;
        out = EditorCommand{};
        out.cmd = j["cmd"].get<std::string>();

        if (j.contains("index") && j["index"].is_number_integer()) {
            out.tab_index = j["index"].get<int>();
        }
        if (j.contains("id") && j["id"].is_string()) {
            out.id = j["id"].get<std::string>();
        }
        if (j.contains("name") && j["name"].is_string()) {
            out.name = j["name"].get<std::string>();
        }
        if (j.contains("mode") && j["mode"].is_string()) {
            out.mode = j["mode"].get<std::string>();
        }
        if (j.contains("path") && j["path"].is_string()) {
            out.path = j["path"].get<std::string>();
        }

        if (j.contains("treadmill") && j["treadmill"].is_boolean()) {
            out.has_treadmill = true;
            out.treadmill = j["treadmill"].get<bool>();
        }
        if (j.contains("play") && j["play"].is_boolean()) {
            out.has_play = true;
            out.play = j["play"].get<bool>();
        }
        auto readF = [&](const char* k, bool& flag, float& dst) {
            if (auto it = j.find(k); it != j.end() && it->is_number()) {
                flag = true;
                dst = static_cast<float>(it->get<double>());
            }
        };
        readF("walk_speed", out.has_walk_speed, out.walk_speed);
        readF("arm_l_lift", out.has_arm_l_lift, out.arm_l_lift);
        readF("arm_r_lift", out.has_arm_r_lift, out.arm_r_lift);
        readF("arm_spread", out.has_arm_spread, out.arm_spread);
        readF("smile", out.has_smile, out.smile);
        readF("jaw_open", out.has_jaw_open, out.jaw_open);
        readF("cam_yaw", out.has_cam_yaw, out.cam_yaw);
        readF("cam_pitch", out.has_cam_pitch, out.cam_pitch);
        return true;
    } catch (...) {
        return false;
    }
}

std::vector<EditorCommand> EditorCtl::pollCommands() {
    std::vector<EditorCommand> cmds;
    if (ctl_path_.empty()) return cmds;

    std::error_code ec;
    if (!std::filesystem::exists(ctl_path_, ec)) return cmds;
    const auto fsize = static_cast<std::streamoff>(std::filesystem::file_size(ctl_path_, ec));
    if (ec) return cmds;
    if (fsize < read_offset_) {
        read_offset_ = 0;  // file was truncated or recreated
    }
    if (fsize == read_offset_) return cmds;

    const std::streamoff to_read = fsize - read_offset_;
    if (to_read <= 0) return cmds;

    std::ifstream ifs(ctl_path_, std::ios::binary);
    if (!ifs) return cmds;
    ifs.seekg(read_offset_);
    std::string chunk(static_cast<size_t>(to_read), '\0');
    ifs.read(chunk.data(), to_read);
    const auto got = ifs.gcount();
    if (got <= 0) return cmds;
    chunk.resize(static_cast<size_t>(got));

    size_t pos = 0;
    while (true) {
        const size_t nl = chunk.find('\n', pos);
        if (nl == std::string::npos) {
            break;  // incomplete trailing line without '\n': keep read_offset_ at line start
        }
        EditorCommand c;
        if (parseCommandLine(chunk.substr(pos, nl - pos), c)) {
            cmds.push_back(std::move(c));
        }
        pos = nl + 1;
    }
    read_offset_ += static_cast<std::streamoff>(pos);
    return cmds;
}

bool EditorCtl::writeState(const EditorCtlStateSnapshot& snap) const {
    if (state_path_.empty()) return false;
    std::error_code ec;
    const std::filesystem::path p(state_path_);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    nlohmann::json j{
        {"format", contracts::kEditorStateFormat},
        {"tab_index", snap.tab_index},
        {"selected_clip_id", snap.selected_clip_id},
        {"view_mode", viewModeToString(snap.view_mode)},
        {"treadmill", snap.treadmill},
        {"playing", snap.playing},
        {"frame_index", snap.frame_index},
        {"frame_count", snap.frame_count},
        {"job_running", snap.job_running},
        {"active_gesture", snap.active_gesture},
        {"walk_speed", static_cast<double>(snap.walk_speed)},
        {"arm_l_lift", static_cast<double>(snap.arm_l_lift)},
        {"arm_r_lift", static_cast<double>(snap.arm_r_lift)},
        {"smile", static_cast<double>(snap.smile)},
        {"cam_yaw", static_cast<double>(snap.cam_yaw)},
        {"commands_processed", snap.commands_processed},
    };
    const std::filesystem::path tmp = p.string() + ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs) return false;
        ofs << j.dump(2) << "\n";
    }
    std::filesystem::rename(tmp, p, ec);
    if (ec) {
        std::ofstream ofs(p, std::ios::trunc);
        if (!ofs) return false;
        ofs << j.dump(2) << "\n";
    }
    return true;
}

}  // namespace avatar_one::ui
