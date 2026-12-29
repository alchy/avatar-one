// @component avatar-one-ui-core
// @purpose   Shared HeadBankRegistry implementation used by both avatar-one-gui and avatar-fit-head-editor.
// @depends   io, core
#include "avatar_one/head_bank_registry.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <fstream>

namespace avatar_one::ui {

namespace {

std::filesystem::path readEnvBankDir(const char* name) {
    const char* raw = std::getenv(name);
    if (raw == nullptr) return {};
    std::string s(raw);
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    const auto b = s.find_last_not_of(" \t\r\n");
    s = s.substr(a, b - a + 1);
    if (s == "~" || s.rfind("~/", 0) == 0) {
        if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
            return s.size() <= 2 ? std::filesystem::path(home) : (std::filesystem::path(home) / s.substr(2));
        }
    }
    return std::filesystem::path(s);
}

}  // namespace

std::filesystem::path HeadBankRegistry::resolveAvatarBanksRoot() {
    if (auto p = readEnvBankDir("AVATAR_ONE_HEAD_BANKS_DIR"); !p.empty()) {
        return p;
    }
    if (auto p = readEnvBankDir("AVATAR_BANKS_DIR"); !p.empty()) {
        return p;
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        return std::filesystem::path(home) / "AvatarBanks";
    }
    return std::filesystem::path("AvatarBanks");
}

std::filesystem::path HeadBankRegistry::defaultHeadDir(const std::string& repo_root) {
    if (repo_root.empty()) {
        return std::filesystem::path("assets") / "default_head";
    }
    return std::filesystem::path(repo_root) / "assets" / "default_head";
}

std::string HeadBankRegistry::findFittedDir(const std::string& repo_root, const std::string& bank_id) {
    if (bank_id.empty()) return {};
    std::error_code ec;
    const std::filesystem::path fitted_dir =
        std::filesystem::path(repo_root) / "data" / "derived" / "fitted_heads" / bank_id;
    if (std::filesystem::is_regular_file(fitted_dir / "fitted_head.json", ec)) {
        return fitted_dir.string();
    }
    return {};
}

bool HeadBankRegistry::inspectBankDir(const std::filesystem::path& dir, bool is_default, HeadBankEntry& out) {
    std::error_code ec;
    const auto proj_p = dir / "project.json";
    const auto head_p = dir / "head_fit" / "head_shape.artifact.json";
    if (!std::filesystem::is_regular_file(proj_p, ec) || !std::filesystem::is_regular_file(head_p, ec)) {
        return false;
    }
    try {
        std::ifstream ifs(proj_p);
        if (!ifs) return false;
        const auto doc = nlohmann::json::parse(ifs);
        if (doc.value("format", "") != "ithaca-avatar-project" || doc.value("version", 0) != 2) {
            return false;
        }
        out = HeadBankEntry{};
        out.id = is_default ? "default_head" : dir.filename().string();
        out.name = doc.value("name", out.id);
        out.bank_dir = std::filesystem::weakly_canonical(dir, ec).string();
        if (out.bank_dir.empty()) out.bank_dir = dir.string();
        out.status = doc.value("status", "");
        out.is_default = is_default;
        out.has_eye = std::filesystem::is_regular_file(dir / "eye" / "eye_assembly.artifact.json", ec);
        out.has_mouth = std::filesystem::is_regular_file(dir / "mouth" / "animation.artifact.json", ec);
        return true;
    } catch (...) {
        return false;
    }
}

std::vector<HeadBankEntry> HeadBankRegistry::discover(const std::string& repo_root, bool prefer_fitted_dir) {
    std::vector<HeadBankEntry> banks;
    std::error_code ec;

    auto attachFitted = [&](HeadBankEntry& e) {
        const std::string fd = findFittedDir(repo_root, e.id);
        if (!fd.empty()) {
            e.fitted_dir = fd;
            e.is_fitted = true;
            if (prefer_fitted_dir) {
                e.bank_dir = fd;
            }
        }
    };

    HeadBankEntry def_entry;
    if (inspectBankDir(defaultHeadDir(repo_root), true, def_entry)) {
        attachFitted(def_entry);
        banks.push_back(std::move(def_entry));
    }

    const std::filesystem::path root = resolveAvatarBanksRoot();
    if (std::filesystem::is_directory(root, ec)) {
        std::vector<std::filesystem::path> dirs;
        for (const auto& it : std::filesystem::directory_iterator(root, ec)) {
            if (!it.is_directory()) continue;
            const std::string nm = it.path().filename().string();
            if (nm.empty() || nm.front() == '_') continue;
            if (std::filesystem::is_regular_file(it.path() / "texture" / "texture.artifact.json", ec)) {
                dirs.push_back(it.path());
            }
        }
        std::sort(dirs.begin(), dirs.end());
        for (const auto& d : dirs) {
            HeadBankEntry e;
            if (inspectBankDir(d, false, e) && e.status == "final") {
                attachFitted(e);
                banks.push_back(std::move(e));
            }
        }
    }

    return banks;
}

}  // namespace avatar_one::ui
