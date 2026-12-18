// @component avatar-one-ui-core
// @purpose   Shared discovery and inspection of HEAD-IMPORTER.md head banks (assets/default_head + AVATAR_BANKS_DIR).
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace avatar_one::ui {

struct HeadBankEntry {
    std::string id;
    std::string name;
    std::string bank_dir;    // source bank directory (or fitted_dir when prefer_fitted_dir=true)
    std::string fitted_dir;  // data/derived/fitted_heads/<id> when fitted_head.json exists
    std::string status;
    bool is_default = false;
    bool is_fitted = false;
    bool has_eye = false;
    bool has_mouth = false;
};

class HeadBankRegistry {
public:
    // Resolves AVATAR_BANKS_DIR env var if set and non-empty, otherwise $HOME/AvatarBanks.
    static std::filesystem::path resolveAvatarBanksRoot();

    // Returns <repo_root>/assets/default_head (or relative assets/default_head if repo_root is empty).
    static std::filesystem::path defaultHeadDir(const std::string& repo_root);

    // Validates a single head bank directory according to HEAD-IMPORTER.md (project.json v2 + head_shape.artifact.json).
    static bool inspectBankDir(const std::filesystem::path& dir, bool is_default, HeadBankEntry& out);

    // Discovers assets/default_head + all status=="final" banks with texture.artifact.json under AvatarBanks.
    // When prefer_fitted_dir is true, bank_dir is replaced with fitted_dir if fitted_head.json exists.
    static std::vector<HeadBankEntry> discover(const std::string& repo_root, bool prefer_fitted_dir = false);

    // Checks whether data/derived/fitted_heads/<id>/fitted_head.json exists and returns its directory if so.
    static std::string findFittedDir(const std::string& repo_root, const std::string& bank_id);
};

}  // namespace avatar_one::ui
