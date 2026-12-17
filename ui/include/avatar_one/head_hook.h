// @component avatar-one-head-hook
// @purpose   Thin plugin hook isolating head bank management & mimicry from the body/motion editor.
//            When disabled (--no-head / AVATAR_ONE_HEAD=0), NullHeadModule hides head controls while
//            always keeping the static default head (`assets/default_head`) so no headless avatar exists.
#pragma once

#include <ithaca/view/ui.h>

#include <memory>
#include <string>
#include <vector>

namespace avatar_one::ui {

struct HeadBankEntry {
    std::string id;
    std::string name;
    std::string bank_dir;
    std::string status;
    bool is_default = false;
    bool is_fitted = false;
    bool has_eye = false;
    bool has_mouth = false;
};

class IHeadModule {
public:
    virtual ~IHeadModule() = default;

    // True when head controls/bank switching are active; false in --no-head body-only segmentation mode.
    virtual bool enabled() const = 0;

    // Always returns a valid head bank directory (assets/default_head or selected /Users/j/AvatarBanks/<id>).
    virtual std::string activeBankDir() const = 0;
    virtual std::string activeBankLabel() const = 0;

    // Rescan assets/default_head and /Users/j/AvatarBanks/*/texture/texture.artifact.json.
    virtual void refreshBanks() = 0;
    virtual const std::vector<HeadBankEntry>& banks() const = 0;

    // Self-contained UI card for attaching a prepared fitted head (from run-gui-head.sh) or default_head.
    // Returns true if the user selected a different head.
    virtual bool drawBankSelectorCard(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy) = 0;
};

// Factory: returns IthacaHeadModule when enable_head == true, otherwise NullHeadModule.
std::unique_ptr<IHeadModule> createHeadModule(const std::string& repo_root, bool enable_head);

}  // namespace avatar_one::ui
