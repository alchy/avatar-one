// @component avatar-one-head-hook
// @purpose   Isolated IthacaHeadModule (HEAD-IMPORTER.md bank discovery) and NullHeadModule (--no-head).
#include "avatar_one/head_hook.h"
#include "avatar_one/head_bank_registry.h"

#include <ithaca/view/canvas.h>

#include <algorithm>
#include <cstdio>

namespace avatar_one::ui {

namespace {

// Body-only segmentation mode (--no-head): hides head controls while keeping static default_head active.
class NullHeadModule final : public IHeadModule {
public:
    explicit NullHeadModule(std::string repo_root)
        : default_dir_(HeadBankRegistry::defaultHeadDir(repo_root).string()) {}

    bool enabled() const override { return false; }
    std::string activeBankDir() const override { return default_dir_; }
    std::string activeBankLabel() const override { return "default_head (static, --no-head)"; }
    void refreshBanks() override {}
    const std::vector<HeadBankEntry>& banks() const override { return empty_; }

    bool drawBankSelectorCard(ithaca::view::Ui& ui, ithaca::view::Box box, bool /*busy*/) override {
        using namespace ithaca::view;
        Canvas& c = ui.canvas("head_disabled_card", box);
        c.rect(box, Ink::Panel, 6.f);
        c.frame(box, Ink::LineSoft, 6.f, 1.f);
        c.textFit({box.x + 10.f, box.y + 6.f}, "Head Module: DISABLED (--no-head)", box.w - 20.f, Ink::Apricot, Font::Label, Align::Left);
        c.textFit({box.x + 10.f, box.y + 24.f},
                  "Ovládání hlavy a mimiky je vypnuté. Tělo používá statickou základní hlavu (assets/default_head).",
                  box.w - 20.f, Ink::Hint, Font::Label, Align::Left);
        return false;
    }

private:
    std::string default_dir_;
    std::vector<HeadBankEntry> empty_;
};

// Active head module: discovers assets/default_head + AvatarBanks via shared HeadBankRegistry.
class IthacaHeadModule final : public IHeadModule {
public:
    explicit IthacaHeadModule(std::string repo_root) : repo_root_(std::move(repo_root)) {
        refreshBanks();
    }

    bool enabled() const override { return true; }

    std::string activeBankDir() const override {
        if (selected_ >= 0 && selected_ < static_cast<int>(banks_.size())) {
            return banks_[static_cast<size_t>(selected_)].bank_dir;
        }
        return HeadBankRegistry::defaultHeadDir(repo_root_).string();
    }

    std::string activeBankLabel() const override {
        if (selected_ >= 0 && selected_ < static_cast<int>(banks_.size())) {
            const auto& b = banks_[static_cast<size_t>(selected_)];
            return b.is_default ? (b.id + " (" + b.name + ")") : b.id;
        }
        return "default_head";
    }

    void refreshBanks() override {
        const std::string prev_id = (selected_ >= 0 && selected_ < static_cast<int>(banks_.size()))
                                        ? banks_[static_cast<size_t>(selected_)].id
                                        : "default_head";
        banks_ = HeadBankRegistry::discover(repo_root_, /*prefer_fitted_dir=*/true);

        selected_ = banks_.empty() ? -1 : 0;
        for (int i = 0; i < static_cast<int>(banks_.size()); ++i) {
            if (banks_[static_cast<size_t>(i)].id == prev_id) {
                selected_ = i;
                break;
            }
        }
    }

    const std::vector<HeadBankEntry>& banks() const override { return banks_; }

    bool drawBankSelectorCard(ithaca::view::Ui& ui, ithaca::view::Box box, bool busy) override {
        using namespace ithaca::view;
        Canvas& c = ui.canvas("head_bank_selector_card", box);
        c.rect(box, Ink::Panel, 6.f);
        c.frame(box, Ink::LineSoft, 6.f, 1.f);
        c.textFit({box.x + 10.f, box.y + 5.f},
                  "0. Připojení fitované hlavy (připravíš přes ./run-gui-head.sh · ★ = předfitovaná)",
                  box.w - 120.f, Ink::Aqua, Font::Label, Align::Left);
        char sub[220];
        std::snprintf(sub, sizeof(sub), "Aktivní hlava: %s  |  Nalezeno %zu hotových bank (vždy min. default_head)",
                      activeBankLabel().c_str(), banks_.size());
        c.textFit({box.x + 10.f, box.y + 21.f}, sub, box.w - 120.f, Ink::Hint, Font::Label, Align::Left);
        c.line({box.x + 10.f, box.y + 37.f}, {box.x + box.w - 10.f, box.y + 37.f}, Ink::LineSoft, 1.f);

        ui.place({box.x + box.w - 104.f, box.y + 6.f, 94.f, 24.f});
        if (ui.button("btn_rescan_heads", "Rescan Banks").clicked) {
            refreshBanks();
        }

        const float inner_x = box.x + 10.f;
        const float inner_w = std::max(40.f, box.w - 20.f);
        const float y0 = box.y + 42.f;
        const size_t max_show = std::min<size_t>(banks_.size(), 8);
        bool changed = false;
        if (max_show == 0) return false;
        const size_t cols = std::min<size_t>(max_show, 4);
        const float bw = (inner_w - 6.f * static_cast<float>(cols - 1)) / static_cast<float>(cols);
        for (size_t i = 0; i < max_show; ++i) {
            const size_t row = i / 4;
            const size_t col = i % 4;
            const auto& b = banks_[i];
            char bid[32], blbl[96];
            std::snprintf(bid, sizeof(bid), "hb_sel_%zu", i);
            std::snprintf(blbl, sizeof(blbl), "%s%s%s",
                          (static_cast<int>(i) == selected_) ? "● " : "",
                          b.is_fitted ? "★ " : "",
                          b.id.c_str());
            ui.place({inner_x + static_cast<float>(col) * (bw + 6.f), y0 + static_cast<float>(row) * 28.f, bw, 24.f});
            if (ui.button(bid, blbl).clicked && !busy && static_cast<int>(i) != selected_) {
                selected_ = static_cast<int>(i);
                changed = true;
            }
        }
        return changed;
    }

private:
    std::string repo_root_;
    std::vector<HeadBankEntry> banks_;
    int selected_ = -1;
};

}  // namespace

std::unique_ptr<IHeadModule> createHeadModule(const std::string& repo_root, bool enable_head) {
    if (!enable_head) {
        return std::make_unique<NullHeadModule>(repo_root);
    }
    return std::make_unique<IthacaHeadModule>(repo_root);
}

}  // namespace avatar_one::ui
