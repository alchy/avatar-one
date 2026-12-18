// @component avatar-one-ui-core
// @purpose   Central schema/format constants shared between Python SDK (contracts.py) and C++ GUI.
#pragma once

namespace avatar_one::contracts {

inline constexpr const char* kJobEventsSchema    = "ithaca-job-events/1";
inline constexpr const char* kPreviewFormat      = "ithaca-preview/1";
inline constexpr const char* kClipsFormat        = "ithaca-clips/1";
inline constexpr const char* kLiveIterFormat     = "ithaca-live-iter/1";
inline constexpr const char* kMeshFormat         = "ithaca-mesh/1";
inline constexpr const char* kEditorStateFormat  = "ithaca-editor-state/1";
inline constexpr const char* kBehaviorFormat     = "ithaca-behavior/1";
inline constexpr const char* kHeadSummaryFormat  = "ithaca-head-summary/1";
inline constexpr const char* kEditorCtlFormat    = "ithaca-editor-ctl/1";
inline constexpr const char* kAvatarIntentFormat = "ithaca-avatar-intent/1";
inline constexpr const char* kActionsFormat      = "ithaca-actions/1";

}  // namespace avatar_one::contracts
