// @component avatar-one-ui-core
// @purpose   Canonical 64-bit FNV-1a pipeline fingerprint shared with Python sdk/runtime/preview.py.
#pragma once

#include <string>

namespace avatar_one::ui {

// Computes deterministic 16-hex-char FNV-1a fingerprint of the key fit/preview pipeline files
// and data/derived/editor/fitnet_teacher.pt (size + first 64 KB + last 64 KB).
// Must match avatar_one.sdk.runtime.preview.compute_pipeline_fingerprint(repo_root) byte-for-byte.
std::string computePipelineFingerprint(const std::string& repo_root);

}  // namespace avatar_one::ui
