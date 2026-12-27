// @component avatar-one-ui-core
// @purpose   In-memory ClipCatalog filtering/multi-select and real-time PlaybackState treadmill + 0.45s smoothstep blending.
// @depends   io, core
#include "avatar_one/preview_data.h"

#include <algorithm>
#include <cmath>

namespace avatar_one::ui {

namespace {

float lerpf(float a, float b, float w) {
    return a + (b - a) * w;
}

}  // namespace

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
    const float w = u * u * (3.0f - 2.0f * u);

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

}  // namespace avatar_one::ui
