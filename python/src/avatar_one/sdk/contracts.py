"""Centrální konstanty všech JSON/NDJSON schémat sdílených mezi Python SDK a C++ GUI."""

from __future__ import annotations

JOB_EVENTS_SCHEMA = "ithaca-job-events/1"
PREVIEW_FORMAT = "ithaca-preview/1"
CLIPS_FORMAT = "ithaca-clips/1"
LIVE_ITER_FORMAT = "ithaca-live-iter/1"
MESH_FORMAT = "ithaca-mesh/1"
EDITOR_STATE_FORMAT = "ithaca-editor-state/1"
BEHAVIOR_FORMAT = "ithaca-behavior/1"
HEAD_SUMMARY_FORMAT = "ithaca-head-summary/1"
EDITOR_CTL_FORMAT = "ithaca-editor-ctl/1"
AVATAR_INTENT_FORMAT = "ithaca-avatar-intent/1"
ACTIONS_FORMAT = "ithaca-actions/1"

__all__ = [
    "JOB_EVENTS_SCHEMA",
    "PREVIEW_FORMAT",
    "CLIPS_FORMAT",
    "LIVE_ITER_FORMAT",
    "MESH_FORMAT",
    "EDITOR_STATE_FORMAT",
    "BEHAVIOR_FORMAT",
    "HEAD_SUMMARY_FORMAT",
    "EDITOR_CTL_FORMAT",
    "AVATAR_INTENT_FORMAT",
    "ACTIONS_FORMAT",
]
