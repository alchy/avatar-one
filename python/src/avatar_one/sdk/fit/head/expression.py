"""Zpětně kompatibilní re-export shim pro `avatar_one.sdk.head.expression`."""

from __future__ import annotations

from avatar_one.sdk.head.expression import (
    HeadExpressionParams,
    _estimate_eye_centers,
    apply_head_expression,
    estimate_eye_centers,
)

__all__ = [
    "HeadExpressionParams",
    "apply_head_expression",
    "estimate_eye_centers",
]
