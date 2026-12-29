"""Zastaralý prototyp Neck Fit Editoru – nahrazen nativním C++ `avatar-fit-head-editor` a `avatar_one.web`."""

from __future__ import annotations

import sys
import warnings

DEPRECATION_MSG = (
    "avatar_one.sdk.head_bridge.neck_fit_editor je vyřazen. "
    "Použijte nativní 60fps C++ editor './run-gui-head.sh' (avatar-fit-head-editor) "
    "nebo Web Studio 'python -m avatar_one.web'."
)


def run_server(port: int = 8788) -> None:  # noqa: ARG001
    warnings.warn(DEPRECATION_MSG, DeprecationWarning, stacklevel=2)
    raise RuntimeError(DEPRECATION_MSG)


def main() -> int:
    print(DEPRECATION_MSG, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
