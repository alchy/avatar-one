"""CLI vstupní bod `python -m avatar_one.sdk.workflow`."""

from __future__ import annotations

import argparse

from avatar_one.sdk import VERSION


def main() -> None:
    ap = argparse.ArgumentParser(description=f"avatar-one SDK workflow CLI (v{VERSION})")
    ap.add_argument("--version", action="store_true", help="Vypíše verzi SDK")
    args = ap.parse_args()
    if args.version:
        print(f"avatar-one sdk {VERSION}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
