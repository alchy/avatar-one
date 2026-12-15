"""Sjednocené SDK (`avatar_one.sdk`)."""

import pathlib

VERSION = (pathlib.Path(__file__).parent / "VERSION").read_text(encoding="utf-8").strip()
