"""Modular presentation web studio for avatar-one (http://127.0.0.1:8766/)."""

from avatar_one.web.data import collect_status
from avatar_one.web.server import create_server

__all__ = ["collect_status", "create_server"]
