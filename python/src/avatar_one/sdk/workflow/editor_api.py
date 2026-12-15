"""Programové Control API pro živé ovládání a automatickou demonstraci C++ editoru `avatar-one-gui`.

Komunikuje přes append-only NDJSON příkazový soubor `data/derived/editor/ctl.ndjson`,
který `AvatarOneApp::onFrameBegin` čte bez jakýchkoli externích síťových závislostí
a zpětně zapisuje aktuální stav do `data/derived/editor/ctl_state.json`.
"""

from __future__ import annotations

import json
import pathlib
import time

REPO = pathlib.Path(__file__).resolve().parents[5]
DEFAULT_CTL_PATH = REPO / "data" / "derived" / "editor" / "ctl.ndjson"
DEFAULT_STATE_PATH = REPO / "data" / "derived" / "editor" / "ctl_state.json"


class EditorController:
    """Klient pro ovládání běžící instance `avatar-one-gui` přes jeho Control API."""

    def __init__(
        self,
        ctl_path: pathlib.Path | str = DEFAULT_CTL_PATH,
        state_path: pathlib.Path | str = DEFAULT_STATE_PATH,
    ) -> None:
        self.ctl_path = pathlib.Path(ctl_path)
        self.state_path = pathlib.Path(state_path)
        self.ctl_path.parent.mkdir(parents=True, exist_ok=True)

    def send(self, cmd: dict) -> dict:
        """Zapíše jeden NDJSON příkaz pro běžící `avatar-one-gui`."""
        payload = {"ts": round(time.time(), 3), **cmd}
        with self.ctl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            f.flush()
        return payload

    def tab(self, index: int) -> dict:
        return self.send({"cmd": "tab", "index": int(index)})

    def select_clip(self, clip_id: str) -> dict:
        return self.send({"cmd": "select_clip", "id": str(clip_id)})

    def view_mode(self, mode: str) -> dict:
        """Přepne režim zobrazení: `ragdoll` | `outline` | `textured` | `video_compare`."""
        return self.send({"cmd": "view_mode", "mode": str(mode)})

    def set(self, **kwargs) -> dict:
        """Nastaví parametry/slidery editoru (`treadmill`, `play`, `walk_speed`, `arm_l_lift`, `arm_r_lift`, `smile`, `cam_yaw`, ...)."""
        return self.send({"cmd": "set", **kwargs})

    def gesture(self, name: str) -> dict:
        return self.send({"cmd": "gesture", "name": str(name)})

    def action(self, action_id: str) -> dict:
        return self.send({"cmd": "action", "id": str(action_id)})

    def quit(self) -> dict:
        return self.send({"cmd": "quit"})

    def read_state(self) -> dict | None:
        if not self.state_path.is_file():
            return None
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def run_demo_tour(self, pause_s: float = 2.0) -> list[dict]:
        """Provede živou automatickou demonstraci všech funkcí editoru `avatar-one-gui`."""
        steps: list[dict] = []
        plan = [
            ("1. Import & analýza klipů", lambda: self.tab(0)),
            ("Výběr reálného videa 101-shortclip-pose-mode", lambda: self.select_clip("101-shortclip-pose-mode/0-105")),
            ("2. Body & Motion Fit — režim Rag-doll", lambda: (self.tab(1), self.view_mode("ragdoll"), self.set(play=True, cam_yaw=18.0))[-1]),
            ("Srovnání s reálným videem — režim Outline / Video Compare", lambda: self.view_mode("video_compare")),
            ("Čistá kontura pohybu — režim Outline", lambda: self.view_mode("outline")),
            ("3D model s texturou — režim Textured 3D", lambda: self.view_mode("textured")),
            ("3. Head & Mimic Fit", lambda: self.tab(2)),
            ("4. Train NN (výběr klipů pro FitNet)", lambda: self.tab(3)),
            ("5. 3D Avatar Studio — Nekonečný pás + mřížka + ukotvení nohou", lambda: (self.tab(4), self.view_mode("ragdoll"), self.set(treadmill=True, play=True, walk_speed=1.1, cam_yaw=28.0))[-1]),
            ("Ovládání rukou a mimiky slidery + gesto nod", lambda: (self.set(arm_l_lift=0.55, arm_r_lift=0.35, smile=0.75), self.gesture("nod"))[-1]),
            ("Plynulý přechod do chůze z jiného videa", lambda: self.select_clip("001-walk/0-80")),
        ]
        for label, fn in plan:
            ev = fn()
            steps.append({"step": label, "cmd": ev})
            if pause_s > 0:
                time.sleep(pause_s)
        return steps
