"""Programové Control API pro živé ovládání a automatickou demonstraci C++ editoru `avatar-one-gui`.

Komunikuje přes append-only NDJSON příkazový soubor `data/derived/editor/ctl.ndjson`,
který `AvatarOneApp::onFrameBegin` čte bez jakýchkoli externích síťových závislostí
a zpětně zapisuje aktuální stav do `data/derived/editor/ctl_state.json`.
"""

from __future__ import annotations

import json
import pathlib
import time

from avatar_one.sdk.core.paths import DERIVED_DIR, REPO_ROOT

REPO = REPO_ROOT
DEFAULT_CTL_PATH = DERIVED_DIR / "editor" / "ctl.ndjson"
DEFAULT_STATE_PATH = DERIVED_DIR / "editor" / "ctl_state.json"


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

    def _pick_clip_ids(self) -> tuple[str, str]:
        """Zvolí 2 platné klipy z `clips_index.json` (s bezpečným fallbackem na výchozí ID)."""
        primary_default = "101-shortclip-pose-mode/0-105"
        secondary_default = "001-walk/0-89"
        for idx_p in (self.ctl_path.parent / "clips_index.json", DERIVED_DIR / "editor" / "clips_index.json"):
            if not idx_p.is_file():
                continue
            try:
                clips = json.loads(idx_p.read_text(encoding="utf-8")).get("clips") or []
                ids = [str(c.get("id")) for c in clips if isinstance(c, dict) and c.get("id")]
                if not ids:
                    continue
                first = primary_default if primary_default in ids else ids[0]
                second = (
                    secondary_default
                    if secondary_default in ids and secondary_default != first
                    else next((cid for cid in ids if cid != first), first)
                )
                return first, second
            except Exception:
                continue
        return primary_default, secondary_default

    def run_demo_tour(self, pause_s: float = 2.0) -> list[dict]:
        """Provede živou automatickou demonstraci všech 6 záložek editoru `avatar-one-gui`."""
        clip_a, clip_b = self._pick_clip_ids()
        steps: list[dict] = []
        plan = [
            ("1. Video — výběr klipu z katalogu", lambda: (self.tab(0), self.select_clip(clip_a))[-1]),
            ("2. Contours — srovnání obrysu s reálným videem", lambda: (self.tab(1), self.view_mode("contour"))[-1]),
            ("3. Motion Fit — režim Wireframe & přehrávání", lambda: (self.tab(2), self.view_mode("wireframe"), self.set(play=True, cam_yaw=18.0))[-1]),
            ("3. Motion Fit — 3D model s texturou (Textured Avatar)", lambda: self.view_mode("textured")),
            ("3. Motion Fit — čistý DQS mesh (Just Meshes)", lambda: self.view_mode("just_meshes")),
            ("4. Head & UV — 3D hlava a UV textury", lambda: self.tab(3)),
            ("5. Train & RL — FitNet, MotionControlNet a svalové RL", lambda: self.tab(4)),
            ("6. 3D Studio — nekonečný pás + ukotvení nohou", lambda: (self.tab(5), self.view_mode("textured"), self.set(treadmill=True, play=True, walk_speed=1.1, cam_yaw=28.0))[-1]),
            ("6. 3D Studio — ovládání rukou, mimiky a gesto nod", lambda: (self.set(arm_l_lift=0.55, arm_r_lift=0.35, smile=0.75), self.gesture("nod"))[-1]),
            ("Plynulý přechod do druhého klipu", lambda: self.select_clip(clip_b)),
        ]
        for label, fn in plan:
            ev = fn()
            steps.append({"step": label, "cmd": ev})
            if pause_s > 0:
                time.sleep(pause_s)
        return steps
