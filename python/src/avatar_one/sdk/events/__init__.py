"""Kontrakt událostí mezi lingvistickým mozkem (`avatar-brain`) a tělem/hlavou (`avatar-one`).

Mozek pracuje s vysokou úrovní záměrů (`AvatarIntent/1`: řeč/visémy, pohled `look_at`, emoce/mimika,
gesto, přesun `move_to`) a dostává zpět `AvatarPerception/1` – nikdy neřeší surové 3D kosti.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class AvatarIntent:
    """Záměr z mozku (`avatar-brain`) pro motoriku a mimiku (`ithaca-avatar-intent/1`)."""

    kind: str  # "speak" | "look_at" | "gesture" | "mood" | "move_to" | "idle"
    ts: float = field(default_factory=lambda: round(time.time(), 3))
    text: str = ""
    visemes: list[dict] = field(default_factory=list)   # [{"t": 0.0, "viseme": "AA", "weight": 0.8}, ...]
    target_world_m: list[float] | None = None           # [x, y, z] v rámu podlahy (m) pro look_at / move_to
    gesture: str = ""                                   # např. "nod", "point", "wave", "explain"
    mood: dict[str, float] = field(default_factory=dict)  # {"smile": 0.4, "brow_raise": 0.2, ...}
    priority: int = 1
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "schema": "ithaca-avatar-intent/1",
            "kind": self.kind, "ts": self.ts, "text": self.text, "visemes": self.visemes,
            "target_world_m": self.target_world_m, "gesture": self.gesture,
            "mood": self.mood, "priority": self.priority, "meta": self.meta,
        }


@dataclass
class AvatarPerception:
    """Stav těla/scény vracený zpět mozku (`ithaca-avatar-perception/1`)."""

    ts: float = field(default_factory=lambda: round(time.time(), 3))
    root_pos_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    head_pos_m: list[float] = field(default_factory=lambda: [0.0, 1.6, 0.0])
    gaze_dir: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    active_action: str = "idle"
    speaking: bool = False
    meta: dict = field(default_factory=dict)
