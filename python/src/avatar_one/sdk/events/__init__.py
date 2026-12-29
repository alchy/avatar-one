"""Kontrakt událostí mezi lingvistickým mozkem (`avatar-brain` / cb11 ConBond) a tělem/hlavou (`avatar-one`).

Sladěno 1:1 se `/state/sdk_brain_v1` (`ithaca-avatar-intent/1`):
  - mozek posílá vysokou úroveň záměrů (`AvatarIntent`: `phase`, `spoken_text`, `stance`, `polarity`,
    `gesture_hint`, `gaze_hint`, `confidence`, `visemes`, `citations`, `world`),
  - tělo/GUI vrací `AvatarPerception` / `PlaybackFeedback` (`speaking_started`, `speaking_done`, `interrupted`).
  - NDJSON serializace (`to_ndjson` / `from_ndjson`) je přímo kompatibilní s `ithaca-job-events/1` pro C++ `ui/`.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from avatar_one.sdk.contracts import AVATAR_INTENT_FORMAT, AVATAR_PERCEPTION_FORMAT

INTENT_FORMAT = AVATAR_INTENT_FORMAT
PERCEPTION_FORMAT = AVATAR_PERCEPTION_FORMAT


@dataclass
class AvatarIntent:
    """Záměr z mozku (`avatar-brain`) pro motoriku, mimiku a UI (`ithaca-avatar-intent/1`)."""

    turn_id: int = 0
    ts_s: float = field(default_factory=lambda: round(time.time(), 3))
    lang: str = "cs"
    world: dict = field(default_factory=lambda: {"id": "reality", "kind": "reality", "title": ""})
    phase: str = "idle"                 # listening | thinking | speaking | waiting_clarify | idle
    stage_hint: str = "done"            # parse | lookup | verify | deduce | external | done
    spoken_text: str = ""               # hlasově čistý text bez hranatých citací pro TTS + lip-sync
    stance: str = "confident"           # confident | cautious | honest_unknown | inquisitive | acknowledge
    polarity: str | None = None         # yes | no | None (přímý trigger pro přikývnutí / zavrtění)
    gesture_hint: str = "none"          # nod | shake | shrug | tilt | open_hands | none
    gaze_hint: str = "user"             # user | up_think | side_recall | down_check
    confidence: float | None = None     # 0..1
    temporal_status: str = "timeless"   # timeless | grounded | temporal_supersession | temporal_conflict
    visemes: list[dict] = field(default_factory=list)   # [{"t": 0.0, "viseme": "AA", "weight": 0.8}]
    mood: dict[str, float] = field(default_factory=dict)
    agenda: dict | None = None
    citations: list[dict] = field(default_factory=list)
    trace: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "format": AVATAR_INTENT_FORMAT,
            "turn_id": self.turn_id, "ts_s": self.ts_s, "lang": self.lang, "world": self.world,
            "phase": self.phase, "stage_hint": self.stage_hint, "spoken_text": self.spoken_text,
            "stance": self.stance, "polarity": self.polarity, "gesture_hint": self.gesture_hint,
            "gaze_hint": self.gaze_hint, "confidence": self.confidence,
            "temporal_status": self.temporal_status, "visemes": self.visemes,
            "mood": self.mood, "agenda": self.agenda, "citations": self.citations, "trace": self.trace,
        }

    def to_ndjson(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "AvatarIntent":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_ndjson(cls, line: str) -> "AvatarIntent":
        return cls.from_dict(json.loads(line))


@dataclass
class AvatarPerception:
    """Stav těla/scény a zpětná vazba přehrávání vracená zpět mozku (`ithaca-avatar-perception/1`)."""

    ts_s: float = field(default_factory=lambda: round(time.time(), 3))
    playback_event: str = ""            # "" | speaking_started | speaking_done | interrupted
    turn_id: int = 0
    root_pos_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    head_pos_m: list[float] = field(default_factory=lambda: [0.0, 1.6, 0.0])
    gaze_dir: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    active_action: str = "idle"
    speaking: bool = False
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "format": AVATAR_PERCEPTION_FORMAT,
            "ts_s": self.ts_s, "playback_event": self.playback_event, "turn_id": self.turn_id,
            "root_pos_m": self.root_pos_m, "head_pos_m": self.head_pos_m, "gaze_dir": self.gaze_dir,
            "active_action": self.active_action, "speaking": self.speaking, "meta": self.meta,
        }


__all__ = [
    "AVATAR_INTENT_FORMAT",
    "AVATAR_PERCEPTION_FORMAT",
    "AvatarIntent",
    "AvatarPerception",
    "INTENT_FORMAT",
    "PERCEPTION_FORMAT",
]
