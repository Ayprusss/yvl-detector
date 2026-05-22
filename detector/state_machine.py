"""
Decision layer — temporal smoother, trigger gate, and cooldown.

The detector tells us what's in each frame; this class decides whether the
user *meant* a gesture. It exists because models jitter: trusting any single
frame would make the system fire on noise. Three mechanisms, all classic
systems ideas:

  * Temporal smoothing — keep the last `window` frames' votes and require a
    class to win at least `min_votes` of them. One bad frame can't trigger.
  * Debouncing — same principle that stops a physical button press registering
    twice. A momentary flicker to a class won't reach the vote threshold.
  * Cooldown / hysteresis — after firing, ignore everything for `cooldown_s`
    seconds so holding a gesture doesn't re-fire it every frame.

Per-frame, we reduce all detections to a single vote: the highest-confidence
detection at or above `conf_threshold`, or None if nothing clears the bar.
The negative class votes are counted (they crowd out real classes — exactly
what a negative class is for) but are never allowed to fire an action.

To adapt to a new project: update `trigger_classes` in configs/project.yaml.
No code changes needed here.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG = _REPO_ROOT / "configs" / "project.yaml"

# Fallback defaults (used if the config file is missing or incomplete).
_DEFAULT_WINDOW = 15
_DEFAULT_MIN_VOTES = 12
_DEFAULT_CONF_THRESHOLD = 0.7
_DEFAULT_COOLDOWN_S = 5.0


@dataclass(frozen=True)
class TriggerEvent:
    """Emitted exactly once when a class clears the vote + cooldown gates."""

    class_name: str
    timestamp: float  # time.monotonic() seconds


class DetectionStateMachine:
    def __init__(
        self,
        trigger_classes: Sequence[str] | None = None,
        window: int | None = None,
        min_votes: int | None = None,
        conf_threshold: float | None = None,
        cooldown_s: float | None = None,
        config_path: Path | str = _DEFAULT_CONFIG,
    ) -> None:
        cfg = self._load_config(Path(config_path))
        sm = cfg.get("state_machine", {})

        self.window = window if window is not None else sm.get("window", _DEFAULT_WINDOW)
        self.min_votes = min_votes if min_votes is not None else sm.get("min_votes", _DEFAULT_MIN_VOTES)
        self.conf_threshold = conf_threshold if conf_threshold is not None else sm.get("conf_threshold", _DEFAULT_CONF_THRESHOLD)
        self.cooldown_s = cooldown_s if cooldown_s is not None else sm.get("cooldown_s", _DEFAULT_COOLDOWN_S)

        if trigger_classes is not None:
            self.trigger_classes = set(trigger_classes)
        else:
            self.trigger_classes = set(cfg.get("trigger_classes", []))

        self._history: deque[str | None] = deque(maxlen=self.window)
        self._cooldown_until = 0.0

    def update(self, detections) -> TriggerEvent | None:
        """Feed one frame's detections. Returns a TriggerEvent at most once per
        gesture (then enters cooldown), else None."""
        self._history.append(self._frame_vote(detections))

        now = time.monotonic()
        if now < self._cooldown_until:
            return None
        if len(self._history) < self.window:
            return None

        winner, votes = self._leading_vote()
        if (
            winner is not None
            and votes >= self.min_votes
            and winner in self.trigger_classes
        ):
            self._cooldown_until = now + self.cooldown_s
            self._history.clear()
            return TriggerEvent(class_name=winner, timestamp=now)
        return None

    def _frame_vote(self, detections) -> str | None:
        best = None
        for det in detections:
            if det.confidence >= self.conf_threshold:
                if best is None or det.confidence > best.confidence:
                    best = det
        return best.class_name if best else None

    def _leading_vote(self) -> tuple[str | None, int]:
        counts = Counter(v for v in self._history if v is not None)
        if not counts:
            return None, 0
        cls, n = counts.most_common(1)[0]
        return cls, n

    def progress(self) -> tuple[str | None, int]:
        """(leading class, its vote count) — for the HUD 'Tracking X: n/15' display."""
        return self._leading_vote()

    def in_cooldown(self) -> bool:
        return time.monotonic() < self._cooldown_until

    def cooldown_remaining(self) -> float:
        return max(0.0, self._cooldown_until - time.monotonic())

    @staticmethod
    def _load_config(path: Path) -> dict:
        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
