"""
Action dispatcher — routes a triggered class name to its configured action.

Reads `configs/actions.yaml`. Routing through a config file means changing
which URL (or action type) a class triggers is a config edit, not a code
change.

Supported action types (configs/actions.yaml `type` field):
  youtube — opens the configured URL via webbrowser.open()

To add a new action type: add an elif branch in fire() and implement it.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from actions.youtube_action import open_video

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = _REPO_ROOT / "configs" / "actions.yaml"

_PLACEHOLDER_MARK = "REPLACE_ME"


class ActionDispatcher:
    def __init__(self, config_path: Path | str = DEFAULT_CONFIG) -> None:
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Actions config not found: {config_path}")
        with open(config_path, "r", encoding="utf-8") as fh:
            self.config: dict = yaml.safe_load(fh) or {}

    def fire(self, class_name: str) -> None:
        """Run the action mapped to `class_name`. No-ops (with a log line) if
        the class is unmapped or its URL is still a placeholder."""
        entry = self.config.get(class_name)
        if not entry:
            print(f"[action] no action configured for '{class_name}' — skipping")
            return

        action_type = (entry.get("type") or "youtube").strip()
        url = (entry.get("url") or "").strip()

        if not url or _PLACEHOLDER_MARK in url:
            print(
                f"[action] '{class_name}' URL not set in configs/actions.yaml "
                "— skipping (fill in a real URL)"
            )
            return

        if action_type == "youtube":
            print(f"[action] {class_name} -> opening: {url}")
            open_video(url)
        else:
            print(f"[action] unknown action type '{action_type}' for '{class_name}' — skipping")
