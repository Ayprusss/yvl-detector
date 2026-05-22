"""
Action: open a YouTube (or any) URL in the default browser.

Uses Python's stdlib `webbrowser` — no dependency needed. This is the
"stdlib first" principle: webbrowser.open() is built in; no reason to
pull an external package for opening a URL.
"""

from __future__ import annotations

import webbrowser


def open_video(url: str) -> None:
    """Open `url` in the system default browser."""
    webbrowser.open(url)
