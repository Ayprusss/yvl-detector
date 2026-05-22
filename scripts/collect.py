"""
Phase 1 — Data collection.

Opens the webcam and lets you tag frames with one of your configured classes
(from configs/project.yaml), then saves them on SPACE. Class names and capture
settings are all read from configs/project.yaml — no code changes needed when
you start a new project.

Keybindings:
  1 / 2 / ... / 9   switch active class (up to 9 classes)
  SPACE              save current frame to data/raw/<active_class>/<utc-ts>.jpg
  B                  start 5-second countdown, then burst-save N frames
                     (press B again during countdown to cancel)
  BACKSPACE          delete the most recent save (this session only)
  q                  quit

Saved frames mirror the preview (WYSIWYG). HUD overlays are drawn AFTER the
frame is copied for saving — so saved images are clean (no annotation burned in).

Run with the CPU venv:
  .venv\\Scripts\\python.exe scripts\\collect.py
"""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import cv2
import yaml

# ---------------------------------------------------------------------------
# Load project config
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_CFG_PATH = _REPO_ROOT / "configs" / "project.yaml"

with open(_CFG_PATH, "r", encoding="utf-8") as _fh:
    _CFG = yaml.safe_load(_fh)

CLASSES: tuple[str, ...] = tuple(_CFG.get("classes", ["class_a", "class_b", "negative"]))
_collect = _CFG.get("collect", {})

CAP_WIDTH: int = _collect.get("capture_width", 1280)
CAP_HEIGHT: int = _collect.get("capture_height", 720)
BURST_COUNTDOWN_SECONDS: int = _collect.get("burst_countdown_seconds", 5)
BURST_PHOTO_COUNT: int = _collect.get("burst_photo_count", 10)
BURST_INTERVAL_S: float = _collect.get("burst_interval_s", 0.15)

DATA_ROOT = _REPO_ROOT / "data" / "raw"

# Short labels for the on-screen count strip (truncated to 8 chars).
SHORT_NAMES = {c: c[:8] for c in CLASSES}

# Auto-assign BGR colors per class (cycles through a palette).
_PALETTE = [
    (255, 255, 0),   # cyan
    (255, 0, 255),   # magenta
    (0, 165, 255),   # orange
    (0, 255, 128),   # spring green
    (128, 0, 255),   # violet
    (255, 128, 0),   # sky blue
]
CLASS_COLORS = {c: _PALETTE[i % len(_PALETTE)] for i, c in enumerate(CLASSES)}

FLASH_FRAMES = 15
IMBALANCE_MIN_COUNT = 20
IMBALANCE_RATIO = 0.20


def init_counts(data_root: Path) -> dict[str, int]:
    """Scan existing class folders so previous-session counts persist."""
    counts: dict[str, int] = {}
    for c in CLASSES:
        d = data_root / c
        d.mkdir(parents=True, exist_ok=True)
        counts[c] = sum(1 for _ in d.glob("*.jpg"))
    return counts


def save_frame(frame, class_name: str, data_root: Path) -> Path:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    out = data_root / class_name / f"{ts}.jpg"
    cv2.imwrite(str(out), frame)
    return out


def check_imbalance(counts: dict[str, int]) -> str | None:
    max_c = max(counts.values())
    if max_c < IMBALANCE_MIN_COUNT:
        return None
    min_c = min(counts.values())
    if (max_c - min_c) / max_c < IMBALANCE_RATIO:
        return None
    leader = max(counts, key=lambda k: counts[k])
    laggard = min(counts, key=lambda k: counts[k])
    pct = round((max_c - min_c) / max_c * 100)
    return f"{SHORT_NAMES[leader]} ahead of {SHORT_NAMES[laggard]} by {pct}%"


def draw_hud(
    frame,
    active_class: str,
    counts: dict[str, int],
    flash_kind: str | None,
    flash_frames_left: int,
    burst_state: str = "idle",
    countdown_remaining: int = 0,
    burst_progress: int = 0,
) -> None:
    h, w = frame.shape[:2]
    color = CLASS_COLORS[active_class]

    cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), -1)
    cv2.putText(frame, f"ACTIVE: {active_class}", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    counts_str = "  ".join(f"{SHORT_NAMES[c]}: {counts[c]}" for c in CLASSES)
    cv2.putText(frame, counts_str, (12, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1)

    if burst_state == "burst":
        cv2.putText(frame, f"BURST {burst_progress}/{BURST_PHOTO_COUNT}",
                    (w - 290, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
    elif flash_frames_left > 0 and flash_kind:
        flash_color = (0, 255, 0) if flash_kind == "SAVED" else (0, 255, 255) if flash_kind == "BURST DONE" else (0, 165, 255)
        cv2.putText(frame, flash_kind, (w - 290, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, flash_color, 3)

    if burst_state == "countdown" and countdown_remaining > 0:
        text = str(countdown_remaining)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale, thickness = 8.0, 15
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
        x, y = (w - tw) // 2, (h + th) // 2
        cv2.putText(frame, text, (x, y), font, font_scale, (0, 0, 0), thickness + 8)
        cv2.putText(frame, text, (x, y), font, font_scale, (0, 255, 255), thickness)
        sub = "GET INTO POSITION"
        (sw, _), _ = cv2.getTextSize(sub, font, 0.9, 2)
        cv2.putText(frame, sub, ((w - sw) // 2, y + 60), font, 0.9, (0, 0, 0), 5)
        cv2.putText(frame, sub, ((w - sw) // 2, y + 60), font, 0.9, (0, 255, 255), 2)

    warn = check_imbalance(counts)
    if warn:
        cv2.rectangle(frame, (0, h - 70), (w, h - 35), (0, 0, 60), -1)
        cv2.putText(frame, f"BALANCE: {warn}", (12, h - 47),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

    keys_hint = "1-9 class   SPACE save   B burst   BACKSPACE undo   q quit"
    cv2.rectangle(frame, (0, h - 35), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, keys_hint, (12, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)


def main() -> None:
    counts = init_counts(DATA_ROOT)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Is it connected? Is another app using it?")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)

    active_class = CLASSES[0]
    last_saved: Path | None = None
    flash_kind: str | None = None
    flash_frames_left = 0

    burst_state = "idle"
    burst_start_time = 0.0
    burst_saves_done = 0
    burst_last_save_time = 0.0

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Capture res:     {actual_w}x{actual_h}")
    print(f"Starting counts: {counts}")
    print(f"Classes:         {CLASSES}")
    print(f"Saving under:    {DATA_ROOT.resolve()}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            save_candidate = frame.copy()

            now = time.monotonic()
            countdown_remaining = 0
            if burst_state == "countdown":
                elapsed = now - burst_start_time
                if elapsed >= BURST_COUNTDOWN_SECONDS:
                    burst_state = "burst"
                    burst_saves_done = 0
                    burst_last_save_time = 0.0
                else:
                    countdown_remaining = BURST_COUNTDOWN_SECONDS - int(elapsed)

            if burst_state == "burst":
                if burst_saves_done >= BURST_PHOTO_COUNT:
                    burst_state = "idle"
                    flash_kind = "BURST DONE"
                    flash_frames_left = FLASH_FRAMES
                elif (now - burst_last_save_time) >= BURST_INTERVAL_S:
                    path = save_frame(save_candidate, active_class, DATA_ROOT)
                    counts[active_class] += 1
                    last_saved = path
                    burst_saves_done += 1
                    burst_last_save_time = now

            if flash_frames_left > 0:
                flash_frames_left -= 1
            draw_hud(frame, active_class, counts, flash_kind, flash_frames_left,
                     burst_state, countdown_remaining, burst_saves_done)

            cv2.imshow("Collect (q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif ord("1") <= key <= ord("9"):
                idx = key - ord("1")
                if idx < len(CLASSES):
                    active_class = CLASSES[idx]
            elif key == ord("b"):
                if burst_state == "idle":
                    burst_state = "countdown"
                    burst_start_time = now
                elif burst_state == "countdown":
                    burst_state = "idle"
            elif key == ord(" ") and burst_state == "idle":
                path = save_frame(save_candidate, active_class, DATA_ROOT)
                counts[active_class] += 1
                last_saved = path
                flash_kind = "SAVED"
                flash_frames_left = FLASH_FRAMES
            elif key == 8 and burst_state == "idle":  # BACKSPACE
                if last_saved and last_saved.exists():
                    cls = last_saved.parent.name
                    last_saved.unlink()
                    counts[cls] = max(0, counts[cls] - 1)
                    last_saved = None
                    flash_kind = "DELETED"
                    flash_frames_left = FLASH_FRAMES
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"Final counts: {counts}")


if __name__ == "__main__":
    main()
