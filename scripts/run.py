"""
Phase 4/5 — Live webcam inference, trigger logic, and actions.

The full detection stack: webcam frame -> detector -> state machine -> action.
When a class clears the vote + cooldown gates, the ActionDispatcher runs its
configured action (e.g. opens a YouTube URL in the browser).

Class names, trigger settings, and action URLs all come from configs/ — no
code changes needed when you start a new project, only config edits.

Run with the GPU venv (has both ultralytics and opencv):
  .venv-rocm\\Scripts\\python.exe scripts\\run.py

Controls: show your object/gesture in front of the camera; press 'q' to quit.

Note: the FIRST inference call pauses briefly while ROCm compiles GPU kernels.
After that it runs in real time.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import yaml

# Make the repo root importable so `import detector` and `import actions` work
# regardless of which directory the caller invoked from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from actions.dispatcher import ActionDispatcher       # noqa: E402
from detector.inference import ObjectDetector         # noqa: E402
from detector.state_machine import DetectionStateMachine, TriggerEvent  # noqa: E402

# ---------------------------------------------------------------------------
# Load project config for class colors
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_CFG_PATH = _REPO_ROOT / "configs" / "project.yaml"
with open(_CFG_PATH, "r", encoding="utf-8") as _fh:
    _CFG = yaml.safe_load(_fh)

_CLASSES = _CFG.get("classes", [])

# Auto-assign BGR box colors per class (cycles through a palette).
_PALETTE = [
    (0, 220, 0),     # green
    (255, 140, 0),   # blue-ish
    (0, 165, 255),   # orange
    (255, 0, 200),   # pink
    (200, 255, 0),   # lime
    (0, 220, 220),   # yellow
]
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    c: _PALETTE[i % len(_PALETTE)] for i, c in enumerate(_CLASSES)
}
_DEFAULT_COLOR = (255, 255, 255)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def on_trigger(event: TriggerEvent, dispatcher: ActionDispatcher) -> None:
    """A class cleared the vote + cooldown gates -> run its configured action."""
    print(f"FIRE: {event.class_name}  (t={event.timestamp:.1f}s)")
    dispatcher.fire(event.class_name)


def draw_detections(frame, detections) -> None:
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = CLASS_COLORS.get(det.class_name, _DEFAULT_COLOR)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        cv2.putText(frame, label, (x1, max(y1 - 8, 12)), _FONT, 0.6, color, 2)


def draw_status(frame, state: DetectionStateMachine) -> None:
    if state.in_cooldown():
        text = f"COOLDOWN {state.cooldown_remaining():.1f}s"
        color = (0, 165, 255)  # orange
    else:
        leading, votes = state.progress()
        if leading:
            text = f"Tracking {leading}: {votes}/{state.window}"
            color = (0, 255, 255)  # yellow
        else:
            text = "Waiting..."
            color = (200, 200, 200)
    cv2.putText(frame, text, (10, 30), _FONT, 0.7, color, 2)


def main() -> None:
    detector = ObjectDetector()
    state = DetectionStateMachine()
    dispatcher = ActionDispatcher()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam at index 0.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Frame grab failed; stopping.")
                break

            frame = cv2.flip(frame, 1)  # mirror for natural interaction

            detections = detector.detect(frame)
            event = state.update(detections)
            if event is not None:
                on_trigger(event, dispatcher)

            draw_detections(frame, detections)
            draw_status(frame, state)
            cv2.imshow("cv-detector", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
