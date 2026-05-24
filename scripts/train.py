"""
Phase 3 — Train a YOLO model via transfer learning.

This script does NOT hand-write a training loop. Ultralytics wraps data
loading, augmentation, the forward/backward pass, the optimizer, validation,
logging, and checkpointing behind `model.train(...)`. Our job is to declare
the configuration and press go.

Transfer learning in one breath:
  `yolov8n.pt` was pretrained on COCO (80 everyday object classes, hundreds of
  thousands of images). COCO has no custom classes, but its early conv layers
  already learned generic visual primitives — edges, corners, textures — that
  transfer to recognizing *anything*. We keep those and only adapt the detection
  head to our classes. That's why a few hundred training images suffices instead
  of hundreds of thousands.

Prerequisites:
  - `data/dataset/` populated from a Roboflow export (YOLO format).
  - `data/dataset/data.yaml` exists with correct paths and `nc` / `names`.
  - `.venv-rocm` is installed (see SETUP.md).

Run with the GPU venv:
  .venv-rocm\\Scripts\\python.exe scripts\\train.py

Outputs land in runs/detect/train/:
  weights/best.pt        — best checkpoint by val mAP (the Phase 4 artifact)
  weights/last.pt        — most recent epoch (for resuming)
  results.png            — loss + mAP curves over epochs
  confusion_matrix.png   — which classes get mixed up
  val_batch*_pred.jpg    — predictions on val images (diagnose by eye)

Windows note: the `if __name__ == '__main__':` guard is REQUIRED, not stylistic.
Ultralytics' dataloader spawns worker processes; on Windows `spawn` re-imports
this module in each worker. Without the guard that re-import re-runs train()
recursively and crashes.
"""

from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO

_REPO_ROOT = Path(__file__).resolve().parent.parent

# COCO-pretrained nano checkpoint. Smallest/fastest YOLOv8 (~3M params).
# Auto-downloads on first run if not cached. Escalate to 'yolov8s.pt' only
# if nano underfits AFTER data fixes — don't reach for a bigger model to
# paper over a data problem.
MODEL = "yolov8n.pt"

# The data contract: tells YOLO where train/val/test live and the class names.
# Absolute so it resolves identically no matter the shell's working directory.
DATA = str(_REPO_ROOT / "data" / "dataset" / "data.yaml")

# Where run artifacts land. Set EXPLICITLY: Ultralytics stores a machine-wide
# runs_dir in AppData\Roaming\Ultralytics\settings.json, which can silently
# redirect outputs into whatever project was trained last. Pinning an absolute
# project path keeps best.pt in THIS repo at runs/detect/train/weights/best.pt
# (the path configs/project.yaml expects).
PROJECT = str(_REPO_ROOT / "runs" / "detect")
NAME = "train"

# --- Hyperparameters ---
EPOCHS = 100      # upper bound; early stopping usually ends training sooner
IMGSZ = 640       # input resolution — must match your Roboflow export size
BATCH = 16        # images per gradient update; lower if you hit VRAM limits
DEVICE = 0        # GPU index (0 = first GPU). Use 'cpu' to force CPU training.
PATIENCE = 20     # stop if val mAP hasn't improved for this many epochs


def main() -> None:
    model = YOLO(MODEL)
    model.train(
        data=DATA,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        patience=PATIENCE,
        project=PROJECT,
        name=NAME,
    )


if __name__ == "__main__":
    main()
