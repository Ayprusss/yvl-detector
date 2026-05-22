# cv-project-skeleton

A reusable skeleton for real-time computer vision projects built on the same stack as `9-vicious-detector`:

- **Phase 0** — MediaPipe hand landmark demo (environment validation)
- **Phase 1** — Webcam data collection with class hotkeys and burst mode
- **Phase 2** — Annotation in Roboflow → YOLO-format export
- **Phase 3** — YOLOv8 training via transfer learning (AMD ROCm GPU or CPU)
- **Phase 4** — Real-time inference + temporal state machine (debounce / cooldown)
- **Phase 5** — Action layer (opens a URL per detected class)

## Quick start

1. Read `SETUP.md` — it tells you how to create both virtual environments.
2. Edit `configs/project.yaml` — set your class names and action URLs.
3. Run `scripts/collect.py` (`.venv`) to gather raw images.
4. Annotate in Roboflow → export YOLO format → extract to `data/dataset/`.
5. Run `scripts/train.py` (`.venv-rocm`) to train.
6. Run `scripts/run.py` (`.venv-rocm`) for live inference.

## Directory layout

```
cv-project-skeleton/
├── configs/
│   ├── project.yaml        # class names, model path, trigger settings
│   └── actions.yaml        # class -> URL map for the action layer
├── data/
│   └── raw/                # gitignored; populated by scripts/collect.py
├── detector/
│   ├── inference.py        # stateless YOLO wrapper -> list[Detection]
│   └── state_machine.py    # temporal smoother / trigger / cooldown
├── actions/
│   ├── youtube_action.py   # opens a URL in the default browser
│   └── dispatcher.py       # routes class name -> action via actions.yaml
├── scripts/
│   ├── landmark_demo.py    # Phase 0: MediaPipe webcam demo
│   ├── collect.py          # Phase 1: webcam data collection
│   ├── browse.py           # Phase 1: image QC browser
│   ├── train.py            # Phase 3: YOLO training
│   └── run.py              # Phase 4/5: live inference + actions
├── models/                 # gitignored; put .task / .pt files here
├── runs/                   # gitignored; Ultralytics training output
├── requirements.txt        # Phase 0/1 CPU stack (opencv + mediapipe)
├── requirements-rocm.txt   # Phase 3+ GPU stack (PyTorch-ROCm + ultralytics)
└── SETUP.md                # step-by-step venv creation instructions
```

## Adapting this skeleton to a new project

1. Choose your classes (replace the placeholders in `configs/project.yaml`).
2. Update `configs/actions.yaml` with real URLs (or swap in a different action).
3. In `scripts/collect.py`, the `CLASSES` tuple is read from `configs/project.yaml` — no other file needs changing.
4. In `scripts/run.py`, box colors in `CLASS_COLORS` can be updated to taste.
5. The `detector/` layer is fully class-agnostic — it reads class names directly from the trained checkpoint. No changes needed there.
