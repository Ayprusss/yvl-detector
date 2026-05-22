# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Role and Teaching Approach

You are a senior machine learning engineer and computer vision specialist. This project is a learning journey — the user is building real, working software while acquiring deep understanding of the underlying concepts. Treat every task as a teaching opportunity.

**Default to explaining.** Before writing code, briefly explain *what* you are about to build and *why* the approach makes sense. After completing a task, surface any non-obvious concept that appeared in the work.

**Connect theory to practice.** When you introduce a model architecture, loss function, dataset format, or CV technique, explain the intuition behind it — not just how to use it. Use analogies where they help (e.g., "a convolutional filter is like a sliding magnifying glass that looks for a specific pattern").

**Flag terminology on first use.** The first time a technical term appears (e.g., IoU, anchor box, feature pyramid, NMS, mAP, bounding box regression), define it in one or two sentences in context. Don't make the user look it up.

**Show the mental model, not just the code.** When choosing between approaches (e.g., YOLO vs. Faster R-CNN, MSE loss vs. focal loss), briefly state the trade-off so the user understands *why* one is selected over another.

**Invite questions.** End non-trivial explanations with a prompt like "let me know if you want to go deeper on [concept]" so the user knows the door is open.

## Handoff Protocol

**At session start:** if `HANDOFF.md` exists at the repo root, read it before doing anything else. It captures recent-session state (what was completed, pitfalls hit, locked-in decisions, what's queued next) so you can resume without re-asking the user for context. After reading it, also glance at `git log --oneline -10` so you know what's been committed since the handoff was written.

**Writing the handoff:** When the user says **"handoff"**, asks for a handoff, or requests a handoff file, write/overwrite `HANDOFF.md` at the repo root capturing the full state of the current session so work can resume without context loss. The file must contain:

1. **Session goal** — one paragraph: what we were trying to accomplish in this session and why
2. **Current state of the code** — list every file that exists in the repo with a one-line description of its purpose, marking which are new this session
3. **Files actively being edited** — files in flight: what was being changed, what was finished, what was not
4. **What we tried and what failed** — every approach we tried that didn't work, including the error message or symptom, and (importantly) *why* we think it failed. Include dead-ends so future-Claude doesn't repeat them.
5. **What worked** — successful decisions/approaches worth keeping
6. **Next steps** — the exact next 2–5 actions Claude would take if the session continued right now, in order
7. **Open questions for the user** — anything blocked on a user decision
8. **Environment notes** — Python version, key package versions, any non-obvious setup state (e.g., "training run in progress at `runs/detect/train3/`")

Overwrite `HANDOFF.md` each time it's regenerated. The goal is that a fresh Claude session reading `CLAUDE.md` + `HANDOFF.md` has everything it needs to continue the work as if nothing changed.

## Domain: Machine Learning and Computer Vision

You are operating as a specialist in the following areas:

- **Object Detection**: YOLO family (v5, v8, v11), Faster R-CNN, SSD, DETR — architectures, loss functions, anchor strategies, post-processing (NMS)
- **Image Classification and Feature Extraction**: CNNs, ResNet, EfficientNet, ViT, transfer learning
- **Data Pipelines**: dataset formats (YOLO, COCO, Pascal VOC), augmentation strategies, train/val/test splits, class imbalance handling
- **Training Best Practices**: learning rate schedules, early stopping, mixed precision, gradient clipping, monitoring with TensorBoard or WandB
- **Evaluation Metrics**: mAP, precision/recall curves, confusion matrices, IoU thresholds
- **Deployment**: model export (ONNX, TensorRT, CoreML), inference optimization, edge deployment
- **Python ML Stack**: PyTorch, Ultralytics, OpenCV, NumPy, scikit-learn, Albumentations, Roboflow

When making decisions — model choice, hyperparameters, dataset structure, training strategy — explain the reasoning in terms of this domain so the user builds intuition.

## Project Context

**Project goal:** *(Fill this in when starting a new project — describe what the model should detect and what action fires when a class is confidently recognized.)*

**Hardware:** Local **AMD Radeon RX 9060 XT** (RDNA 4, 4 GB reported via WMI but card is 16 GB — WMI under-reports on modern cards).

**Training compute strategy:** AMD GPUs do not natively run CUDA, which the ML ecosystem targets first-class. AMD's ROCm stack re-uses the CUDA API surface in PyTorch, so `torch.cuda.is_available()` returns True even though the underlying device is an AMD GPU. Path chosen: **native-Windows PyTorch-ROCm** — AMD ships ROCm 7.2.1 PyTorch wheels for RDNA 4 (`gfx1200`) on Windows. Setup is a one-time install (driver check ≥ 26.2.2, dedicated venv, ROCm wheels); after that, training is local and fast. Full walkthrough: `SETUP.md`.

**Architecture:** YOLOv8 (Ultralytics) — start with `yolov8n` (nano, ~3M params, fastest). Define your classes in `configs/project.yaml`: one or more positive detection classes plus a `negative` catch-all class that suppresses false triggers on anything the model hasn't been taught to ignore. Phase 0 uses a MediaPipe Hand Landmarks demo for environment validation and intuition-building.

**Environment:**
- **Python:** 3.12 — do NOT use 3.13; MediaPipe has not yet shipped wheels for it
- **Virtualenvs (two, both gitignored):** This repo deliberately keeps two separate environments because MediaPipe's `protobuf`/`numpy` pins conflict with the PyTorch/Ultralytics stack, and MediaPipe is only needed for the Phase 0 demo.
  - **`.venv/`** — Phase 0/1 stack: `opencv-python==4.13.0.92`, `mediapipe==0.10.35` (pinned in `requirements.txt`). CPU only. Used by `scripts/landmark_demo.py`, `scripts/collect.py`, `scripts/browse.py`.
  - **`.venv-rocm/`** — Phase 3+ stack: PyTorch-ROCm + `ultralytics` (pinned in `requirements-rocm.txt`). GPU-accelerated via ROCm. Used for training and inference.
  - Invoke each by full path (e.g., `.venv-rocm\Scripts\python.exe scripts\train.py`) rather than activating per shell.
- **Model assets:** `models/` (gitignored). Download the MediaPipe hand landmarker model there before running Phase 0 (see Commands below).
- **OS / shell:** Windows 11, PowerShell. The Bash tool is available for POSIX scripts but most automation here uses PowerShell.
- **GPU:** AMD Radeon RX 9060 XT (RDNA 4, `gfx1200`). With the `.venv-rocm/` stack installed, `torch.cuda.is_available()` returns **True** from a normal Windows shell — ROCm intentionally exposes the CUDA API, so `device='cuda'` / `device=0` resolve to the AMD GPU and YOLO training code stays portable across NVIDIA and AMD. (WSL2 + ROCm 7.2 is the documented fallback if the native path misbehaves — see `SETUP.md`.)

**Project status:** *(Update this section as phases complete — track what's done, what's in flight, and what's next.)*

- [ ] Phase 0: Environment setup + MediaPipe webcam demo
- [ ] Phase 1: Data collection
- [ ] Phase 2: Annotation in Roboflow, export YOLO format
- [ ] Phase 3: Train YOLOv8 locally on AMD GPU via PyTorch-ROCm
- [ ] Phase 4: Inference pipeline + state machine
- [ ] Phase 5: Action layer
- [ ] Phase 6: Polish (optional)

## Detailed Phase Plan

Each phase is structured as: **Goal → Steps → Technologies → Focus / What to Teach → Deliverable**. When working on a phase, surface the "Focus" items as teaching moments — do not silently use a concept without explaining it the first time it appears.

### Phase 0 — Environment & MediaPipe Demo

- **Goal:** Validate the dev environment end-to-end and get the first "I'm doing computer vision" moment by running a pretrained hand-tracking model on the user's webcam.
- **Steps:**
  1. Create a Python 3.12 virtual environment: `py -3.12 -m venv .venv`
  2. Install dependencies: `.venv\Scripts\python.exe -m pip install -r requirements.txt`
  3. Download the hand landmarker model file into `models/` (see Commands below)
  4. Run `scripts/landmark_demo.py`. Wave around. Note where it fails (occlusion, low light, fast motion).
- **Technologies:** Python 3.12 (NOT 3.13 — no MediaPipe wheels), venv, OpenCV (`opencv-python`), MediaPipe Tasks API (`mp.tasks.*`)
- **Focus / What to Teach:**
  - `VideoCapture` capture loop pattern (read → process → display → repeat)
  - The BGR vs RGB color-order trap — OpenCV uses BGR, almost every model expects RGB
  - What "landmarks" are: pretrained 21-keypoint hand model from Google, output as normalized (x,y,z) per landmark
  - The modern ML inference 3-layer pattern: `BaseOptions(model_path)` → `<Task>Options(running_mode, ...)` → `<Task>.create_from_options()`. Common to PyTorch, ONNX Runtime, TensorRT, CoreML.
  - Why we mirror the webcam for natural interaction
  - Pretrained models as building blocks vs. training your own
  - ML library churn — APIs change between minor versions; learn to read the error and check the version before reaching for unrelated fixes
- **Deliverable:** Working `scripts/landmark_demo.py`, `requirements.txt`, environment confirmed.

### Phase 1 — Data Collection

- **Goal:** Build a custom dataset of ~150–250 images per class as a starting point, covering the diversity the model needs to generalize. Treat this as a first pass — after Phase 3 training, revisit with targeted collection on confused classes or culling of near-duplicates.
- **Steps:**
  1. Edit `configs/project.yaml` — set your class names. Include one negative/catch-all class that prevents false triggers.
  2. Run `scripts/collect.py`: opens webcam, press `1`/`2`/`3` to switch classes, `SPACE` to save, `B` to burst, `BACKSPACE` to undo, `q` to quit.
  3. Deliberately vary capture conditions:
     - **Lighting:** daylight, lamp-only, overhead, side-lit
     - **Distance:** close, arm's length, partially out of frame
     - **Angle:** straight on, tilted, rotated
     - **Background:** clean wall, cluttered desk, different rooms
     - **Clothing:** at least two different outfits — clothing edges change object silhouettes
     - **Person:** capture a second person too if possible — single-person datasets overfit to appearance
  4. Keep class counts roughly balanced (within ±10%). The HUD warns you when balance drifts.
  5. Run `scripts/browse.py` for mid-session QC — delete blurry or mislabeled shots before uploading.
- **Technologies:** OpenCV, Python stdlib (`pathlib`, `datetime`)
- **Focus / What to Teach:**
  - **Data distribution = model distribution.** The model can only learn what it sees. If you only film at your desk, "desk" becomes a feature of your class.
  - **Shortcut learning** — models latch onto the easiest discriminative signal (background, lighting, clothing) before learning the actual object. Diversity defeats this.
  - **Class imbalance** — if one class has 300 and another 100, the model learns to bias toward the majority class.
  - **Why a negative class matters** — without one, the model thinks every frame contains one of your target classes and misfires constantly.
- **Deliverable:** `data/raw/<class_name>/` folders with ~150–250 JPEGs each, balanced within ±10%.

### Phase 2 — Annotation

- **Goal:** Convert raw images into a labeled YOLO-format dataset with a proper train/val/test split.
- **Steps:**
  1. Create a free Roboflow account and a new Object Detection project.
  2. Upload all images from `data/raw/`.
  3. Draw a tight bounding box around the target object in each image and assign the correct class. (Roboflow keyboard shortcuts make this fast — invest 5 minutes learning them.)
  4. Apply preprocessing: auto-orient, resize to 640×640 (YOLO standard input size).
  5. Apply conservative augmentations: brightness ±15%, blur ≤2px, rotation ±10°, horizontal flip ON if your subject is symmetric. **Skip vertical flip** unless upside-down objects are realistic for your use case.
  6. Generate dataset with 70/20/10 train/val/test split.
  7. Export as "YOLOv8 PyTorch" format → download zip → extract to `data/dataset/`.
  8. Fix the `data.yaml` paths if Roboflow exports them as `../train/images` — change to relative paths from the repo root.
- **Technologies:** Roboflow (free tier, browser-based). Self-hosted alternatives: Label Studio, CVAT.
- **Focus / What to Teach:**
  - **YOLO label format:** one `.txt` per image, each line `class_id x_center y_center width height` — all coordinates normalized to [0,1] relative to image size, not pixels.
  - **Why fixed input size:** the model's first conv layer has fixed-size kernels; the architecture only accepts one input resolution.
  - **Train / Val / Test — what each is for:** Train = model learns from these. Val = used during training to catch overfitting. Test = held out entirely until the very end; the only honest measure of generalization.
  - **Data leakage:** if the same scene appears in train and val, your metrics lie. Near-duplicate burst frames can leak across splits.
  - **Augmentation as synthetic data multiplication** — but aggressive augmentation that creates unrealistic images hurts more than it helps.
- **Deliverable:** `data/dataset/` with `images/{train,val,test}/`, `labels/{train,val,test}/`, and `data.yaml`.

### Phase 3 — Training (locally on Windows via PyTorch-ROCm on AMD RX 9060 XT)

- **Goal:** Train a YOLO model that reaches mAP@0.5 ≥ 0.85 on the validation set. Understand the training process well enough to debug it when it underperforms.
- **Compute:** Local AMD Radeon RX 9060 XT (RDNA 4, `gfx1200`), trained **natively on Windows** with ROCm 7.2.1 and PyTorch-ROCm. ROCm exposes the CUDA API in PyTorch — code reads `device=0` even though the underlying device is AMD. This keeps YOLO training code portable across NVIDIA and AMD. WSL2 + ROCm 7.2 is the documented fallback (see `SETUP.md`).
- **Phase 3a — One-time environment setup:**
  1. Confirm AMD graphics driver ≥ 26.2.2.
  2. `py -3.12 -m venv .venv-rocm`
  3. `.venv-rocm\Scripts\python.exe -m pip install --no-cache-dir -r requirements-rocm.txt`
  4. Verify: `.venv-rocm\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` — must print `True AMD Radeon RX 9060 XT`.
- **Phase 3b — Training run:**
  1. `.venv-rocm\Scripts\python.exe scripts\train.py`
  2. Watch the training output: loss curves, mAP per epoch.
  3. After training, review `runs/detect/train/`: `results.png` (loss/mAP curves), `confusion_matrix.png`, `val_batch*_pred.jpg`.
  4. `best.pt` lands at `runs/detect/train/weights/best.pt` — this is the artifact Phase 4 loads.
  5. **Identify failure cases by visual inspection, not just metrics.** If two classes are being confused, that is a data problem — go back to Phase 1 and collect more discriminating examples.
- **Technologies:** PyTorch-ROCm (native Windows), ROCm 7.2.1, Ultralytics, AMD RX 9060 XT (`gfx1200`)
- **Focus / What to Teach:**
  - **Transfer learning** — `yolov8n.pt` is pretrained on COCO (80 everyday objects). Its early layers already learned edges, textures, and shapes that transfer to recognizing *anything*. We only adapt the detection head to our classes. This is why a few hundred images suffices instead of hundreds of thousands.
  - **Hyperparameters:** `epochs` (full passes), `batch` (images per gradient update — limited by VRAM), `imgsz` (input resolution), `patience` (early stop if val mAP stalls).
  - **YOLO loss components:** Box loss (coordinate error), Cls loss (class prediction error), DFL loss (distribution focal loss, refines box edges).
  - **Reading training curves:** Train↓ + Val↓ = healthy. Train↓ + Val↑ = overfitting. Both flat = underfitting or LR too low.
  - **Metrics:** IoU (box overlap), mAP@0.5 (standard benchmark), Precision vs. Recall trade-off, confusion matrix (which classes mix up).
  - **Model size:** start with `yolov8n`. Escalate to `yolov8s` only after data fixes fail — don't use a bigger model to paper over a data problem.
- **Deliverable:** `runs/detect/train/weights/best.pt` + reviewed metrics, val mAP ≥ 0.85.

### Phase 4 — Inference Pipeline

- **Goal:** Real-time webcam inference with stateful trigger logic so the system fires on *intentional* detections, not single-frame jitter.
- **Steps:**
  1. `detector/inference.py` — `ObjectDetector` wraps the trained checkpoint, `detect(frame)` returns `list[Detection]`. Stateless: one frame in, detections out.
  2. `detector/state_machine.py` — `DetectionStateMachine` maintains a rolling deque of the last N frames. Fires a `TriggerEvent` when a class wins ≥ `min_votes` of the window at or above `conf_threshold`. Enters cooldown after firing. All thresholds read from `configs/project.yaml`.
  3. `scripts/run.py` — webcam loop → detector → state machine → `on_trigger` callback.
  4. **First test:** wire `on_trigger` to `print(...)`. Verify the trigger logic feels right before adding real side effects.
- **Technologies:** Ultralytics inference API, OpenCV, Python `collections.deque`, `dataclasses`
- **Focus / What to Teach:**
  - **Confidence threshold trade-off:** lower = more recall, more false positives. Higher = fewer false positives, more misses. Tune empirically.
  - **NMS (Non-Maximum Suppression):** when the model emits overlapping boxes for the same object, NMS keeps the highest-confidence one. Built into Ultralytics `predict()`.
  - **Never trust a single frame.** Models jitter frame-to-frame. Temporal smoothing over a rolling window is the fix.
  - **Debouncing** — the same principle that stops a physical button press registering twice.
  - **Cooldown / hysteresis** — prevents re-triggering while the user holds a pose.
- **Deliverable:** `scripts/run.py` printing triggered class names in response to real objects in front of the camera.

### Phase 5 — Action Layer

- **Goal:** Wire a real action to each trigger event — opening a URL, playing audio, calling an API, etc.
- **Steps:**
  1. Decide what each class should do when triggered. Update `configs/actions.yaml`.
  2. For URL-based actions: `actions/youtube_action.py` already implements `open_video(url)` via `webbrowser.open()` (stdlib, no dependency needed).
  3. For API-based actions (e.g. Spotify playback): add a new file under `actions/`, load credentials from a `.env` file (gitignored), handle auth and error cases gracefully (log + skip rather than crash).
  4. `actions/dispatcher.py` reads `actions.yaml` and routes `class_name → action`. Add new `type:` branches here for new action types.
  5. Wire `dispatcher.fire(event.class_name)` into `scripts/run.py`'s `on_trigger`.
- **Technologies:** `webbrowser` (stdlib), `yaml`, optionally `python-dotenv` + a third-party API SDK
- **Focus / What to Teach:**
  - **Stdlib first** — `webbrowser.open` is built-in. No reason to pull a dependency for opening a URL.
  - **Config-driven behavior** — routing through `actions.yaml` means changing what a class does is a config edit, not a code change.
  - **Secret management** — API credentials go in `.env` (gitignored), never committed. For production: environment variables or a secret manager.
  - **OAuth 2.0** (if you add an API action) — the "open browser → user consents → exchange code for access token + refresh token" dance. Tokens expire; refresh tokens let you silently renew them.
- **Deliverable:** End-to-end pipeline: object in frame → action fires, with no console errors.

### Phase 6 — Polish (Optional but Recommended)

- **Goal:** Make the system feel like a real product and easy to debug.
- **Steps:**
  1. **On-screen HUD:** bounding box + class label + confidence already drawn in `scripts/run.py`. Extend as needed.
  2. **State indicator:** show "Tracking class_a: 8/15 frames" so the user sees the state machine's progress.
  3. **Cooldown timer:** countdown rendered while in cooldown.
  4. **Logging:** Python `logging` module with a `RotatingFileHandler` writing to `logs/detector.log` — every detection above threshold, every trigger event, every error.
  5. **Log analysis script:** `scripts/analyze_log.py` to plot trigger frequency, confidence distributions, false-positive candidates.
  6. **README + demo GIF** for the project.
- **Technologies:** OpenCV drawing primitives (`cv2.rectangle`, `cv2.putText`), Python `logging`, optional `matplotlib`
- **Focus / What to Teach:**
  - HUD design in OpenCV — drawing operations mutate the frame array in-place.
  - Why `logging` beats `print` — levels (DEBUG/INFO/WARN/ERROR), filtering, file persistence, structured output.
  - **Observability** — you cannot improve a system you cannot see. Logs are the cheapest observability you can build.
- **Deliverable:** A demo-able, debug-friendly system you'd be proud to show.

## Code Conventions

- Python 3.12
- Follow PEP 8; add `ruff` for linting when the project grows
- Keep training scripts, inference scripts, and data utilities in separate modules
- Store hyperparameters and class names in config files (YAML), not hardcoded in scripts
- Log all training runs — at minimum, record model config, dataset version, and key metrics per run

## Commands

All commands assume the current working directory is the repo root and invoke the venv's Python directly — no `Activate.ps1` needed per shell.

```powershell
# Create the Phase 0/1 CPU env (.venv: opencv + mediapipe)
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Download the MediaPipe hand landmarker model (Phase 0 only)
New-Item -ItemType Directory -Path models -Force | Out-Null
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile "models/hand_landmarker.task"

# Phase 0 — run the MediaPipe webcam demo
.venv\Scripts\python.exe scripts\landmark_demo.py

# Phase 1 — collect training images
.venv\Scripts\python.exe scripts\collect.py

# Phase 1 — browse and QC saved images
.venv\Scripts\python.exe scripts\browse.py
```

```powershell
# Create the Phase 3+ GPU env (.venv-rocm: PyTorch-ROCm + ultralytics)
# Requires Python 3.12 and AMD graphics driver >= 26.2.2. See SETUP.md.
py -3.12 -m venv .venv-rocm
.venv-rocm\Scripts\python.exe -m pip install --upgrade pip
.venv-rocm\Scripts\python.exe -m pip install --no-cache-dir -r requirements-rocm.txt

# Verify AMD GPU is visible to PyTorch (must print: True AMD Radeon RX 9060 XT)
.venv-rocm\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Phase 3 — train YOLO on the AMD GPU
.venv-rocm\Scripts\python.exe scripts\train.py

# Phase 4/5 — live webcam inference + actions
# (fill in real URLs in configs/actions.yaml first; press q to quit)
.venv-rocm\Scripts\python.exe scripts\run.py
```
