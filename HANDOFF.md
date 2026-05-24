# HANDOFF

_Last updated: 2026-05-24_

## 1. Session goal

Merge a new annotated dataset with `other_hand` images pulled from the
`9-vicious-detector` project, then train and live-test a YOLOv8 detector for the
**yvl hand sign** on the local AMD GPU (PyTorch-ROCm). We completed the merge,
trained a model that scored near-perfect on held-out test data, wired up the
Phase 4 live inference pipeline — and discovered on live webcam that the model
**misclassifies the real sign as `other_hand`**. Root cause diagnosed (see §4).
Session ended here to write this handoff before the user travels.

## 2. Current state of the code

Tracked files (in git):
- `CLAUDE.md` — project guide / teaching instructions (unchanged)
- `README.md`, `SETUP.md` — readme + environment walkthrough (unchanged)
- `.gitignore` — **MODIFIED**: added `data/upload_bundle/`; fixed an inline-comment bug that was leaking the bundle into the diff (gitignore has no inline comments)
- `requirements.txt` — **MODIFIED**: added `pyyaml==6.0.3` (collect.py/browse.py import yaml but it was never pinned)
- `requirements-rocm.txt` — Phase 3+ GPU deps: ROCm 7.2.1 wheels + torch + ultralytics (unchanged)
- `configs/project.yaml` — **MODIFIED**: `classes` and `trigger_classes` corrected to the names the model actually emits → `yvl-sign`, `other_hand`
- `configs/actions.yaml` — **MODIFIED (by user)**: key renamed `hand_yvl` → `yvl_sign` and real YouTube URL set. ⚠️ key is `yvl_sign` (underscore) but model emits `yvl-sign` (hyphen) — see §7
- `actions/__init__.py`, `actions/dispatcher.py`, `actions/youtube_action.py` — action layer; dispatcher no-ops gracefully on unmapped classes (unchanged)
- `detector/__init__.py` — package marker
- `detector/inference.py` — `ObjectDetector`, stateless; reads class names straight from the checkpoint, so it's class-agnostic (unchanged)
- `detector/state_machine.py` — `DetectionStateMachine`: vote-window + cooldown; fires only if winner ∈ `trigger_classes` (unchanged)
- `scripts/landmark_demo.py`, `scripts/collect.py`, `scripts/browse.py` — Phase 0/1 tools (unchanged)
- `scripts/train.py` — **MODIFIED**: now uses absolute `DATA` and absolute `project=`/`name=` so outputs land in THIS repo (see §4 runs_dir bug)
- `scripts/run.py` — Phase 4/5 live loop: webcam → detector → state machine → dispatcher (unchanged)
- `scripts/build_other_hand_bundle.py` — **NEW this session**: filters an un-augmented YOLOv8 export down to `other_hand`-only image/label pairs, rewrites class id → 0, writes a single-class upload bundle for Roboflow

On disk but gitignored (not in git):
- `data/dataset/` — Roboflow export of the merged dataset. train 570 / valid 54 / test 28. `data.yaml` classes: `['other_hand'(0), 'yvl-sign'(1)]`. **Edited** to use an absolute `path:` (Roboflow's `../train/images` was broken). Instance balance is fine: other_hand 305 vs yvl-sign 347 total.
- `data/upload_bundle/` — 139 `other_hand` image/label pairs (already merged into the dataset above; do NOT re-merge)
- `runs/detect/train/` — the training run. **`weights/best.pt` is the live model.**
- `.venv/`, `.venv-rocm/` — the two virtualenvs (see §8)
- `yolov8n.pt`, `yolo26n.pt` — cached checkpoints in repo root

Outside the repo:
- `D:\coding_files\nine-export-noaug\` — the no-augmentation YOLOv8 export of `nine-vicious-detector` that `build_other_hand_bundle.py` consumed. Still present.

## 3. Files actively being edited

None mid-edit. All changes are complete and saved. **Nothing has been committed**
yet beyond the initial commit `e9bbaf1` — the working tree holds 5 modified files
+ 1 new script, ready to commit when the user wants.

## 4. What we tried and what failed

- **`pyyaml` missing** → `ModuleNotFoundError: No module named 'yaml'` when running the bundle script (and would have broken `collect.py`). Cause: imported by code but never in `requirements.txt`/`.venv`. Fixed: installed + pinned `pyyaml==6.0.3`.
- **Broken dataset paths** → Roboflow exported `train: ../train/images`, which from `data/dataset/` resolves to the non-existent `data/train/images`. Training would die immediately. Fixed: added absolute `path:` to `data/dataset/data.yaml`.
- **Ultralytics global `runs_dir` leak** → first training run wrote to `D:\...\9-vicious-detector\runs\detect\train-2`, NOT this repo. Cause: Ultralytics stores a machine-wide `runs_dir` in `AppData\Roaming\Ultralytics\settings.json`, set when 9-vicious was trained first. Fixed: `train.py` now passes an absolute `project=`. ⚠️ Still bites ad-hoc `model.val/predict` calls unless they ALSO pass an absolute `project=` (a test-eval leaked to a nested folder there and had to be cleaned up).
- **First training run** aborted on purpose (wrong save_dir) — killed mid-warmup, restarted clean.
- **`.gitignore` inline comment** → `data/upload_bundle/   # comment` silently did nothing (gitignore has no inline comments), leaking 139 images into the diff. Fixed: comment moved to its own line.
- **LIVE FAILURE (the open problem):** on webcam, the trained model labels the real yvl sign as **`other_hand`** (HUD: "Tracking other_hand"). First hypothesis was class imbalance → **DISPROVEN** (balance is fine, yvl-sign even has more instances). Second hypothesis: **asymmetric class diversity** — `other_hand` built from 139 varied images so it generalizes broadly; `yvl-sign` collected in one session so it's overfit. Live signs that differ slightly get absorbed by the broad `other_hand` region. Threshold tuning / more augmentation won't fix this (model already trains with HSV/scale/flip/mosaic, and emits a confident other_hand box, not a weak yvl-sign one).
- **NEW LEADING HYPOTHESIS (raised at end of session, not yet verified — this is the plan to try next):** the merged `other_hand` set likely contains frames where the hand is actually making the yvl sign — **negative-class contamination.** Those are yvl signs *labeled* `other_hand`, which directly trains the model "yvl sign = other_hand" via contradictory labels. This explains the confident-other_hand failure more directly than diversity alone (and passes metrics because the test split shares the same contradiction). The `other_hand` images came from `9-vicious-detector`, where `other_hand` meant "any pose that isn't sign_nine/sign_ysl" — so a yvl-like pose collected there would have been tagged `other_hand`. User is going to audit + clean these and retrain (see §6).

## 5. What worked

- **ROCm setup is solid.** `.venv-rocm` installed cleanly; `torch.cuda.is_available()` = True, device = `AMD Radeon RX 9060 XT` (16 GB). Training ran ~15 min, early-stopped at epoch 86.
- **`build_other_hand_bundle.py`** correctly filtered 139 other_hand-only pairs (skipped 281 sign_* frames), all rewritten to class 0.
- **Metrics on held-out test:** mAP@0.5 = 0.995, recall = 1.0, ZERO yvl-sign↔other_hand confusion. (Caveat: test set shares the dataset's narrow distribution — it never probed the live gap.)
- **Offline pipeline verification PASSED** before the live test: fed real test images through detector→state-machine; yvl-sign fired, other_hand was suppressed. So the trigger/state-machine logic is correct — the gap is purely the model's live recognition.

## 6. Next steps (in order)

1. **Audit `other_hand` for yvl-sign contamination (DO THIS FIRST — the leading fix).** In the Roboflow `yvl-sign` project, filter the gallery by class = `other_hand` and review the 139 merged frames. Where a frame is actually the yvl sign: **relabel it to `yvl-sign`** (preferred — removes the contradiction AND adds a diverse real positive); only delete if the pose is ambiguous. NOTE: edit in Roboflow, not `data/upload_bundle/` — the local bundle is just staging; Roboflow is what *Generate* pulls from.
2. **Regenerate + re-export:** in Roboflow, generate a new version (640×640, conservative aug, 70/20/10), export "YOLOv8 PyTorch" → `data/dataset/`. Re-fix `data.yaml` to an absolute `path:`. Do NOT re-merge the other_hand bundle — it's already in the project.
3. **Retrain:** `.venv-rocm\Scripts\python.exe scripts\train.py` (fast; outputs to `runs/detect/train…` in this repo).
4. **Re-test live:** `.venv-rocm\Scripts\python.exe scripts\run.py`. If it now fires on the sign, the contamination was the cause.
5. **If still misfiring → diversity is the remaining gap:** then collect more `yvl-sign` via `.venv\Scripts\python.exe scripts\collect.py` (press `1`, ~100–150 frames varying lighting/background/distance/angle in the live-use conditions), re-annotate, regenerate, retrain.
6. **Once live works → Phase 5:** fix the `actions.yaml` key (see §7), then verify the YouTube action fires.

## 7. Open questions for the user

- **`actions.yaml` key mismatch.** It currently reads `yvl_sign` (underscore), but the model and `project.yaml` use `yvl-sign` (hyphen). For Phase 5 to fire, either rename the key to `yvl-sign`, OR rename the class to `yvl_sign` everywhere (which means renaming in Roboflow and re-exporting). Recommend just using `yvl-sign` to match the trained model. (Left as-is — your edit.)
- Confirm the live-test environment (room/lighting) so collection in step 1 targets it directly.

## 8. Environment notes

- **OS/shell:** Windows 11, PowerShell. Bash tool is git-bash.
- **Python:** 3.12.10 (do NOT use 3.13).
- **`.venv/`** (Phase 0/1, CPU): opencv-python 4.13.0.92, mediapipe 0.10.35, pyyaml 6.0.3.
- **`.venv-rocm/`** (Phase 3+, GPU): torch 2.9.1+rocm7.2.1, torchvision 0.24.1+rocm7.2.1, torchaudio 2.9.1+rocm7.2.1, ultralytics 8.4.53, ROCm 7.2.1 SDK wheels. `torch.cuda.is_available()` = True.
- **GPU/driver:** AMD Radeon RX 9060 XT (gfx1200, 16 GB). Driver `32.0.31007.5012` (May 2026) ≥ Adrenalin 26.2.2 ✓.
- **⚠️ Ultralytics global setting:** `runs_dir` in `AppData\Roaming\Ultralytics\settings.json` points at `D:\coding_files\computer-vision-projects\9-vicious-detector\runs`. Always pass an absolute `project=` in any Ultralytics call from this repo (`train.py` already does).
- **Key artifacts:** model = `runs/detect/train/weights/best.pt`; dataset = `data/dataset/` (classes `other_hand`=0, `yvl-sign`=1); other_hand bundle source export = `D:\coding_files\nine-export-noaug\` (outside repo).
- **No training in progress.** Nothing running in the background.
