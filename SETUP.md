# Environment Setup

This project uses **two separate virtual environments** to avoid dependency conflicts between MediaPipe (strict `protobuf`/`numpy` pins) and the PyTorch/Ultralytics training stack.

| Venv | Purpose | Used by |
|---|---|---|
| `.venv/` | Phase 0/1: opencv + mediapipe, CPU only | `landmark_demo.py`, `collect.py`, `browse.py` |
| `.venv-rocm/` | Phase 3+: PyTorch-ROCm + ultralytics, GPU | `train.py`, `run.py` |

Neither is committed to git. Both are listed in `.gitignore`.

---

## Prerequisites

- **Python 3.12** (`py -3.12 --version` should print `3.12.x`).
  - Do NOT use 3.13 — MediaPipe has not shipped wheels for it.
  - Download from https://www.python.org/downloads/
- **AMD graphics driver ≥ 26.2.2** (for `.venv-rocm` only).
  - Check: open AMD Software → gear icon → System → Software. The "Radeon Software Version" must be 26.2.2 or higher.
  - Download: AMD Adrenalin Edition driver from amd.com/en/support.
- All commands below assume PowerShell from the repo root.

---

## Create `.venv` (Phase 0/1 — CPU stack)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify:
```powershell
.venv\Scripts\python.exe -c "import cv2, mediapipe; print('OK', cv2.__version__)"
```

Expected output: `OK 4.13.0.92`

---

## Create `.venv-rocm` (Phase 3+ — GPU training/inference stack)

This installs AMD's ROCm 7.2.1 SDK + PyTorch-ROCm wheels from `repo.radeon.com`.
The download is large (~5–8 GB). Run on a fast connection. The `--no-cache-dir`
flag is important — these wheels are large and pip's cache can cause partial
installs on low-disk machines.

```powershell
py -3.12 -m venv .venv-rocm
.venv-rocm\Scripts\python.exe -m pip install --upgrade pip
.venv-rocm\Scripts\python.exe -m pip install --no-cache-dir -r requirements-rocm.txt
```

Verify GPU detection (this is the go/no-go gate — must print `True` and your GPU name):
```powershell
.venv-rocm\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected output: `True AMD Radeon RX 9060 XT` (or your specific card name).

If it prints `False`:
1. Driver version is the most common cause — re-check it is ≥ 26.2.2.
2. Reboot after a driver update; ROCm will not see the GPU until the kernel driver reloads.
3. Confirm you ran the install into `.venv-rocm`, not `.venv`.

---

## Invoking scripts

Always invoke by full path to the venv's python — no activation needed:

```powershell
# Phase 0/1 scripts (CPU venv)
.venv\Scripts\python.exe scripts\landmark_demo.py
.venv\Scripts\python.exe scripts\collect.py
.venv\Scripts\python.exe scripts\browse.py

# Phase 3+ scripts (GPU venv)
.venv-rocm\Scripts\python.exe scripts\train.py
.venv-rocm\Scripts\python.exe scripts\run.py
```

---

## Download the MediaPipe hand landmarker model (Phase 0 only)

```powershell
New-Item -ItemType Directory -Path models -Force | Out-Null
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" `
  -OutFile "models/hand_landmarker.task"
```

The file is ~7.8 MB and is gitignored (re-downloadable at any time).

---

## WSL2 fallback (if native Windows ROCm does not work)

AMD's native-Windows ROCm support for RDNA 4 (`gfx1200`) is relatively new (ROCm 7.2.1,
released 2026). If the Windows path fails, the proven fallback is WSL2 + ROCm 7.2:

1. Enable WSL2: `wsl --install` in an admin PowerShell, then reboot.
2. Install Ubuntu 22.04 from the Microsoft Store.
3. Inside WSL2, install ROCm 7.2 using AMD's Linux instructions (amd.com/en/developer/resources/rocm-hub.html).
4. Create the venv inside WSL2 and run training there.
   Training artifacts land in the WSL2 filesystem and are accessible from Windows
   at `\\wsl$\Ubuntu\home\<user>\...`.

The native-Windows path is preferred because it avoids WSL2 overhead and filesystem
translation, but the WSL2 path is fully functional.
