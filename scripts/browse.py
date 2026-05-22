"""
Phase 1 QC — image browser.

Lets you flip through every saved image in data/raw/ to spot blurry shots,
mislabeled classes, or overrepresented backgrounds before uploading to Roboflow.

Keybindings:
  LEFT / RIGHT   previous / next image
  d              delete current image (with confirmation prompt in terminal)
  q              quit

Run with the CPU venv:
  .venv\\Scripts\\python.exe scripts\\browse.py
"""

from __future__ import annotations

from pathlib import Path

import cv2

DATA_ROOT = Path("data/raw")


def load_all_images(data_root: Path) -> list[Path]:
    paths = sorted(data_root.rglob("*.jpg"))
    return paths


def main() -> None:
    images = load_all_images(DATA_ROOT)
    if not images:
        print(f"No images found under {DATA_ROOT.resolve()}. Run collect.py first.")
        return

    idx = 0
    print(f"Found {len(images)} images. LEFT/RIGHT to navigate, D to delete, Q to quit.")

    while True:
        path = images[idx]
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"Could not read {path} — skipping.")
            images.pop(idx)
            if not images:
                break
            idx = min(idx, len(images) - 1)
            continue

        label = f"[{idx + 1}/{len(images)}]  {path.parent.name} / {path.name}"
        cv2.putText(frame, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Browse (LEFT/RIGHT/D/Q)", frame)

        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        elif key == 81 or key == ord("a"):  # LEFT arrow or 'a'
            idx = max(0, idx - 1)
        elif key == 83 or key == ord("d") and False:  # RIGHT arrow
            idx = min(len(images) - 1, idx + 1)
        elif key == ord("d"):
            confirm = input(f"Delete {path}? [y/N] ").strip().lower()
            if confirm == "y":
                path.unlink()
                print(f"Deleted {path}")
                images.pop(idx)
                if not images:
                    break
                idx = min(idx, len(images) - 1)
        elif key == 83:  # RIGHT arrow (re-check after 'd' branch)
            idx = min(len(images) - 1, idx + 1)

    cv2.destroyAllWindows()
    print(f"Done. {len(images)} images remaining.")


if __name__ == "__main__":
    main()
