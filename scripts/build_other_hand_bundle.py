"""
Path A merge helper — assemble a Roboflow upload bundle of ONLY `other_hand`.

Takes an *un-augmented* YOLOv8 export of the nine-vicious-detector dataset and
produces a minimal, single-class YOLOv8 dataset containing just the frames whose
annotations are exclusively `other_hand`. That bundle is what you drag into the
yvl Roboflow project to merge the negative class in.

Why single-class with id 0:
  Roboflow merges by class *name*, not id. We ship a data.yaml that says id 0 ==
  other_hand; when uploaded into the yvl project (which already has an
  `other_hand` class) the two fuse by name and no manual id remap is needed.

Why "exclusively other_hand":
  The source export also contains sign_nine / sign_ysl, which the yvl project has
  no classes for. A frame is kept only if EVERY box in its label is other_hand —
  so stray sign_* boxes never leak in and spawn unwanted classes.

Run with the CPU venv:
  .venv\\Scripts\\python.exe scripts\\build_other_hand_bundle.py --src <export_dir>
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
_SPLITS = ("train", "valid", "val", "test")  # Roboflow uses "valid"; accept "val" too


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def other_hand_id(src: Path, class_name: str) -> int:
    """Resolve the integer id of `class_name` from the export's data.yaml."""
    data_yaml = src / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"No data.yaml at {data_yaml} — is --src the export root?")
    names = yaml.safe_load(data_yaml.read_text(encoding="utf-8")).get("names", [])
    if class_name not in names:
        raise SystemExit(f"Class {class_name!r} not in export names {names}")
    return names.index(class_name)


def is_pure(label_path: Path, keep_id: int) -> bool:
    """True if the label has boxes and every one of them is class `keep_id`."""
    lines = [ln for ln in label_path.read_text().splitlines() if ln.strip()]
    return bool(lines) and all(ln.split()[0] == str(keep_id) for ln in lines)


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src", required=True, type=Path,
        help="root of the no-augmentation YOLOv8 export (contains data.yaml)",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data/upload_bundle"),
        help="output bundle dir (default: data/upload_bundle)",
    )
    parser.add_argument("--class-name", default="other_hand")
    args = parser.parse_args()

    keep_id = other_hand_id(args.src, args.class_name)

    out_img = args.out / "train" / "images"
    out_lbl = args.out / "train" / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    kept = skipped = missing = 0
    for split in _SPLITS:
        labels_dir = args.src / split / "labels"
        images_dir = args.src / split / "images"
        if not labels_dir.exists():
            continue
        for label_path in labels_dir.glob("*.txt"):
            if not is_pure(label_path, keep_id):
                skipped += 1
                continue
            image_path = find_image(images_dir, label_path.stem)
            if image_path is None:
                missing += 1
                continue
            # Rewrite every box's class id to 0 (single-class bundle), copy pair.
            rewritten = [
                " ".join(["0", *ln.split()[1:]])
                for ln in label_path.read_text().splitlines()
                if ln.strip()
            ]
            (out_lbl / label_path.name).write_text("\n".join(rewritten) + "\n")
            shutil.copy2(image_path, out_img / image_path.name)
            kept += 1

    (args.out / "data.yaml").write_text(
        "train: train/images\nval: train/images\n\nnc: 1\nnames: ['other_hand']\n"
    )

    print(f"kept    {kept:>4} other_hand-only pairs")
    print(f"skipped {skipped:>4} labels (contained a non-other_hand box, or empty)")
    if missing:
        print(f"WARNING {missing:>4} labels had no matching image — check the export")
    print(f"\nbundle ready: {args.out.resolve()}")
    print("Next: drag this folder into the yvl Roboflow project (Upload).")


if __name__ == "__main__":
    main()
