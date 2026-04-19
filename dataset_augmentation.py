import shutil
from pathlib import Path

import cv2

from config import (
    ACTIONS,
    AUGMENTED_DIR,
    CORRECTIONS_AUGMENTED_DIR,
    CORRECTIONS_DIR,
    FLIP_LABEL_MAP,
    TRAINING_DIR,
)


# Copies originals and adds mirrored variants.
# Left/right labels are swapped through FLIP_LABEL_MAP.
def ensure_clean_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def augment_from_to(src_root: Path, dst_root: Path):
    ensure_clean_dir(dst_root)

    for action in ACTIONS:
        (dst_root / action).mkdir(parents=True, exist_ok=True)

    total = 0
    for action in ACTIONS:
        total += len(list((src_root / action).glob("*.png")))

    done = 0
    for action in ACTIONS:
        src_dir = src_root / action
        dst_dir = dst_root / action

        for image_path in sorted(src_dir.glob("*.png")):
            img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if img is None:
                continue

            done += 1
            print(f"[{done}/{total}] {action} -> copy/flip")

            base_name = image_path.stem

            original_out = dst_dir / f"{base_name}_orig.png"
            cv2.imwrite(str(original_out), img)

            flipped = cv2.flip(img, 1)
            flipped_label = FLIP_LABEL_MAP[action]
            flipped_out = dst_root / flipped_label / f"{base_name}_flip.png"
            cv2.imwrite(str(flipped_out), flipped)


def augment_dataset():
    augment_from_to(TRAINING_DIR, AUGMENTED_DIR)
    augment_from_to(CORRECTIONS_DIR, CORRECTIONS_AUGMENTED_DIR)


if __name__ == "__main__":
    augment_dataset()
