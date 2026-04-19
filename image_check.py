import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from config import (
    ACTIONS,
    AUGMENTED_DIR,
    CORRECTIONS_AUGMENTED_DIR,
    CORRECTIONS_DIR,
    IMG_HEIGHT,
    IMG_WIDTH,
    PREVIEW_WINDOW_NAME,
    TRAINING_DIR,
)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "endless_runner_cnn.keras"
KEY_TO_LABEL = {
    ord("a"): "left",
    ord("d"): "right",
    ord("w"): "up",
    ord("s"): "down",
    ord("c"): "click",
    ord("x"): "noop",
}


def dataset_root_from_args() -> Path:
    if len(sys.argv) > 1 and sys.argv[1].lower() == "augmented":
        return AUGMENTED_DIR
    if len(sys.argv) > 1 and sys.argv[1].lower() == "corrections":
        return CORRECTIONS_DIR
    if len(sys.argv) > 1 and sys.argv[1].lower() == "corrections_augmented":
        return CORRECTIONS_AUGMENTED_DIR
    return TRAINING_DIR


def preprocess(img):
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)


def move_to_label(image_path: Path, new_label: str):
    target_dir = image_path.parent.parent / new_label
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(image_path), str(target_dir / image_path.name))


def main():
    dataset_root = dataset_root_from_args()
    model = tf.keras.models.load_model(MODEL_PATH)

    for label in ACTIONS:
        class_dir = dataset_root / label
        class_dir.mkdir(parents=True, exist_ok=True)

        images = sorted(class_dir.glob("*.png"))
        for idx, image_path in enumerate(images, start=1):
            img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if img is None:
                continue

            probs = model.predict(preprocess(img), verbose=0)[0]
            pred_idx = int(np.argmax(probs))
            pred_label = ACTIONS[pred_idx]
            confidence = float(probs[pred_idx])

            canvas = img.copy()
            color = (0, 255, 0) if pred_label == label else (0, 0, 255)
            cv2.putText(canvas, f"actual: {label}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(canvas, f"pred: {pred_label} {confidence:.2f}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(canvas, f"{idx}/{len(images)}", (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(canvas, "y=keep n=delete a/d/w/s/c/x=relabel", (10, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            while True:
                cv2.imshow(PREVIEW_WINDOW_NAME, canvas)
                key = cv2.waitKey(30) & 0xFF

                if key == ord("y"):
                    break
                if key == ord("n"):
                    image_path.unlink(missing_ok=True)
                    break
                if key in KEY_TO_LABEL:
                    move_to_label(image_path, KEY_TO_LABEL[key])
                    break
                if key in (27, ord("q")):
                    cv2.destroyAllWindows()
                    return

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
