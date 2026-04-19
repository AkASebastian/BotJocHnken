import json
import sys
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from config import (
    ACTIONS,
    AUGMENTED_DIR,
    BATCH_SIZE,
    CACHE_DIR,
    CACHE_PREFIX,
    CORRECTIONS_DIR,
    CORRECTIONS_AUGMENTED_DIR,
    EPOCHS,
    IMG_HEIGHT,
    IMG_WIDTH,
    LEARNING_RATE,
    MODELS_DIR,
    RANDOM_SEED,
    TEST_SIZE,
    TRAINING_DIR,
)
from game import Game

MODEL_PATH = MODELS_DIR / "endless_runner_cnn.keras"
REPORT_PATH = MODELS_DIR / "training_report.json"
LABELS_PATH = MODELS_DIR / "labels.json"


def usage():
    print("Usage:")
    print("  python ai.py gather")
    print("  python ai.py dagger")
    print("  python ai.py train")
    print("  python ai.py train augmented")
    print("  python ai.py train corrections")
    print("  python ai.py train merged")
    print("  python ai.py train load")
    print("  python ai.py play")


def main():
    if len(sys.argv) < 2:
        usage()
        sys.exit(1)

    mode = sys.argv[1].lower()

    if mode == "gather":
        Game().gather_training_data()
        return

    if mode == "dagger":
        Game().dagger_collect(MODEL_PATH)
        return

    if mode == "train":
        train_on_data(dataset_mode=sys.argv[2].lower() if len(sys.argv) > 2 else "base")
        return

    if mode == "play":
        Game().play(MODEL_PATH)
        return

    usage()
    sys.exit(1)


def get_dataset_root(dataset_mode: str):
    if dataset_mode == "augmented":
        return AUGMENTED_DIR
    if dataset_mode == "corrections":
        return CORRECTIONS_DIR
    if dataset_mode == "corrections_augmented":
        return CORRECTIONS_AUGMENTED_DIR
    return TRAINING_DIR


def get_cache_paths(dataset_mode: str):
    suffix = dataset_mode.lower()
    x_path = CACHE_DIR / f"{CACHE_PREFIX}_{suffix}_x.npy"
    y_path = CACHE_DIR / f"{CACHE_PREFIX}_{suffix}_y.npy"
    return x_path, y_path


def load_data_from_root(dataset_root: Path):
    images = []
    labels = []

    for label_idx, action in enumerate(ACTIONS):
        class_dir = dataset_root / action
        class_dir.mkdir(parents=True, exist_ok=True)

        for image_path in sorted(class_dir.glob("*.png")):
            img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if img is None:
                continue

            img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            images.append(img)
            labels.append(label_idx)

    return images, labels


def load_data(dataset_mode: str = "base"):
    if dataset_mode == "load":
        x_path, y_path = get_cache_paths("base")
        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError("Cache missing. Run train once without 'load'.")
        return np.load(x_path), np.load(y_path)

    if dataset_mode == "merged":
        base_images, base_labels = load_data_from_root(TRAINING_DIR)
        corr_images, corr_labels = load_data_from_root(CORRECTIONS_DIR)

        images = base_images + corr_images
        labels = base_labels + corr_labels
    else:
        dataset_root = get_dataset_root(dataset_mode)
        if not dataset_root.exists():
            raise FileNotFoundError(f"Dataset folder missing: {dataset_root}")
        images, labels = load_data_from_root(dataset_root)

    if not images:
        raise RuntimeError(f"No images found for dataset_mode={dataset_mode}")

    x = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    x_path, y_path = get_cache_paths(dataset_mode)
    np.save(x_path, x)
    np.save(y_path, y)
    return x, y


def get_model():
    model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.AveragePooling2D(pool_size=(2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.AveragePooling2D(pool_size=(2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(len(ACTIONS), activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_on_data(dataset_mode: str = "base"):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    x, y = load_data(dataset_mode)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    classes = np.unique(y_train)
    weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
    )
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    print("class_weight:", class_weight)

    model = get_model()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            mode="max",
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    predictions = model.predict(x_test, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)

    per_class_counts = {
        action: int((y == idx).sum())
        for idx, action in enumerate(ACTIONS)
    }

    report = {
        "dataset_mode": dataset_mode,
        "image_shape": [IMG_HEIGHT, IMG_WIDTH, 3],
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "class_counts": per_class_counts,
        "epochs_ran": len(history.history["loss"]),
        "predicted_examples": [int(v) for v in predicted_labels[:20]],
    }

    LABELS_PATH.write_text(json.dumps(ACTIONS, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    model.save(MODEL_PATH)

    print(json.dumps(report, indent=2))
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
