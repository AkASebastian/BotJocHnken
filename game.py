import ctypes
import json
import time
from collections import defaultdict
from pathlib import Path
from collections import defaultdict, deque

import cv2
import keyboard
import mss
import numpy as np
import pyautogui
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.0
import tensorflow as tf

from config import (
    ACTIONS,
    ACTION_TO_KEY,
    CAPTURE_FPS_LIMIT,
    CLICK_COOLDOWN_SEC,
    CONFIDENCE_THRESHOLD,
    CORRECTIONS_DIR,
    COUNTDOWN_SECONDS,
    DOWN_COOLDOWN_SEC,
    EPISODES_DIR,
    GAME_REGION,
    IMG_HEIGHT,
    IMG_WIDTH,
    LEFT_RIGHT_COOLDOWN_SEC,
    LIVE_WINDOW_NAME,
    NOOP_AFTER_OPPOSITE_SEC,
    NOOP_SAMPLE_EVERY_N,
    PREPROCESS_CROP,
    QUIT_KEYS,
    TRAINING_DIR,
    UP_COOLDOWN_SEC,
)


class Game:
    def __init__(self):
        self.pred_history = deque(maxlen=3)
        self.score_history = deque(maxlen=3)
        self.actions = ACTIONS
        self.model = None
        self.frame_interval = 1.0 / CAPTURE_FPS_LIMIT
        self.last_capture_ts = 0.0
        self.last_action = "noop"
        self.last_action_ts = defaultdict(float)
        self.frame_id = {a: self._count_existing(a) for a in self.actions}
        self.correction_frame_id = {a: self._count_existing_in_dir(CORRECTIONS_DIR, a) for a in self.actions}
        self.noop_counter = 0
        self.episode_log_id = 0

    def _count_existing(self, action: str) -> int:
        action_dir = TRAINING_DIR / action
        action_dir.mkdir(parents=True, exist_ok=True)
        return len(list(action_dir.glob("*.png")))

    def _count_existing_in_dir(self, root_dir: Path, action: str) -> int:
        action_dir = root_dir / action
        action_dir.mkdir(parents=True, exist_ok=True)
        return len(list(action_dir.glob("*.png")))

    def start_countdown(self):
        for value in range(COUNTDOWN_SECONDS, 0, -1):
            print(value)
            time.sleep(1)
        print("start")

    def smooth_prediction(self, action: str, score: float) -> tuple[str, float]:
        self.pred_history.append(action)
        self.score_history.append(score)

        if len(self.pred_history) < 3:
            return "noop", score

        votes = {a: self.pred_history.count(a) for a in self.actions}
        for a in self.pred_history:
            votes[a] = votes.get(a, 0) + 1

        best_action = max(votes, key=votes.get)
        avg_score = sum(self.score_history) / len(self.score_history)

        if votes[best_action] >= 2:
            return best_action, avg_score

        return "noop", avg_score

    def _next_episode_log_path(self) -> Path:
        self.episode_log_id += 1
        return EPISODES_DIR / f"{self.episode_log_id:06d}.json"

    def _read_score(self, frame: np.ndarray) -> int | None:
        # Score extraction is game-specific; keep as log-only hook.
        _ = frame
        return None

    def _is_dead(self, frame: np.ndarray) -> bool:
        # Death detection is game-specific; keep as log-only hook.
        _ = frame
        return False

    def log_episode_step(
        self,
        pred_action: str,
        override: str | None,
        score_before: int | None,
        score_after: int | None,
        dead: bool,
    ):
        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
            "pred_action": pred_action,
            "override": override,
            "score_before": score_before,
            "score_after": score_after,
            "dead": dead,
        }
        out_path = self._next_episode_log_path()
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def should_quit(self) -> bool:
        return any(keyboard.is_pressed(key) for key in QUIT_KEYS)

    def limit_fps(self):
        now = time.time()
        elapsed = now - self.last_capture_ts
        if elapsed < self.frame_interval:
            time.sleep(self.frame_interval - elapsed)
        self.last_capture_ts = time.time()

    def capture_raw_frame(self) -> np.ndarray:
        with mss.mss() as sct:
            img = np.array(sct.grab(GAME_REGION))
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    def crop_frame(self, frame: np.ndarray) -> np.ndarray:
        top = PREPROCESS_CROP["top"]
        bottom = PREPROCESS_CROP["bottom"]
        left = PREPROCESS_CROP["left"]
        right = PREPROCESS_CROP["right"]
        return frame[top:bottom, left:right]

    def preprocess_frame(self, frame: np.ndarray, normalize: bool = True) -> np.ndarray:
        cropped = self.crop_frame(frame)
        resized = cv2.resize(cropped, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        data = rgb.astype(np.float32)
        if normalize:
            data /= 255.0
        return data

    def preview_frame(self, frame: np.ndarray, action: str, score: float | None = None):
        canvas = frame.copy()
        label = action if score is None else f"{action} {score:.2f}"
        cv2.putText(canvas, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow(LIVE_WINDOW_NAME, canvas)
        cv2.waitKey(1)

    def is_left_mouse_pressed(self) -> bool:
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x01) & 0x8000)

    def listen(self) -> str:
        if self.is_left_mouse_pressed():
            return "click"
        if keyboard.is_pressed("left"):
            return "left"
        if keyboard.is_pressed("right"):
            return "right"
        if keyboard.is_pressed("up"):
            return "up"
        if keyboard.is_pressed("down"):
            return "down"
        return "noop"

    def get_human_override(self) -> str | None:
        if self.is_left_mouse_pressed():
            return "click"
        if keyboard.is_pressed("left"):
            return "left"
        if keyboard.is_pressed("right"):
            return "right"
        if keyboard.is_pressed("up"):
            return "up"
        if keyboard.is_pressed("down"):
            return "down"
        return None

    def should_save_action(self, action: str) -> bool:
        if action != "noop":
            return True
        self.noop_counter += 1
        if self.noop_counter >= NOOP_SAMPLE_EVERY_N:
            self.noop_counter = 0
            return True
        return False

    def save_labeled_frame(self, action: str, raw_frame: np.ndarray):
        if not self.should_save_action(action):
            return

        cropped = self.crop_frame(raw_frame)
        action_dir = TRAINING_DIR / action
        action_dir.mkdir(parents=True, exist_ok=True)

        self.frame_id[action] += 1
        out_path = action_dir / f"{self.frame_id[action]:06d}.png"
        cv2.imwrite(str(out_path), cropped)

    def save_correction_frame(self, action: str, raw_frame: np.ndarray):
        cropped = self.crop_frame(raw_frame)
        action_dir = CORRECTIONS_DIR / action
        action_dir.mkdir(parents=True, exist_ok=True)

        self.correction_frame_id[action] += 1
        out_path = action_dir / f"{self.correction_frame_id[action]:06d}.png"
        cv2.imwrite(str(out_path), cropped)

    def gather_training_data(self):
        self.start_countdown()
        print("gather mode")

        while True:
            if self.should_quit():
                break

            self.limit_fps()
            frame = self.capture_raw_frame()
            action = self.listen()
            self.save_labeled_frame(action, frame)
            self.preview_frame(self.crop_frame(frame), action)

        cv2.destroyAllWindows()

    def load_model(self, model_path: str | Path):
        self.model = tf.keras.models.load_model(model_path)
        return self.model

    def get_prediction(self, frame: np.ndarray):
        x = self.preprocess_frame(frame, normalize=True)
        x = np.expand_dims(x, axis=0)
        probs = self.model.predict(x, verbose=0)[0]
        action_idx = int(np.argmax(probs))
        return self.actions[action_idx], float(probs[action_idx]), probs

    def _is_opposite_direction(self, action: str) -> bool:
        return (
            (self.last_action == "left" and action == "right")
            or (self.last_action == "right" and action == "left")
        )

    def validate_action(self, action: str, score: float) -> str:
        now = time.time()

        if score < CONFIDENCE_THRESHOLD:
            return "noop"

        if action == "noop":
            return "noop"

        if action in {"left", "right"}:
            if self._is_opposite_direction(action):
                if now - self.last_action_ts[self.last_action] < NOOP_AFTER_OPPOSITE_SEC:
                    return "noop"
            if now - self.last_action_ts[action] < LEFT_RIGHT_COOLDOWN_SEC:
                return "noop"

        if action == "up" and now - self.last_action_ts[action] < UP_COOLDOWN_SEC:
            return "noop"

        if action == "down" and now - self.last_action_ts[action] < DOWN_COOLDOWN_SEC:
            return "noop"

        if action == "click" and now - self.last_action_ts[action] < CLICK_COOLDOWN_SEC:
            return "noop"

        return action

    def take_action(self, action: str):
        if action == "click":
            x = GAME_REGION["left"] + GAME_REGION["width"] // 2
            y = GAME_REGION["top"] + GAME_REGION["height"] // 2
            pyautogui.click(x=x, y=y, button="left")
            self.last_action = action
            self.last_action_ts[action] = time.time()
            return

        key = ACTION_TO_KEY[action]
        if key is None:
            return

        pyautogui.press(key)
        self.last_action = action
        self.last_action_ts[action] = time.time()

    def play(self, model_path: str | Path):
        self.start_countdown()
        self.load_model(model_path)
        print("play mode")

        while True:
            if self.should_quit():
                break

            self.limit_fps()
            frame = self.capture_raw_frame()
            action, score, _ = self.get_prediction(frame)
            action, score = self.smooth_prediction(action, score)
            action = self.validate_action(action, score)
            self.take_action(action)
            self.preview_frame(self.crop_frame(frame), action, score)

        cv2.destroyAllWindows()

    def dagger_collect(self, model_path: str | Path):
        EPISODES_DIR.mkdir(parents=True, exist_ok=True)
        self.episode_log_id = len(list(EPISODES_DIR.glob("*.json")))
        self.start_countdown()
        self.load_model(model_path)
        print("dagger mode")

        while True:
            if self.should_quit():
                break

            self.limit_fps()
            frame = self.capture_raw_frame()
            score_before = self._read_score(frame)

            pred_action, score, _ = self.get_prediction(frame)
            pred_action = self.validate_action(pred_action, score)

            override = self.get_human_override()

            if override is not None:
                self.take_action(override)
                self.save_correction_frame(override, frame)
                shown_action = f"override:{override}"
            else:
                self.take_action(pred_action)
                shown_action = pred_action

            score_after = self._read_score(frame)
            dead = self._is_dead(frame)
            self.log_episode_step(pred_action, override, score_before, score_after, dead)

            self.preview_frame(self.crop_frame(frame), shown_action, score)

        cv2.destroyAllWindows()