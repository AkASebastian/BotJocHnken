from pathlib import Path

# =========================
# CHANGE HERE - GAME SETUP
# =========================
GAME_REGION = {
    "left": 729,
    "top": 179,
    "width": 456,
    "height": 816,
}

# Crop inside the captured game frame before resize.
# Keeps the lower-middle gameplay area and removes HUD/noise.
PREPROCESS_CROP = {
    "top": 140,
    "bottom": 816,
    "left": 0,
    "right": 456,
}

# ===========================
# CHANGE HERE - ACTION CLASSES
# ===========================
ACTIONS = ["left", "right", "up", "down","click", "noop"]
ACTION_TO_KEY = {
    "left": "left",
    "right": "right",
    "up": "up",
    "down": "down",
    "noop": None,
}

# For horizontal flip augmentation.
FLIP_LABEL_MAP = {
    "left": "right",
    "right": "left",
    "up": "up",
    "down": "down",
    "click": "click",
    "noop": "noop",
}

# =====================================
# CHANGE HERE - VISUAL OBJECT CHECKLIST
# =====================================
# These are not template-matched by the model.
# They are a coverage checklist for your dataset.
IMPORTANT_OBJECTS = [
    "bannerrosu",
    "omcameraman",
    "ompanou",
    "omtelefonfata",
    "omtelefonspate",
    "panoualbastru",
    "pilon",
    "StandAlbastru",
    "standumbrela",
    "WC",
    "bannerverde",
    "Gard",
    "masinarosiefata",
    "MasinaRosieSpate",
    "ombaxuri",
]

# ===================
# PATHS / DIRECTORIES
# ===================
ROOT = Path(__file__).resolve().parent
IMAGES_DIR = ROOT / "images"
TRAINING_DIR = IMAGES_DIR / "training"
AUGMENTED_DIR = IMAGES_DIR / "training_augmented"
CORRECTIONS_DIR = IMAGES_DIR / "corrections"
CORRECTIONS_AUGMENTED_DIR = IMAGES_DIR / "corrections_augmented"
MODELS_DIR = ROOT / "models"
CACHE_DIR = ROOT / "dataset_cache"
LOGS_DIR = ROOT / "logs"
EPISODES_DIR = LOGS_DIR / "episodes"

# ======================
# MODEL / DATA SETTINGS
# ======================
IMG_WIDTH = 96
IMG_HEIGHT = 96
NUM_CHANNELS = 3
TEST_SIZE = 0.20
RANDOM_SEED = 42
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 1e-3
CACHE_PREFIX = f"frames_{IMG_WIDTH}x{IMG_HEIGHT}"

# ========================
# DATA COLLECTION SETTINGS
# ========================
NOOP_SAMPLE_EVERY_N = 5
CAPTURE_FPS_LIMIT = 16
COUNTDOWN_SECONDS = 3
QUIT_KEYS = {"q", "esc"}
DAGGER_SAVE_EVERY_N_FRAMES = 1
DAGGER_OVERRIDE_WEIGHT = 2.0
BASE_SAMPLE_WEIGHT = 1.0
AUTO_SAMPLE_WEIGHT = 0.2

# ==============================
# LIVE INFERENCE / ACTION FILTER
# ==============================
CONFIDENCE_THRESHOLD = 0.65
LEFT_RIGHT_COOLDOWN_SEC = 0.16
UP_COOLDOWN_SEC = 0.65
DOWN_COOLDOWN_SEC = 0.49
CLICK_COOLDOWN_SEC = 0.25
NOOP_AFTER_OPPOSITE_SEC = 0.15

# ==================
# DATASET VALIDATION
# ==================
MIN_IMAGES_PER_CLASS_WARNING = 300
PREVIEW_WINDOW_NAME = "dataset_check"
LIVE_WINDOW_NAME = "live_bot"
