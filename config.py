"""
config.py — Central configuration for the Face Recognition System.

All tuneable constants live here. Override via environment variables
where indicated.
"""

import os

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))

DATABASE_PATH: str = os.path.join(BASE_DIR, "data", "face_recognition.db")
MODEL_PATH: str = os.path.join(BASE_DIR, "data", "models", "trained_model.yml")
DATASET_PATH: str = os.path.join(BASE_DIR, "data", "dataset")
HAARCASCADE_PATH: str = os.path.join(
    BASE_DIR, "data", "haarcascades", "haarcascade_frontalface_default.xml"
)
LOG_PATH: str = os.path.join(BASE_DIR, "logs", "app.log")

# ──────────────────────────────────────────────
# Camera
# ──────────────────────────────────────────────
CAMERA_INDEX: int = int(os.environ.get("CAMERA_INDEX", "0"))
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480
FRAME_SKIP: int = int(os.environ.get("FRAME_SKIP", "2"))

# ──────────────────────────────────────────────
# Recognition
# ──────────────────────────────────────────────
RECOGNITION_THRESHOLD: float = float(
    os.environ.get("RECOGNITION_THRESHOLD", "70.0")
)
LBPH_RADIUS: int = 1
LBPH_NEIGHBORS: int = 8
LBPH_GRID_X: int = 8
LBPH_GRID_Y: int = 8

# ──────────────────────────────────────────────
# Training / Registration
# ──────────────────────────────────────────────
MAX_TRAINING_IMAGES: int = int(
    os.environ.get("MAX_TRAINING_IMAGES", "100")
)
FACE_IMAGE_SIZE: tuple[int, int] = (200, 200)

# ──────────────────────────────────────────────
# Attendance
# ──────────────────────────────────────────────
COOLDOWN_SECONDS: int = int(os.environ.get("COOLDOWN_SECONDS", "60"))

# ──────────────────────────────────────────────
# Flask / API
# ──────────────────────────────────────────────
SECRET_KEY: str = os.environ.get("SECRET_KEY", "dev-secret-change-me")
API_KEY: str = os.environ.get("API_KEY", "fr-system-api-key-2024")
FLASK_HOST: str = "0.0.0.0"
FLASK_PORT: int = 5000
DEBUG: bool = os.environ.get("FLASK_DEBUG", "1") == "1"

# ──────────────────────────────────────────────
# Upload validation
# ──────────────────────────────────────────────
ALLOWED_EXTENSIONS: set[str] = {"jpg", "jpeg", "png"}
MAX_UPLOAD_SIZE_MB: int = 5

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO")
LOG_MAX_BYTES: int = 5 * 1024 * 1024  # 5 MB
LOG_BACKUP_COUNT: int = 3
