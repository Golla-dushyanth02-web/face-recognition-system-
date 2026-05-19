"""
app.py — Flask application entry point for the Face Recognition System.

Creates the Flask app, initialises all subsystems (database, camera,
detector, recogniser, trainer), registers blueprints, and starts the
development server.
"""

import atexit
import logging
import os
import sys
from logging.handlers import RotatingFileHandler

from flask import Flask
from flask_cors import CORS

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from api.routes import bp as main_bp, inject_dependencies
from api.stream import init_stream
from core.camera import CameraManager
from core.detector import FaceDetector
from core.recognizer import FaceRecognizer
from core.trainer import ModelTrainer
from database.db_init import init_database
from database.db_manager import DatabaseManager


def _configure_logging() -> None:
    """Set up rotating file + console logging."""
    os.makedirs(os.path.dirname(config.LOG_PATH), exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        config.LOG_PATH,
        maxBytes=config.LOG_MAX_BYTES,
        backupCount=config.LOG_BACKUP_COUNT,
    )
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))
    root.addHandler(file_handler)
    root.addHandler(console_handler)


def create_app() -> Flask:
    """Application factory.

    Returns:
        A fully configured Flask application instance.
    """
    _configure_logging()
    logger = logging.getLogger(__name__)

    # ── Database ──────────────────────────────
    logger.info("Initialising database…")
    init_database()
    db = DatabaseManager()

    # ── Core subsystems ───────────────────────
    logger.info("Loading face detector…")
    detector = FaceDetector()

    logger.info("Loading face recogniser…")
    recognizer = FaceRecognizer()

    logger.info("Initialising trainer…")
    trainer = ModelTrainer()

    logger.info("Initialising camera…")
    camera = CameraManager()

    # ── Flask app ─────────────────────────────
    app = Flask(
        __name__,
        template_folder=os.path.join(config.BASE_DIR, "templates"),
        static_folder=os.path.join(config.BASE_DIR, "static"),
    )
    app.secret_key = config.SECRET_KEY

    # CORS — restrict to localhost in dev
    CORS(app, origins=["http://localhost:*", "http://127.0.0.1:*"])

    # ── Wire dependencies ─────────────────────
    inject_dependencies(camera, detector, recognizer, trainer, db)
    init_stream(camera, detector, recognizer, db)

    # ── Register blueprints ───────────────────
    app.register_blueprint(main_bp)

    # ── Auto-start camera ─────────────────────
    camera.start()

    # ── Cleanup on exit ───────────────────────
    def _shutdown() -> None:
        logger.info("Shutting down — releasing camera…")
        camera.stop()

    atexit.register(_shutdown)

    logger.info(
        "Face Recognition System ready — http://%s:%d",
        config.FLASK_HOST,
        config.FLASK_PORT,
    )
    return app


# ── Main ──────────────────────────────────────

app = create_app()

if __name__ == "__main__":
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.DEBUG,
        threaded=True,
        use_reloader=False,  # Avoid double-init of camera
    )
