"""
database/db_init.py — Database schema creation and directory bootstrapping.

Creates all required tables (persons, attendance, training_sessions) and
ensures that on-disk directories for dataset, models, and haarcascades exist.
"""

import logging
import os
import sqlite3
import shutil

import cv2

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# SQL Statements
# ──────────────────────────────────────────────

_CREATE_PERSONS = """
CREATE TABLE IF NOT EXISTS persons (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL,
    employee_id TEXT    UNIQUE NOT NULL,
    department  TEXT,
    email       TEXT,
    image_path  TEXT,
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
    is_active   INTEGER  DEFAULT 1
);
"""

_CREATE_ATTENDANCE = """
CREATE TABLE IF NOT EXISTS attendance (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   INTEGER REFERENCES persons(id),
    event_type  TEXT    CHECK(event_type IN ('check_in', 'check_out')),
    confidence  REAL,
    timestamp   DATETIME DEFAULT CURRENT_TIMESTAMP,
    session_id  TEXT,
    notes       TEXT
);
"""

_CREATE_TRAINING_SESSIONS = """
CREATE TABLE IF NOT EXISTS training_sessions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    triggered_by    TEXT,
    persons_trained INTEGER,
    images_used     INTEGER,
    duration_ms     INTEGER,
    status          TEXT,
    created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
);
"""


def _ensure_directories() -> None:
    """Create all required data directories if they do not exist."""
    dirs = [
        os.path.dirname(config.DATABASE_PATH),
        config.DATASET_PATH,
        os.path.dirname(config.MODEL_PATH),
        os.path.dirname(config.HAARCASCADE_PATH),
        os.path.dirname(config.LOG_PATH),
    ]
    for directory in dirs:
        os.makedirs(directory, exist_ok=True)
        logger.debug("Ensured directory: %s", directory)


def _copy_haarcascade() -> None:
    """Copy the Haar cascade XML from the OpenCV package data directory."""
    if os.path.isfile(config.HAARCASCADE_PATH):
        logger.debug("Haar cascade already present.")
        return

    # cv2.data.haarcascades points to the packaged cascade directory
    opencv_cascade = os.path.join(
        cv2.data.haarcascades, "haarcascade_frontalface_default.xml"  # type: ignore[attr-defined]
    )
    if not os.path.isfile(opencv_cascade):
        logger.warning(
            "Cannot find haarcascade in OpenCV data: %s", opencv_cascade
        )
        return

    shutil.copy2(opencv_cascade, config.HAARCASCADE_PATH)
    logger.info("Copied Haar cascade to %s", config.HAARCASCADE_PATH)


def init_database() -> None:
    """Initialise the SQLite database and all on-disk resources.

    Safe to call multiple times — uses IF NOT EXISTS for tables and
    skips cascade copy when the file is already present.
    """
    _ensure_directories()
    _copy_haarcascade()

    conn = sqlite3.connect(config.DATABASE_PATH)
    try:
        cursor = conn.cursor()
        cursor.execute(_CREATE_PERSONS)
        cursor.execute(_CREATE_ATTENDANCE)
        cursor.execute(_CREATE_TRAINING_SESSIONS)
        conn.commit()
        logger.info("Database initialised at %s", config.DATABASE_PATH)
    except sqlite3.Error as exc:
        logger.error("Database initialisation failed: %s", exc)
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    init_database()
    print("Database initialised successfully.")
