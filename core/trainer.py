"""
core/trainer.py — Model training from the face dataset.

``ModelTrainer`` scans ``data/dataset/{person_id}/`` directories, loads
all face images, trains an LBPH model, and persists it to disk.
"""

import logging
import os
import time
from typing import Optional

import cv2
import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from database.db_manager import DatabaseManager

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Trains and saves an LBPH face recognition model.

    The dataset directory is expected to be structured as::

        data/dataset/
        ├── 1/          # person id = 1
        │   ├── 001.jpg
        │   ├── 002.jpg
        │   └── ...
        ├── 2/
        │   └── ...
        └── ...

    Each subdirectory name must be the integer ``person_id`` from the
    ``persons`` table.
    """

    def __init__(
        self,
        dataset_path: str = config.DATASET_PATH,
        model_path: str = config.MODEL_PATH,
    ) -> None:
        self._dataset_path: str = dataset_path
        self._model_path: str = model_path
        self._db: DatabaseManager = DatabaseManager()

    def train(self, triggered_by: str = "api") -> dict:
        """Run the full training pipeline.

        Steps:
            1. Scan dataset directories for labelled face images.
            2. Load and preprocess each image.
            3. Train an LBPH recogniser.
            4. Save the model to disk.
            5. Log the training session to the database.

        Args:
            triggered_by: Who or what triggered training (for logging).

        Returns:
            A summary dict with ``persons_trained``, ``images_used``,
            ``duration_ms``, and ``status``.
        """
        start = time.time()
        faces, labels, persons_count = self._load_dataset()

        if len(faces) == 0:
            summary = {
                "persons_trained": 0,
                "images_used": 0,
                "duration_ms": 0,
                "status": "failed",
                "message": "No training images found in dataset.",
            }
            self._db.log_training_session(
                triggered_by=triggered_by,
                persons_trained=0,
                images_used=0,
                duration_ms=0,
                status="failed",
            )
            logger.warning("Training aborted — no images found.")
            return summary

        recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=config.LBPH_RADIUS,
            neighbors=config.LBPH_NEIGHBORS,
            grid_x=config.LBPH_GRID_X,
            grid_y=config.LBPH_GRID_Y,
        )

        logger.info(
            "Training LBPH model with %d images for %d persons…",
            len(faces),
            persons_count,
        )
        recognizer.train(faces, np.array(labels))

        os.makedirs(os.path.dirname(self._model_path), exist_ok=True)
        recognizer.write(self._model_path)

        duration_ms = int((time.time() - start) * 1000)

        summary = {
            "persons_trained": persons_count,
            "images_used": len(faces),
            "duration_ms": duration_ms,
            "status": "success",
            "message": f"Model trained successfully in {duration_ms}ms.",
        }

        self._db.log_training_session(
            triggered_by=triggered_by,
            persons_trained=persons_count,
            images_used=len(faces),
            duration_ms=duration_ms,
            status="success",
        )
        logger.info("Training complete: %s", summary)
        return summary

    # ── internal ───────────────────────────────

    def _load_dataset(self) -> tuple[list[np.ndarray], list[int], int]:
        """Walk the dataset tree and load all face images.

        Returns:
            Tuple of ``(faces, labels, unique_person_count)``.
        """
        faces: list[np.ndarray] = []
        labels: list[int] = []
        persons_seen: set[int] = set()

        if not os.path.isdir(self._dataset_path):
            logger.error("Dataset path does not exist: %s", self._dataset_path)
            return faces, labels, 0

        for person_dir in sorted(os.listdir(self._dataset_path)):
            person_path = os.path.join(self._dataset_path, person_dir)
            if not os.path.isdir(person_path):
                continue

            try:
                person_id = int(person_dir)
            except ValueError:
                logger.warning("Skipping non-integer directory: %s", person_dir)
                continue

            image_count = 0
            for img_file in sorted(os.listdir(person_path)):
                img_path = os.path.join(person_path, img_file)
                if not img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue

                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    logger.warning("Cannot read image: %s", img_path)
                    continue

                # Resize & equalise to the standard training size
                processed = cv2.resize(
                    img, config.FACE_IMAGE_SIZE, interpolation=cv2.INTER_AREA
                )
                processed = cv2.equalizeHist(processed)

                faces.append(processed)
                labels.append(person_id)
                image_count += 1

            if image_count > 0:
                persons_seen.add(person_id)
                logger.debug(
                    "Person %d: loaded %d images", person_id, image_count
                )

        logger.info(
            "Dataset loaded: %d images across %d persons",
            len(faces),
            len(persons_seen),
        )
        return faces, labels, len(persons_seen)
