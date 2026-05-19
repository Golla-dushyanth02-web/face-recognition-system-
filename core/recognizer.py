"""
core/recognizer.py — LBPH face recognition engine.

Wraps ``cv2.face.LBPHFaceRecognizer`` with confidence-percentage
conversion, threshold checking, and model persistence.
"""

import logging
import os
from typing import Optional

import cv2
import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

logger = logging.getLogger(__name__)


class FaceRecognizer:
    """LBPH-based face recogniser with confidence mapping.

    LBPH ``predict()`` returns a *distance* where **lower is better**.
    This class converts that to a *confidence percentage* where
    **higher is better** using::

        confidence = max(0, 100 - distance)

    A prediction is accepted only when ``confidence >= threshold``.
    """

    def __init__(
        self,
        model_path: str = config.MODEL_PATH,
        threshold: float = config.RECOGNITION_THRESHOLD,
    ) -> None:
        self._model_path: str = model_path
        self._threshold: float = threshold
        self._recognizer: cv2.face.LBPHFaceRecognizer = (
            cv2.face.LBPHFaceRecognizer_create(
                radius=config.LBPH_RADIUS,
                neighbors=config.LBPH_NEIGHBORS,
                grid_x=config.LBPH_GRID_X,
                grid_y=config.LBPH_GRID_Y,
            )
        )
        self._is_trained: bool = False
        self._load_model()

    # ── public API ─────────────────────────────

    @property
    def is_trained(self) -> bool:
        """Whether a model has been loaded or trained."""
        return self._is_trained

    def predict(
        self, face_roi: np.ndarray
    ) -> dict:
        """Recognise a preprocessed face ROI.

        Args:
            face_roi: Grayscale face image, ideally preprocessed to
                ``config.FACE_IMAGE_SIZE``.

        Returns:
            Dict with keys:
                - ``person_id``: predicted label or -1 if unknown
                - ``confidence``: percentage (0–100, higher = better)
                - ``is_recognised``: bool (confidence >= threshold)
                - ``label_text``: ``"Person {id}"`` or ``"Unknown"``
        """
        if not self._is_trained:
            return self._unknown_result()

        resized = cv2.resize(
            face_roi, config.FACE_IMAGE_SIZE, interpolation=cv2.INTER_AREA
        )

        label, distance = self._recognizer.predict(resized)
        confidence = max(0.0, 100.0 - distance)

        if confidence >= self._threshold:
            return {
                "person_id": int(label),
                "confidence": round(confidence, 2),
                "is_recognised": True,
                "label_text": f"Person {label}",
            }

        return self._unknown_result(confidence)

    def reload_model(self) -> bool:
        """Reload the model from disk (e.g. after retraining)."""
        return self._load_model()

    # ── internal ───────────────────────────────

    def _load_model(self) -> bool:
        """Attempt to load a previously saved model file."""
        if os.path.isfile(self._model_path):
            try:
                self._recognizer.read(self._model_path)
                self._is_trained = True
                logger.info("Model loaded from %s", self._model_path)
                return True
            except cv2.error as exc:
                logger.error("Failed to load model: %s", exc)
        else:
            logger.info("No model file at %s — recogniser is untrained.", self._model_path)
        self._is_trained = False
        return False

    @staticmethod
    def _unknown_result(confidence: float = 0.0) -> dict:
        """Build an 'unknown' prediction result dict."""
        return {
            "person_id": -1,
            "confidence": round(confidence, 2),
            "is_recognised": False,
            "label_text": "Unknown",
        }
