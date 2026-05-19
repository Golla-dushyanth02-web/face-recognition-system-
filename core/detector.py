"""
core/detector.py — Face detection pipeline using Haar cascades.

``FaceDetector`` wraps OpenCV's ``CascadeClassifier`` and returns
structured results with bounding boxes for every detected face.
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


class FaceDetector:
    """Haar-cascade-based face detector.

    Args:
        cascade_path: Path to the XML cascade file. Defaults to
            ``config.HAARCASCADE_PATH``.
        scale_factor: Haar cascade ``scaleFactor`` parameter.
        min_neighbors: Haar cascade ``minNeighbors`` parameter.
        min_size: Minimum face size in pixels ``(w, h)``.
    """

    def __init__(
        self,
        cascade_path: str = config.HAARCASCADE_PATH,
        scale_factor: float = 1.3,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (30, 30),
    ) -> None:
        if not os.path.isfile(cascade_path):
            raise FileNotFoundError(
                f"Haar cascade not found at {cascade_path}. "
                "Run database/db_init.py first."
            )

        self._classifier: cv2.CascadeClassifier = cv2.CascadeClassifier(cascade_path)
        if self._classifier.empty():
            raise RuntimeError(f"Failed to load cascade from {cascade_path}")

        self._scale_factor: float = scale_factor
        self._min_neighbors: int = min_neighbors
        self._min_size: tuple[int, int] = min_size

        logger.info("FaceDetector loaded cascade: %s", cascade_path)

    def detect(self, gray_frame: np.ndarray) -> list[dict]:
        """Detect faces in a grayscale frame.

        Args:
            gray_frame: Single-channel (grayscale) image array.

        Returns:
            A list of dicts, each containing:
                - ``x``, ``y``, ``w``, ``h``: bounding-box coordinates
                - ``face_roi``: cropped grayscale face region
        """
        faces = self._classifier.detectMultiScale(
            gray_frame,
            scaleFactor=self._scale_factor,
            minNeighbors=self._min_neighbors,
            minSize=self._min_size,
        )

        results: list[dict] = []
        for (x, y, w, h) in faces:
            face_roi = gray_frame[y : y + h, x : x + w]
            results.append({
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h),
                "face_roi": face_roi,
            })

        return results

    def detect_from_color(self, frame: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        """Convenience: convert to gray, detect, and return both.

        Args:
            frame: BGR colour frame.

        Returns:
            Tuple of ``(gray_frame, detections)``.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        return gray, self.detect(gray)

    @staticmethod
    def preprocess_face(
        face_roi: np.ndarray,
        target_size: tuple[int, int] = config.FACE_IMAGE_SIZE,
    ) -> np.ndarray:
        """Resize and equalise a face ROI for training / recognition.

        Args:
            face_roi: Cropped grayscale face image.
            target_size: ``(width, height)`` to resize to.

        Returns:
            Preprocessed face image.
        """
        resized = cv2.resize(face_roi, target_size, interpolation=cv2.INTER_AREA)
        equalized = cv2.equalizeHist(resized)
        return equalized
