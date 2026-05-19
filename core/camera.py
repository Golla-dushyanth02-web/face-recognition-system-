"""
core/camera.py — OpenCV camera abstraction with threaded capture.

``CameraManager`` runs a background thread that continuously grabs frames
from the webcam and stores the latest one in a thread-safe buffer.  Flask
(or any consumer) can call ``get_frame()`` at any time to receive the most
recent frame without blocking the capture loop.
"""

import collections
import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

logger = logging.getLogger(__name__)


class CameraManager:
    """Thread-safe camera wrapper with FPS tracking.

    Attributes:
        is_running: Whether the capture thread is currently active.
        fps:        Measured frames-per-second of the capture loop.
    """

    def __init__(self, camera_index: int = config.CAMERA_INDEX) -> None:
        self._camera_index: int = camera_index
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock: threading.Lock = threading.Lock()
        self._buffer: collections.deque = collections.deque(maxlen=1)
        self._thread: Optional[threading.Thread] = None
        self._stop_event: threading.Event = threading.Event()

        self.is_running: bool = False
        self.fps: float = 0.0
        self._frame_count: int = 0
        self._start_time: float = 0.0

    # ── public API ─────────────────────────────

    def start(self) -> bool:
        """Open the camera and launch the capture thread.

        Returns:
            True if the camera was opened successfully.
        """
        if self.is_running:
            logger.warning("Camera is already running.")
            return True

        self._cap = cv2.VideoCapture(self._camera_index)
        if not self._cap.isOpened():
            logger.error("Cannot open camera index %d", self._camera_index)
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)

        self._stop_event.clear()
        self._frame_count = 0
        self._start_time = time.time()

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        self.is_running = True
        logger.info("Camera started (index=%d)", self._camera_index)
        return True

    def stop(self) -> None:
        """Signal the capture thread to stop and release the camera."""
        if not self.is_running:
            return

        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

        self.is_running = False
        self.fps = 0.0
        logger.info("Camera stopped.")

    def get_frame(self) -> Optional[np.ndarray]:
        """Return the most recent frame, or None if unavailable."""
        with self._lock:
            if self._buffer:
                return self._buffer[0].copy()
        return None

    def get_frame_gray(self) -> Optional[np.ndarray]:
        """Return the latest frame converted to grayscale."""
        frame = self.get_frame()
        if frame is not None:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return None

    # ── internal ───────────────────────────────

    def _capture_loop(self) -> None:
        """Continuously read frames in a background thread."""
        fps_update_interval = 1.0  # seconds
        last_fps_time = time.time()
        local_count = 0

        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                break

            ret, frame = self._cap.read()
            if not ret:
                logger.warning("Frame grab failed; retrying…")
                time.sleep(0.01)
                continue

            with self._lock:
                self._buffer.append(frame)

            local_count += 1
            self._frame_count += 1

            # update FPS measurement
            now = time.time()
            elapsed = now - last_fps_time
            if elapsed >= fps_update_interval:
                self.fps = local_count / elapsed
                local_count = 0
                last_fps_time = now

        logger.debug("Capture loop exited.")

    def __del__(self) -> None:
        """Ensure the camera is released on garbage collection."""
        self.stop()
