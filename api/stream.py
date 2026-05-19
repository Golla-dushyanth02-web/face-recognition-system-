"""
api/stream.py — MJPEG and Server-Sent Events streaming.

Provides generator functions for:
- ``generate_mjpeg``: yields JPEG frames as a multipart HTTP response
- ``event_stream``: yields SSE-formatted recognition events
- ``process_frame``: the per-frame detection → recognition → annotation pipeline
"""

import json
import logging
import queue
import threading
import time
import uuid
from typing import Generator, Optional

import cv2
import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from core.camera import CameraManager
from core.detector import FaceDetector
from core.recognizer import FaceRecognizer
from database.db_manager import DatabaseManager

logger = logging.getLogger(__name__)

# ── Module-level shared state ──────────────────
# These are initialised by ``init_stream()`` called from app.py.

camera: Optional[CameraManager] = None
detector: Optional[FaceDetector] = None
recognizer: Optional[FaceRecognizer] = None
db: Optional[DatabaseManager] = None

# SSE subscribers — each gets their own Queue
_sse_queues: list[queue.Queue] = []
_sse_lock: threading.Lock = threading.Lock()

# Processing state
_frame_counter: int = 0
_active_faces: int = 0
_session_id: str = str(uuid.uuid4())[:8]
_processing_lock: threading.Lock = threading.Lock()
_system_start_time: float = time.time()


def init_stream(
    cam: CameraManager,
    det: FaceDetector,
    rec: FaceRecognizer,
    database: DatabaseManager,
) -> None:
    """Bind shared resources. Called once from ``app.py``."""
    global camera, detector, recognizer, db, _system_start_time
    camera = cam
    detector = det
    recognizer = rec
    db = database
    _system_start_time = time.time()
    logger.info("Stream module initialised.")


# ── SSE helpers ────────────────────────────────

def _publish_event(data: dict) -> None:
    """Push a JSON event to all SSE subscribers."""
    payload = json.dumps(data)
    with _sse_lock:
        dead: list[queue.Queue] = []
        for q in _sse_queues:
            try:
                q.put_nowait(payload)
            except queue.Full:
                dead.append(q)
        for q in dead:
            _sse_queues.remove(q)


def subscribe_sse() -> queue.Queue:
    """Register a new SSE subscriber and return their queue."""
    q: queue.Queue = queue.Queue(maxsize=50)
    with _sse_lock:
        _sse_queues.append(q)
    return q


def unsubscribe_sse(q: queue.Queue) -> None:
    """Remove an SSE subscriber."""
    with _sse_lock:
        if q in _sse_queues:
            _sse_queues.remove(q)


# ── Frame processing ──────────────────────────

def process_frame(frame: np.ndarray) -> np.ndarray:
    """Run detection + recognition on a single frame and annotate it.

    This function is called from ``generate_mjpeg`` for every Nth frame
    (controlled by ``config.FRAME_SKIP``).  Non-processed frames get the
    previous annotations.

    Args:
        frame: BGR colour frame from the camera.

    Returns:
        Annotated BGR frame.
    """
    global _frame_counter, _active_faces

    _frame_counter += 1

    # Only run detection on every Nth frame
    if _frame_counter % config.FRAME_SKIP != 0:
        return frame

    if detector is None or recognizer is None or db is None:
        return frame

    gray, faces = detector.detect_from_color(frame)
    _active_faces = len(faces)

    for face in faces:
        x, y, w, h = face["x"], face["y"], face["w"], face["h"]
        face_roi = face["face_roi"]

        result = recognizer.predict(face_roi)

        if result["is_recognised"]:
            person_id = result["person_id"]
            confidence = result["confidence"]
            person = db.get_person(person_id)
            name = person["name"] if person else f"ID {person_id}"

            # Draw green box + label
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = f"{name} ({confidence:.1f}%)"
            _draw_label(frame, label, x, y, (0, 255, 0))

            # Log attendance (with cooldown)
            if not db.is_within_cooldown(person_id):
                db.log_attendance(
                    person_id=person_id,
                    event_type="check_in",
                    confidence=confidence,
                    session_id=_session_id,
                )
                _publish_event({
                    "type": "recognition",
                    "person_id": person_id,
                    "name": name,
                    "confidence": confidence,
                    "event_type": "check_in",
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                })
        else:
            # Draw red box for unknown
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            label = f"Unknown ({result['confidence']:.1f}%)"
            _draw_label(frame, label, x, y, (0, 0, 255))

    # Overlay stats
    _draw_stats_overlay(frame)

    return frame


def _draw_label(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    """Draw a label with a filled background above a bounding box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(frame, (x, y - th - 10), (x + tw, y), color, -1)
    cv2.putText(
        frame, text, (x, y - 5), font, scale, (255, 255, 255), thickness
    )


def _draw_stats_overlay(frame: np.ndarray) -> None:
    """Draw FPS and face count in the top-left corner."""
    if camera is None:
        return
    fps_text = f"FPS: {camera.fps:.1f}"
    faces_text = f"Faces: {_active_faces}"
    cv2.putText(
        frame, fps_text, (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
    )
    cv2.putText(
        frame, faces_text, (10, 55),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
    )


# ── Generators ─────────────────────────────────

def generate_mjpeg() -> Generator[bytes, None, None]:
    """Yield MJPEG frames for the ``/video_feed`` endpoint."""
    while True:
        if camera is None or not camera.is_running:
            # Send a blank frame when camera is off
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(
                blank, "Camera Offline", (180, 250),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
            )
            _, buf = cv2.imencode(".jpg", blank)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )
            time.sleep(0.5)
            continue

        frame = camera.get_frame()
        if frame is None:
            time.sleep(0.01)
            continue

        with _processing_lock:
            annotated = process_frame(frame)

        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        )

        # Slight sleep to avoid busy-loop; ~30 FPS cap for streaming
        time.sleep(0.03)


def event_stream(q: queue.Queue) -> Generator[str, None, None]:
    """Yield Server-Sent Events from a subscriber queue."""
    try:
        while True:
            try:
                data = q.get(timeout=30)
                yield f"data: {data}\n\n"
            except queue.Empty:
                # Send keepalive
                yield ": keepalive\n\n"
    except GeneratorExit:
        unsubscribe_sse(q)


def get_system_stats() -> dict:
    """Return live system statistics."""
    uptime = int(time.time() - _system_start_time)
    return {
        "fps": round(camera.fps, 1) if camera else 0,
        "active_faces": _active_faces,
        "camera_running": camera.is_running if camera else False,
        "uptime_seconds": uptime,
        "session_id": _session_id,
        "frames_processed": _frame_counter,
    }
