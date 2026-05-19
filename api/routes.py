"""
api/routes.py — Flask blueprints and all REST / streaming endpoints.

Endpoints:
    GET  /                      → Dashboard
    GET  /register               → Registration page
    GET  /attendance             → Attendance log page
    GET  /train                  → Training page
    GET  /video_feed             → MJPEG stream
    GET  /stream/events          → SSE event stream
    POST /api/register           → Register new person
    POST /api/train              → Trigger model retraining
    GET  /api/persons            → List all registered persons
    GET  /api/persons/<id>       → Single person detail
    DELETE /api/persons/<id>     → Remove person + data
    GET  /api/attendance         → Attendance records (filterable)
    GET  /api/attendance/export  → Download CSV
    GET  /api/stats              → Live system stats
    POST /api/camera/start       → Start camera capture
    POST /api/camera/stop        → Stop camera capture
"""

import logging
import os
import shutil
import time
from functools import wraps
from typing import Any, Callable

import cv2
import numpy as np
from flask import (
    Blueprint,
    Response,
    jsonify,
    render_template,
    request,
    send_file,
)

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from api.stream import (
    event_stream,
    generate_mjpeg,
    get_system_stats,
    subscribe_sse,
)

logger = logging.getLogger(__name__)

bp = Blueprint("main", __name__)

# These are injected from app.py after blueprint registration
_camera = None
_detector = None
_recognizer = None
_trainer = None
_db = None


def inject_dependencies(camera, detector, recognizer, trainer, db) -> None:
    """Set module-level references to shared objects."""
    global _camera, _detector, _recognizer, _trainer, _db
    _camera = camera
    _detector = detector
    _recognizer = recognizer
    _trainer = trainer
    _db = db


# ── Auth decorator ─────────────────────────────

def require_api_key(fn: Callable) -> Callable:
    """Decorator that checks the X-API-Key header for POST/DELETE routes."""
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        key = request.headers.get("X-API-Key", "")
        if key != config.API_KEY:
            return jsonify({"error": "Invalid or missing API key."}), 401
        return fn(*args, **kwargs)
    return wrapper


# ── Page routes ────────────────────────────────

@bp.route("/")
def index():
    """Serve the live monitoring dashboard."""
    return render_template("index.html")


@bp.route("/register")
def register_page():
    """Serve the person registration page."""
    return render_template("register.html")


@bp.route("/attendance")
def attendance_page():
    """Serve the attendance log viewer page."""
    return render_template("attendance.html")


@bp.route("/train")
def train_page():
    """Serve the model training page."""
    return render_template("train.html")


# ── Streaming routes ──────────────────────────

@bp.route("/video_feed")
def video_feed():
    """Return an MJPEG stream of the annotated camera feed."""
    return Response(
        generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@bp.route("/stream/events")
def stream_events():
    """Return a Server-Sent Events stream of recognition events."""
    q = subscribe_sse()
    return Response(
        event_stream(q),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── API: Registration ─────────────────────────

@bp.route("/api/register", methods=["POST"])
@require_api_key
def api_register():
    """Register a new person.

    Accepts either:
    - ``multipart/form-data`` with ``images[]`` file fields and form
      fields (``name``, ``employee_id``, ``department``, ``email``).
    - ``application/json`` with ``capture: true`` to capture images
      directly from the live camera feed.
    """
    content_type = request.content_type or ""

    name = request.form.get("name", "").strip()
    employee_id = request.form.get("employee_id", "").strip()
    department = request.form.get("department", "").strip()
    email = request.form.get("email", "").strip()
    capture_from_cam = request.form.get("capture", "false").lower() == "true"

    if not name or not employee_id:
        return jsonify({"error": "name and employee_id are required."}), 400

    # Create the person record
    try:
        person_id = _db.add_person(
            name=name,
            employee_id=employee_id,
            department=department,
            email=email,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409

    person_dir = os.path.join(config.DATASET_PATH, str(person_id))
    os.makedirs(person_dir, exist_ok=True)

    saved_count = 0

    if capture_from_cam and _camera is not None and _camera.is_running:
        # Capture images from the live camera
        saved_count = _capture_faces_from_camera(person_dir)
    else:
        # Accept uploaded image files
        files = request.files.getlist("images[]")
        if not files:
            files = request.files.getlist("images")
        for f in files:
            if not _is_allowed_file(f.filename or ""):
                continue
            if f.content_length and f.content_length > config.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
                continue

            img_data = f.read()
            if len(img_data) > config.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
                continue

            nparr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if _detector is not None:
                faces = _detector.detect(gray)
                for face in faces:
                    processed = _detector.preprocess_face(face["face_roi"])
                    fname = f"{saved_count + 1:04d}.jpg"
                    cv2.imwrite(os.path.join(person_dir, fname), processed)
                    saved_count += 1

    # Update image_path in DB
    if saved_count > 0:
        # Save a thumbnail
        thumb_path = os.path.join(person_dir, "thumbnail.jpg")
        first_img_path = os.path.join(person_dir, "0001.jpg")
        if os.path.isfile(first_img_path):
            thumb = cv2.imread(first_img_path)
            if thumb is not None:
                thumb = cv2.resize(thumb, (100, 100))
                cv2.imwrite(thumb_path, thumb)

    return jsonify({
        "person_id": person_id,
        "name": name,
        "employee_id": employee_id,
        "images_saved": saved_count,
        "message": f"Registered successfully with {saved_count} face images.",
    }), 201


def _capture_faces_from_camera(person_dir: str) -> int:
    """Capture face images directly from the camera feed.

    Returns:
        Number of images saved.
    """
    saved = 0
    attempts = 0
    max_attempts = config.MAX_TRAINING_IMAGES * 3  # Allow extra attempts for missed frames

    while saved < config.MAX_TRAINING_IMAGES and attempts < max_attempts:
        if _camera is None:
            break
        frame = _camera.get_frame()
        if frame is None:
            time.sleep(0.05)
            attempts += 1
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if _detector is None:
            break
        faces = _detector.detect(gray)

        if faces:
            face = faces[0]  # Take the largest/first face
            processed = _detector.preprocess_face(face["face_roi"])
            fname = f"{saved + 1:04d}.jpg"
            cv2.imwrite(os.path.join(person_dir, fname), processed)
            saved += 1

        attempts += 1
        time.sleep(0.05)

    logger.info("Captured %d face images from camera.", saved)
    return saved


def _is_allowed_file(filename: str) -> bool:
    """Check if a filename has an allowed extension."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in config.ALLOWED_EXTENSIONS


# ── API: Training ──────────────────────────────

@bp.route("/api/train", methods=["POST"])
@require_api_key
def api_train():
    """Trigger model retraining."""
    if _trainer is None:
        return jsonify({"error": "Trainer not initialised."}), 500

    result = _trainer.train(triggered_by="api")

    # Reload the recogniser with the new model
    if result["status"] == "success" and _recognizer is not None:
        _recognizer.reload_model()

    status_code = 200 if result["status"] == "success" else 500
    return jsonify(result), status_code


# ── API: Persons ───────────────────────────────

@bp.route("/api/persons", methods=["GET"])
def api_persons():
    """Return all registered persons as JSON."""
    persons = _db.get_all_persons()
    return jsonify({"persons": persons, "count": len(persons)})


@bp.route("/api/persons/<int:person_id>", methods=["GET"])
def api_person_detail(person_id: int):
    """Return a single person's details."""
    person = _db.get_person(person_id)
    if person is None:
        return jsonify({"error": "Person not found."}), 404
    return jsonify(person)


@bp.route("/api/persons/<int:person_id>", methods=["DELETE"])
@require_api_key
def api_delete_person(person_id: int):
    """Delete a person and their dataset images."""
    person = _db.get_person(person_id)
    if person is None:
        return jsonify({"error": "Person not found."}), 404

    # Remove dataset directory
    person_dir = os.path.join(config.DATASET_PATH, str(person_id))
    if os.path.isdir(person_dir):
        shutil.rmtree(person_dir, ignore_errors=True)

    _db.hard_delete_person(person_id)

    return jsonify({"message": f"Person {person_id} deleted.", "person_id": person_id})


# ── API: Attendance ────────────────────────────

@bp.route("/api/attendance", methods=["GET"])
def api_attendance():
    """Return attendance records with optional filters.

    Query params: ``date_from``, ``date_to``, ``person_id``, ``department``.
    """
    records = _db.get_attendance(
        date_from=request.args.get("date_from"),
        date_to=request.args.get("date_to"),
        person_id=(
            int(request.args["person_id"])
            if "person_id" in request.args
            else None
        ),
        department=request.args.get("department"),
    )
    return jsonify({"records": records, "count": len(records)})


@bp.route("/api/attendance/export", methods=["GET"])
def api_attendance_export():
    """Download attendance data as a CSV file."""
    csv_data = _db.export_attendance_csv(
        date_from=request.args.get("date_from"),
        date_to=request.args.get("date_to"),
        department=request.args.get("department"),
    )
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=attendance_export.csv"
        },
    )


# ── API: Stats ─────────────────────────────────

@bp.route("/api/stats", methods=["GET"])
def api_stats():
    """Return live system statistics."""
    stream_stats = get_system_stats()
    db_stats = _db.get_stats()
    return jsonify({**stream_stats, **db_stats})


# ── API: Camera control ───────────────────────

@bp.route("/api/camera/start", methods=["POST"])
@require_api_key
def api_camera_start():
    """Start the camera capture thread."""
    if _camera is None:
        return jsonify({"error": "Camera not initialised."}), 500
    success = _camera.start()
    if success:
        return jsonify({"message": "Camera started.", "status": "running"})
    return jsonify({"error": "Failed to open camera."}), 500


@bp.route("/api/camera/stop", methods=["POST"])
@require_api_key
def api_camera_stop():
    """Stop the camera capture thread."""
    if _camera is None:
        return jsonify({"error": "Camera not initialised."}), 500
    _camera.stop()
    return jsonify({"message": "Camera stopped.", "status": "stopped"})
