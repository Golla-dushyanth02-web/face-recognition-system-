# Face Detection and Recognition System

A production-ready Face Detection and Recognition System built with Python, OpenCV, Flask, and SQLite.

## Features

- **Real-Time Detection:** Haar Cascades for fast multi-face detection.
- **Recognition Engine:** LBPH algorithm mapping faces to registered persons with confidence scoring.
- **Registration Flow:** Automatic capture of 100 face images per person directly from the web dashboard.
- **Attendance Logging:** Logs recognitions with configurable cooldowns (default 60s).
- **Live Streaming:** MJPEG video feed and Server-Sent Events (SSE) for real-time dashboard updates without page reloads.
- **Dark Theme Dashboard:** Responsive UI for monitoring, registering, and viewing attendance logs.

## System Architecture

```
User Browser
  │
  ├── [HTTP GET /video_feed] ───────► MJPEG Stream (Flask)
  │                                      ▲
  ├── [HTTP GET /stream/events] ────► SSE Event Queue
  │                                      ▲
  └── [HTTP POST /api/register]      [Face Detector (Haar)] ◄─── (Background Thread)
          │                              │                        Webcam Capture
          ▼                              ▼
    [SQLite Database] ◄──────────► [LBPH Recognizer]
```

## Setup Instructions

1. **Prerequisites:**
   Ensure you have Python 3.10+ installed.

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: The `opencv-contrib-python` package is required for the LBPH recognizer.)*

3. **Initialize Database and Cascade File:**
   The database and necessary folders are automatically created on startup. If you want to initialize them manually:
   ```bash
   python database/db_init.py
   ```

4. **Run the Application:**
   ```bash
   python app.py
   ```
   The dashboard will be available at `http://localhost:5000`.

## Usage Guide

### 1. Register a Person
- Go to the **Register** tab.
- Enter the person's Name and Employee ID.
- Ensure the person is looking at the camera.
- Click **Register & Capture Faces**. The system will capture 100 images automatically.

### 2. Train the Model
- After registering a new person, go to the **Train Model** tab.
- Click **Start Model Training**.
- The system will process all saved images, create a new LBPH `.yml` model, and hot-reload it into the active system.

### 3. Monitor Attendance
- The **Live Dashboard** shows the video feed and live recognition events.
- Recognized faces are boxed in green, unknowns in red.
- Go to the **Attendance** tab to filter logs by date or department, and export them as a CSV file.

## API Reference (Sample cURL Commands)

**Note:** POST and DELETE requests require the API key header (`X-API-Key: fr-system-api-key-2024`).

- **Get System Stats:**
  ```bash
  curl http://localhost:5000/api/stats
  ```
- **List Persons:**
  ```bash
  curl http://localhost:5000/api/persons
  ```
- **Trigger Training:**
  ```bash
  curl -X POST http://localhost:5000/api/train -H "X-API-Key: fr-system-api-key-2024"
  ```
- **Stop Camera:**
  ```bash
  curl -X POST http://localhost:5000/api/camera/stop -H "X-API-Key: fr-system-api-key-2024"
  ```

## Troubleshooting

- **Camera Not Found:** Check `config.py` and change `CAMERA_INDEX` (default `0`). If you have multiple cameras, try `1` or `2`.
- **Haar Cascade Missing:** If detection doesn't work, ensure `data/haarcascades/haarcascade_frontalface_default.xml` exists. It should be copied automatically on first run.
- **Low Recognition Accuracy:** 
  - Ensure good lighting during registration.
  - The person should move their head slightly during the capture phase to get different angles.
  - Try increasing `MAX_TRAINING_IMAGES` in `config.py`.
- **Double Check-ins:** Adjust the `COOLDOWN_SECONDS` in `config.py` (default is 60 seconds).
