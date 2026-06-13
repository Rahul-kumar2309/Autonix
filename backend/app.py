"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          Autonix — Cyber-Physical Rescue System                             ║
║          Backend Server  |  app.py                                          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Framework  : Flask 3.x + Flask-CORS                                        ║
║  Vision     : OpenCV 4.x (MJPEG stream capture)                             ║
║  AI         : YOLOv8n via Ultralytics (fire detection)                      ║
║  Transport  : multipart/x-mixed-replace  →  /video_feed                     ║
║  API        : JSON telemetry             →  /api/status                     ║
║  Telemetry  : ESP32-S3 sensor ingest     →  POST /api/telemetry             ║
╚══════════════════════════════════════════════════════════════════════════════╝

Architecture overview
─────────────────────
  ┌─────────────┐     MJPEG stream      ┌──────────────────┐
  │  ESP32-CAM  │ ──────────────────►  │  StreamWorker    │
  │  (192.168.x)│                       │  (background     │
  └─────────────┘                       │   thread)        │
                                        │  • fetch frames  │
                                        │  • YOLOv8 infer  │
                                        │  • draw bboxes   │
                                        └────────┬─────────┘
                                                 │ FrameBuffer (thread-safe)
                                    ┌────────────▼────────────┐
                                    │     Flask Server         │
                                    │  GET /video_feed  (MJPEG)│
                                    │  GET /api/status  (JSON) │
                                    └─────────────────────────┘
                                                 │
                                        Frontend Dashboard
"""

# ── Standard library ──────────────────────────────────────────────────────────
import io
import time
import logging
import threading
import socket
import os
import re
from typing import Optional

# ── Third-party ───────────────────────────────────────────────────────────────
import cv2
import numpy as np
import requests
from flask import Flask, Response, jsonify, request
from flask_cors import CORS
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  (edit these values to match your deployment)
# ─────────────────────────────────────────────────────────────────────────────

# ESP32-CAM MJPEG stream endpoint
ESP32_URL: str = "http://10.31.25.237:81/stream"

# YOLOv8 model weights file (place custom fire-trained weights here)
# "yolov8n.pt" will be auto-downloaded on first run via Ultralytics.
# Swap to "best.pt" (your custom fire model) when available.
#
# 💡 DEPLOYMENT NOTE: For production hardware deployments, swap the default
# yolov8n.pt for a custom-trained fire and smoke detector model (e.g., 'fire_smoke_best.pt').
# Simply drop your 'fire_smoke_best.pt' weights file in this directory. The server
# dynamically detects it at startup, loads it, and configures class ID 0 as the fire class.
_possible_paths = ["best.pt", "fire.pt", "backend/best.pt", "backend/fire.pt", "fire_smoke_best.pt", "backend/fire_smoke_best.pt"]
_custom_model_found = False
MODEL_PATH: str = "yolov8n.pt"
for _path in _possible_paths:
    if os.path.exists(_path):
        MODEL_PATH = _path
        _custom_model_found = True
        break

# YOLO class IDs to treat as "fire" targets.
# If a custom fire model is found, class ID 0 is usually the fire class.
# If using the default COCO model (yolov8n.pt), we set it to empty set to avoid
# treating persons (ID 0) as fire, which shows incorrect and confusing data.
if _custom_model_found:
    FIRE_CLASS_IDS: set = {0}
else:
    FIRE_CLASS_IDS: set = set()  # Do not detect COCO classes as fire

# Minimum confidence threshold (0.0 – 1.0)
CONFIDENCE_THRESHOLD: float = 0.40

# How long (seconds) to wait before retrying a broken stream
RECONNECT_DELAY: float = 3.0

# Maximum consecutive empty reads before treating stream as broken
MAX_EMPTY_READS: int = 30

# JPEG quality for the streamed output frames (1–100)
JPEG_QUALITY: int = 75

# Server host / port
SERVER_HOST: str = "0.0.0.0"
SERVER_PORT: int = 5000

# ── Telegram Bot Alert Configuration ─────────────────────────────────────────
# The bot will send an annotated fire-detection photo to TELEGRAM_CHAT_ID
# whenever fire is first detected, with a hard 30-second cooldown to prevent
# message spam during sustained fire events.
TELEGRAM_BOT_TOKEN = "8849133892:AAFa43D_8uRfnwEKeCuBwwKIeUP0i4y_GPw"
TELEGRAM_CHAT_ID = "5835240362"
TELEGRAM_ALERT_COOLDOWN = 60.0
_last_msg_alert_time = 0.0

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE  (OpenCV uses BGR, not RGB)
# ─────────────────────────────────────────────────────────────────────────────
BGR_RED    = (0,   0,   255)   # bright red  — bounding box / alerts
BGR_CYAN   = (255, 245, 0)     # cyan        — HUD overlays
BGR_GREEN  = (20,  255, 57)    # neon green  — normal status text
BGR_AMBER  = (0,   184, 255)   # amber       — warning text
BGR_WHITE  = (255, 255, 255)   # white       — primary text
BGR_DARK   = (7,   11,  18)    # near-black  — background fill

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("Autonix")

# Silence overly verbose Ultralytics output
logging.getLogger("ultralytics").setLevel(logging.WARNING)


# ── Local IP Automation ──────────────────────────────────────────────────────
def get_local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # doesn't even have to be reachable
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip

LOCAL_IP: str = get_local_ip()

def update_static_files_with_ip(local_ip: str) -> None:
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(backend_dir)
    
    # 1. Update index.html
    index_path = os.path.join(root_dir, "index.html")
    if os.path.exists(index_path):
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                content = f.read()
            # Replace QR code URL IP: data=http://[0-9\.]+:(5000/remote)
            content = re.sub(
                r"data=http://[0-9\.]+:(5000/remote)",
                f"data=http://{local_ip}:\\1",
                content
            )
            # Replace remote-url-text IP: >http://[0-9\.]+:(5000/remote)<
            content = re.sub(
                r">http://[0-9\.]+:(5000/remote)<",
                f">http://{local_ip}:\\1<",
                content
            )
            with open(index_path, "w", encoding="utf-8") as f:
                f.write(content)
            log.info("✔  Updated index.html on disk with local IP %s", local_ip)
        except Exception as e:
            log.error("Failed to update index.html on disk: %s", e)

    # 2. Update js/main.js
    js_path = os.path.join(root_dir, "js", "main.js")
    if os.path.exists(js_path):
        try:
            with open(js_path, "r", encoding="utf-8") as f:
                content = f.read()
            # Replace BACKEND_URL IP: const BACKEND_URL       = 'http://[0-9\.]+:(5000)';
            content = re.sub(
                r"const BACKEND_URL\s*=\s*'http://[0-9\.]+:(5000)';",
                f"const BACKEND_URL       = 'http://{local_ip}:\\1';",
                content
            )
            with open(js_path, "w", encoding="utf-8") as f:
                f.write(content)
            log.info("✔  Updated js/main.js on disk with local IP %s", local_ip)
        except Exception as e:
            log.error("Failed to update js/main.js on disk: %s", e)


# ─────────────────────────────────────────────────────────────────────────────
# FRAME BUFFER  (thread-safe shared state between producer and consumers)
# ─────────────────────────────────────────────────────────────────────────────
class FrameBuffer:
    """
    A thread-safe singleton that holds the most recent raw OpenCV frame,
    the latest pre-encoded JPEG bytes, the latest bounding box coordinates,
    and the latest telemetry snapshot extracted from YOLO inference.
    """

    def __init__(self) -> None:
        self._lock         = threading.Lock()
        self._jpeg: bytes  = b""          # latest encoded JPEG bytes (for disconnected placeholders)
        self._raw_frame: Optional[np.ndarray] = None  # latest raw OpenCV frame
        self._latest_bounding_box: list = []          # latest detected bounding boxes
        self._telemetry: dict = {
            "fire_detected":   False,
            "confidence":      0,
            "visual_threat_level": 0,
            "system_status":   "INITIALISING",
            "radar":           "SCANNING",
            "acoustic_weapon": "STANDBY",
            "target_distance": "--",
            "stream_ok":       False,
        }

    # ── Write (called by StreamWorker thread) ────────────────────────────────
    def put_frame(self, frame) -> None:
        with self._lock:
            if isinstance(frame, bytes):
                self._jpeg = frame
                self._raw_frame = None
            else:
                self._raw_frame = frame
                self._jpeg = b""

    def put_latest_bounding_box(self, boxes: list) -> None:
        with self._lock:
            self._latest_bounding_box = boxes

    def put_telemetry(self, data: dict) -> None:
        with self._lock:
            self._telemetry.update(data)

    # ── Read (called by Flask route threads) ─────────────────────────────────
    def get_frame_and_boxes(self) -> tuple[Optional[np.ndarray], bytes, list]:
        with self._lock:
            # Return copy of raw frame, jpeg bytes, and copy of latest boxes
            return (
                self._raw_frame.copy() if self._raw_frame is not None else None,
                self._jpeg,
                list(self._latest_bounding_box)
            )

    def get_telemetry(self) -> dict:
        with self._lock:
            return dict(self._telemetry)


# Instantiate the global shared buffer
frame_buffer = FrameBuffer()


# ─────────────────────────────────────────────────────────────────────────────
# HARDWARE TELEMETRY STORE  (ESP32-S3 sensor data — thread-safe)
# ─────────────────────────────────────────────────────────────────────────────
class HardwareTelemetry:
    """
    Thread-safe store for real-time sensor readings pushed by the ESP32-S3
    via POST /api/telemetry.

    Expected fields from the ESP32-S3 payload:
        distance       (float)  — ultrasonic distance in cm
        fire_intensity (int)    — IR/analogue fire sensor raw value
        gas_level      (int)    — MQ-series gas sensor raw value
        fire_detected  (bool)   — firmware-level fire flag
        gas_leak       (bool)   — firmware-level gas-leak flag
    """

    _DEFAULTS: dict = {
        "distance":       None,   # cm — None until first reading arrives
        "fire_intensity": None,
        "gas_level":      None,
        "fire_detected":  False,
        "gas_leak":       False,
        "flame_l2":       0,
        "flame_l1":       0,
        "flame_c":        0,
        "flame_r1":       0,
        "flame_r2":       0,
        "last_updated":   None,   # ISO-8601 timestamp of most recent POST
    }

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict = dict(self._DEFAULTS)

    def update(self, payload: dict) -> None:
        """
        Merge validated ESP32-S3 payload into the store.
        Unknown keys are ignored; missing keys retain their previous value.
        """
        allowed = {
            "distance", "fire_intensity", "gas_level",
            "fire_detected", "gas_leak",
            "flame_l2", "flame_l1", "flame_c", "flame_r1", "flame_r2",
        }
        with self._lock:
            for key in allowed:
                if key in payload:
                    self._data[key] = payload[key]
            self._data["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    def snapshot(self) -> dict:
        """Return a shallow copy of the current sensor readings."""
        with self._lock:
            return dict(self._data)


# Instantiate the global hardware telemetry store
hardware_telemetry = HardwareTelemetry()

# ── Telegram alert state ─────────────────────────────────────────────────────
# _last_alert_time is updated inside _telegram_lock so that rapid concurrent
# frame callbacks can never race and double-send an alert.
_telegram_lock:     threading.Lock  = threading.Lock()
_last_alert_time:   float           = 0.0   # epoch seconds of the last alert sent


# ─────────────────────────────────────────────────────────────────────────────
# ROVER CONTROL STATE  (reverse telemetry — commands piggybacked onto
# the telemetry ACK so the ESP32-S3 receives them without a second socket)
# ─────────────────────────────────────────────────────────────────────────────
class RoverControl:
    """
    Thread-safe store for the current rover drive mode and manual command.

    mode            str  — "AUTO"   : rover runs its on-board autonomous FSM
                         — "MANUAL" : rover obeys manual_command below
    manual_command  str  — FORWARD | BACKWARD | LEFT | RIGHT | STOP

    Both fields are returned in the 200 OK body of every POST /api/telemetry
    so the ESP32-S3 receives updated instructions on every sensor upload cycle
    with zero additional HTTP connections.
    """

    _VALID_MODES    = {"AUTO", "MANUAL"}
    _VALID_COMMANDS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP"}

    def __init__(self) -> None:
        self._lock    = threading.Lock()
        self._mode:    str = "AUTO"
        self._command: str = "STOP"

    def set_mode(self, mode: str) -> bool:
        """Apply mode if valid; return True on success."""
        mode = mode.upper()
        if mode not in self._VALID_MODES:
            return False
        with self._lock:
            self._mode = mode
            if mode == "AUTO":
                self._command = "STOP"   # reset command when returning to AUTO
        return True

    def set_command(self, command: str) -> bool:
        """Apply manual drive command if valid; return True on success."""
        command = command.upper()
        if command not in self._VALID_COMMANDS:
            return False
        with self._lock:
            self._command = command
        return True

    def snapshot(self) -> dict:
        """Return the current control state (safe to JSON-serialise)."""
        with self._lock:
            return {"mode": self._mode, "command": self._command}


# Instantiate the global rover control state
rover_control = RoverControl()

# Global reference to StreamWorker instance
worker: Optional[StreamWorker] = None

# ─────────────────────────────────────────────────────────────────────────────
# BLANK FRAME GENERATOR  (used when the stream is unavailable)
# ─────────────────────────────────────────────────────────────────────────────
def _make_disconnected_frame(message: str = "STREAM DISCONNECTED") -> bytes:
    """
    Generate a styled 640×480 error frame encoded as JPEG bytes.
    Drawn entirely with OpenCV — no external assets required.
    """
    h, w = 480, 640
    frame = np.full((h, w, 3), BGR_DARK, dtype=np.uint8)

    # Decorative border
    cv2.rectangle(frame, (4, 4), (w - 5, h - 5), BGR_RED, 1)
    cv2.rectangle(frame, (10, 10), (w - 11, h - 11), BGR_RED, 1)

    # Corner accent marks
    for (x1, y1, x2, y2) in [(10, 10, 40, 10), (10, 10, 10, 40),
                               (w-40, 10, w-10, 10), (w-10, 10, w-10, 40),
                               (10, h-10, 40, h-10), (10, h-40, 10, h-10),
                               (w-40, h-10, w-10, h-10), (w-10, h-40, w-10, h-10)]:
        cv2.line(frame, (x1, y1), (x2, y2), BGR_RED, 2)

    # Warning icon (triangle outline)
    pts = np.array([[w // 2, 120], [w // 2 - 60, 210], [w // 2 + 60, 210]], np.int32)
    cv2.polylines(frame, [pts], isClosed=True, color=BGR_RED, thickness=2)
    cv2.putText(frame, "!", (w // 2 - 10, 200),
                cv2.FONT_HERSHEY_DUPLEX, 1.8, BGR_RED, 2, cv2.LINE_AA)

    # Main message
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, _), _ = cv2.getTextSize(message, font, 0.75, 2)
    cv2.putText(frame, message, ((w - tw) // 2, 270),
                font, 0.75, BGR_RED, 2, cv2.LINE_AA)

    # Sub-message
    sub = "Attempting to reconnect to ESP32-CAM..."
    (sw, _), _ = cv2.getTextSize(sub, font, 0.45, 1)
    cv2.putText(frame, sub, ((w - sw) // 2, 310),
                font, 0.45, BGR_AMBER, 1, cv2.LINE_AA)

    # Timestamp
    ts = time.strftime("%H:%M:%S")
    cv2.putText(frame, f"LOCAL TIME  {ts}", (20, h - 20),
                font, 0.4, BGR_CYAN, 1, cv2.LINE_AA)

    # Autonix watermark
    cv2.putText(frame, "Autonix", (w - 120, h - 20),
                font, 0.4, (40, 60, 80), 1, cv2.LINE_AA)

    _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return jpeg.tobytes()


# ─────────────────────────────────────────────────────────────────────────────
# HUD DRAWING UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def _draw_hud_overlay(frame: np.ndarray) -> np.ndarray:
    """
    Render a lightweight HUD overlay onto the frame:
      • Corner decorations
      • REC indicator
      • Timestamp
      • Resolution stamp
    Returns the annotated frame (mutates in-place for speed).
    """
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # ── Corner brackets ───────────────────────────────────────────────────────
    bracket_len = 24
    bthick = 2
    corners = [(8, 8), (w - 8, 8), (8, h - 8), (w - 8, h - 8)]
    for (cx, cy) in corners:
        dx = 1 if cx < w // 2 else -1
        dy = 1 if cy < h // 2 else -1
        cv2.line(frame, (cx, cy), (cx + dx * bracket_len, cy), BGR_CYAN, bthick, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * bracket_len), BGR_CYAN, bthick, cv2.LINE_AA)

    # ── Crosshair at centre ───────────────────────────────────────────────────
    cx, cy = w // 2, h // 2
    gap = 16
    length = 22
    cv2.line(frame, (cx - gap - length, cy), (cx - gap, cy), BGR_CYAN, 1, cv2.LINE_AA)
    cv2.line(frame, (cx + gap, cy), (cx + gap + length, cy), BGR_CYAN, 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - gap - length), (cx, cy - gap), BGR_CYAN, 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy + gap), (cx, cy + gap + length), BGR_CYAN, 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 3, BGR_CYAN, 1, cv2.LINE_AA)

    # ── REC indicator (top-right) ─────────────────────────────────────────────
    ts = time.strftime("%H:%M:%S")
    cv2.circle(frame, (w - 70, 20), 5, BGR_RED, -1, cv2.LINE_AA)
    cv2.putText(frame, "REC", (w - 60, 25), font, 0.42, BGR_RED, 1, cv2.LINE_AA)

    # ── Timestamp (bottom-left) ────────────────────────────────────────────────
    cv2.putText(frame, ts, (12, h - 12), font, 0.42, BGR_CYAN, 1, cv2.LINE_AA)

    # ── Resolution stamp ───────────────────────────────────────────────────────
    cv2.putText(frame, f"{w}x{h}  30FPS", (12, 24), font, 0.38, BGR_CYAN, 1, cv2.LINE_AA)

    return frame


def _draw_fire_detection(
    frame: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    confidence: float,
    threat_level: float = 0.0,
) -> np.ndarray:
    """
    Draw a red bounding box and detection label onto the frame.
    Matches the style shown in the frontend reference image, but dynamically
    adjusts label placement to prevent overlap on small bounding boxes.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    conf_pct = int(confidence * 100)
    threat_pct = int(round(threat_level))

    # Clamp coordinates to frame boundaries
    h, w = frame.shape[:2]
    x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w - 1))
    y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h - 1))

    # ── Outer glow effect (thicker, lighter rect) ─────────────────────────────
    cv2.rectangle(frame, (max(0, x1 - 2), max(0, y1 - 2)), (min(w - 1, x2 + 2), min(h - 1, y2 + 2)),
                  (0, 0, 180), 2, cv2.LINE_AA)

    # ── Main bounding box (red, solid) ────────────────────────────────────────
    cv2.rectangle(frame, (x1, y1), (x2, y2), BGR_RED, 2, cv2.LINE_AA)

    # ── Corner accents ────────────────────────────────────────────────────────
    ca_len = min(14, max(4, int((x2 - x1) / 4)))
    for (px, py, dx, dy) in [
        (x1, y1,  1,  1), (x2, y1, -1,  1),
        (x1, y2,  1, -1), (x2, y2, -1, -1),
    ]:
        cv2.line(frame, (px, py), (px + dx * ca_len, py), BGR_RED, 3, cv2.LINE_AA)
        cv2.line(frame, (px, py), (px, py + dy * ca_len), BGR_RED, 3, cv2.LINE_AA)

    box_height = y2 - y1
    if box_height < 65:
        # Compact single-label mode to avoid overlapping banners on small boxes
        label = f" FIRE: {conf_pct}% | THREAT: {threat_pct}%"
        (lw, lh), _ = cv2.getTextSize(label, font, 0.45, 1)
        lbl_y = max(y1 - 4, lh + 6)
        cv2.rectangle(frame, (x1, lbl_y - lh - 4), (x1 + lw + 4, lbl_y + 2), BGR_RED, -1)
        cv2.putText(frame, label, (x1 + 2, lbl_y - 2), font, 0.45, BGR_WHITE, 1, cv2.LINE_AA)
    else:
        # Standard double-label mode
        label = f"  FIRE DETECTED: {conf_pct}%"
        (lw, lh), _ = cv2.getTextSize(label, font, 0.55, 2)
        lbl_y = max(y1 - 4, lh + 8)
        cv2.rectangle(frame, (x1, lbl_y - lh - 6), (x1 + lw + 4, lbl_y + 2),
                      BGR_RED, -1)
        cv2.putText(frame, label, (x1 + 2, lbl_y - 2),
                      font, 0.55, BGR_WHITE, 2, cv2.LINE_AA)

        banner = f"  THREAT: {threat_pct}% (Size) | CONF: {conf_pct}%"
        (bw, bh), _ = cv2.getTextSize(banner, font, 0.5, 1)
        by = y2
        cv2.rectangle(frame, (x1, by), (x1 + bw + 4, by + bh + 8), BGR_RED, -1)
        cv2.putText(frame, banner, (x1 + 2, by + bh + 4),
                    font, 0.5, BGR_WHITE, 1, cv2.LINE_AA)

    return frame


def _detect_flames_opencv(frame: np.ndarray) -> list:
    """
    Detects flame-like regions using HSV color and brightness thresholding.
    Returns a list of (x1, y1, x2, y2, confidence).
    """
    boxes = []
    if frame is None:
        return boxes
    try:
        # Apply a Gaussian blur to smooth out high-frequency noise and JPEG compression artifacts
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        
        # 1. Warm flame mask: strict Hue, moderate-high Saturation (>= 100), high Value (>= 180)
        # Tightened Hue range to [0, 20] to target red/orange/yellow fire and omit pinks/magentas (160-180)
        lower_warm = np.array([0, 100, 180], dtype=np.uint8)
        upper_warm = np.array([20, 255, 255], dtype=np.uint8)
        mask_warm = cv2.inRange(hsv, lower_warm, upper_warm)
        
        # 2. Bright core mask: very high brightness, lower saturation (flame center)
        lower_core = np.array([0, 0, 230], dtype=np.uint8)
        upper_core = np.array([180, 100, 255], dtype=np.uint8)
        mask_core = cv2.inRange(hsv, lower_core, upper_core)
        
        # 3. Restrict bright cores to be near warm regions to filter out neutral white reflections
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        dilated_warm = cv2.dilate(mask_warm, dilate_kernel, iterations=2)
        valid_core = cv2.bitwise_and(mask_core, dilated_warm)
        
        # Combine warm envelope and adjacent bright cores
        mask = cv2.bitwise_or(mask_warm, valid_core)
        
        # Morphological operations to clean up noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Scale minimum area based on frame resolution
        frame_area = frame.shape[0] * frame.shape[1]
        # Minimum area set to at least 40 pixels (e.g. 150 for 640x480, 40 for 320x240) to filter small noise
        scaled_min_area = max(40, int((frame_area / 307200.0) * 150))

        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Filter by contour area
            if scaled_min_area < area < 20000:
                x, y, gw, gh = cv2.boundingRect(cnt)
                
                # Filter out tiny bounding boxes to prevent visual glitches
                if gw < 15 or gh < 15:
                    continue
                    
                aspect_ratio = gh / float(gw)
                if 0.3 < aspect_ratio < 4.0:
                    # VALIDATION: Ensure the warm contour overlaps with the active bright/saturated fire core (valid_core)
                    cnt_mask = np.zeros(mask.shape, dtype=np.uint8)
                    cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
                    overlap = cv2.bitwise_and(cnt_mask, valid_core)
                    
                    if cv2.countNonZero(overlap) > 0:
                        # Assign confidence based on brightness/area
                        confidence = 0.85
                        boxes.append((x, y, x + gw, y + gh, confidence))
    except Exception as e:
        log.warning(f"OpenCV flame detection error: {e}")
        
    return boxes


# ─────────────────────────────────────────────────────────────────────────────
# YOLO MODEL LOADER
# ─────────────────────────────────────────────────────────────────────────────
def _load_model() -> Optional[YOLO]:
    """
    Load and warm-up the YOLOv8 model.
    Returns the model object or None if loading fails.
    """
    try:
        # Monkey-patch torch.load to default weights_only=False for PyTorch 2.6+ compatibility
        try:
            import torch
            orig_load = torch.load
            def custom_load(*args, **kwargs):
                kwargs["weights_only"] = False
                return orig_load(*args, **kwargs)
            torch.load = custom_load
        except Exception as patch_err:
            log.warning(f"Could not patch torch.load: {patch_err}")

        log.info(f"Loading YOLO model from '{MODEL_PATH}' …")
        model = YOLO(MODEL_PATH)

        # Warm-up inference on a blank frame so the first real frame is fast
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        model(dummy, verbose=False)
        log.info("✔  YOLO model loaded and warmed up successfully.")
        return model
    except Exception as exc:
        log.error(f"✘  Failed to load YOLO model: {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# TELEGRAM ALERT DISPATCHER  (runs in a daemon thread — never blocks the stream)
# ─────────────────────────────────────────────────────────────────────────────
def dispatch_telegram_alerts(source: str) -> None:
    """
    Thread-safe, non-blocking dispatcher for Telegram alerts (text and photo).
    Triggers immediately on fire detection with a cooldown to prevent spam.
    """
    global _last_alert_time, _last_msg_alert_time
    now = time.time()
    
    with _telegram_lock:
        if now - _last_alert_time < TELEGRAM_ALERT_COOLDOWN:
            return
        _last_alert_time = now
        _last_msg_alert_time = now

    def worker():
        # 1. Send the instant text alert first (tiny payload, instant delivery)
        api_url_text = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        text_message = f"🚨 AUTONIX CRITICAL ALERT: Fire Detected by {source}!"
        try:
            resp_text = requests.post(
                api_url_text,
                json={"chat_id": TELEGRAM_CHAT_ID, "text": text_message},
                timeout=10,
            )
            if resp_text.ok:
                log.info("✔ Telegram instant text alert sent successfully.")
            else:
                log.warning("Telegram instant text alert rejected: %s", resp_text.text[:160])
        except Exception as e:
            log.error("Failed to send Telegram instant text alert: %s", e)

        # 2. Get the latest frame and boxes from the frame buffer for the photo alert
        raw_frame, jpeg_bytes, current_boxes = frame_buffer.get_frame_and_boxes()
        
        photo_bytes = None
        if raw_frame is not None:
            try:
                alert_frame = raw_frame.copy()
                for box_info in current_boxes:
                    if len(box_info) == 6:
                        x1, y1, x2, y2, conf, threat = box_info
                    else:
                        x1, y1, x2, y2, conf = box_info
                        threat = 0.0
                    alert_frame = _draw_fire_detection(alert_frame, x1, y1, x2, y2, conf, threat)
                alert_frame = _draw_hud_overlay(alert_frame)
                
                _, jpeg_encoded = cv2.imencode(
                    ".jpg", alert_frame,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
                photo_bytes = jpeg_encoded.tobytes()
            except Exception as e:
                log.error("Failed to annotate alert frame: %s", e)
        
        if photo_bytes is None and jpeg_bytes:
            photo_bytes = jpeg_bytes

        if photo_bytes:
            api_url_photo = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
            caption = (
                f"🚨 Autonix CRITICAL ALERT: Fire Detected by {source}!\n"
                f"Please check the dashboard immediately."
            )
            try:
                resp_photo = requests.post(
                    api_url_photo,
                    data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption},
                    files={"photo": ("alert.jpg", photo_bytes, "image/jpeg")},
                    timeout=15,
                )
                if resp_photo.ok:
                    log.info("✔ Telegram fire-alert photo sent (HTTP %s).", resp_photo.status_code)
                else:
                    log.warning("Telegram alert photo rejected — HTTP %s: %s", resp_photo.status_code, resp_photo.text[:160])
            except Exception as exc:
                log.error("Telegram alert photo dispatch error: %s", exc)

    threading.Thread(target=worker, daemon=True, name="TelegramAlertDispatcherWorker").start()
    log.info("Telegram alert worker thread dispatched (cooldown of %.0fs active).", TELEGRAM_ALERT_COOLDOWN)


# ─────────────────────────────────────────────────────────────────────────────
# STREAM WORKER  (background thread)
# ─────────────────────────────────────────────────────────────────────────────
class StreamWorker(threading.Thread):
    """
    Continuously pulls raw frames from the ESP32-CAM MJPEG stream,
    runs YOLOv8 inference, draws HUD overlays and bounding boxes,
    then writes the encoded JPEG + telemetry into the global FrameBuffer.

    On stream failure the thread:
      1. Writes a STREAM DISCONNECTED placeholder frame.
      2. Waits RECONNECT_DELAY seconds.
      3. Attempts to reconnect — indefinitely, without crashing.
    """

    def __init__(self, model: Optional[YOLO]) -> None:
        super().__init__(name="StreamWorker", daemon=True)
        self._model = model
        self._stop_event = threading.Event()
        self._consecutive_fire_frames = 0
    def __init__(self, model: Optional[YOLO]) -> None:
        super().__init__(name="StreamWorker", daemon=True)
        self._model = model
        self._stop_event = threading.Event()
        self._consecutive_fire_frames = 0
        self._frame_capture_count = 0
        
        # Camera source switching variables
        self._source_lock = threading.Lock()
        self._camera_source = "esp32"  # "esp32" or "laptop"
        self._source_changed = False
        
        # Decoupled YOLO thread variables
        self._yolo_lock = threading.Lock()
        self._latest_raw_frame = None
        self._latest_boxes = []  # List of (x1, y1, x2, y2, conf, threat)
        self._latest_telemetry = {
            "fire_detected": False,
            "confidence":    0,
            "visual_threat_level": 0,
        }
        log.info("StreamWorker initialised.")

    # ── Public control API ────────────────────────────────────────────────────
    def stop(self) -> None:
        self._stop_event.set()

    def switch_source(self, source: str) -> None:
        with self._source_lock:
            if source in ["esp32", "laptop"]:
                if self._camera_source != source:
                    self._camera_source = source
                    self._source_changed = True
                    log.info(f"StreamWorker camera source switch queued to: {source}")

    # ── Internal helpers ──────────────────────────────────────────────────────
    def _yolo_loop(self) -> None:
        """Continuously runs YOLO inference on the latest raw frame."""
        if self._model is None:
            return

        while not self._stop_event.is_set():
            # Get the latest raw frame
            frame = None
            with self._yolo_lock:
                if self._latest_raw_frame is not None:
                    frame = self._latest_raw_frame.copy()
                    # Clear it so we don't process the exact same frame again
                    self._latest_raw_frame = None

            if frame is None:
                time.sleep(0.01)
                continue

            try:
                # Apply fast sharpening if source is ESP32-CAM to recover edges from the blurry stream
                yolo_input_frame = frame
                with self._source_lock:
                    source = self._camera_source
                if source == "esp32":
                    sharpen_kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
                    yolo_input_frame = cv2.filter2D(frame, -1, sharpen_kernel)

                results = self._model.predict(source=yolo_input_frame, verbose=False, conf=CONFIDENCE_THRESHOLD)
                new_boxes = []
                fire_in_frame = False
                max_conf = 0.0
                max_threat = 0.0
                best_box = None
                frame_height, frame_width = frame.shape[:2]

                for result in results:
                    boxes = result.boxes
                    if boxes is None:
                        continue
                    for box in boxes:
                        cls_id = int(box.cls[0].item())
                        if cls_id not in FIRE_CLASS_IDS:
                            continue

                        conf = float(box.conf[0].item())
                        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                        w = x2 - x1
                        h = y2 - y1
                        threat = ((w * h) / (frame_width * frame_height)) * 100
                        new_boxes.append((x1, y1, x2, y2, conf, threat))

                        # Flag fire in frame if confidence >= 40%
                        if conf >= 0.40:
                            fire_in_frame = True
                            if conf > max_conf:
                                max_conf = conf
                                best_box = (x1, y1, x2, y2)
                            if threat > max_threat:
                                max_threat = threat

                # OpenCV flame detection fallback (for lighter flames / real fire demo)
                cv_boxes = _detect_flames_opencv(yolo_input_frame)
                for (x1, y1, x2, y2, conf) in cv_boxes:
                    w = x2 - x1
                    h = y2 - y1
                    threat = ((w * h) / (frame_width * frame_height)) * 100
                    new_boxes.append((x1, y1, x2, y2, conf, threat))
                    if conf >= 0.40:
                        fire_in_frame = True
                        if conf > max_conf:
                            max_conf = conf
                            best_box = (x1, y1, x2, y2)
                        if threat > max_threat:
                            max_threat = threat

                if fire_in_frame:
                    self._consecutive_fire_frames += 1
                else:
                    self._consecutive_fire_frames = 0

                # Calculate fire_direction
                fire_direction = 0
                if best_box is not None:
                    bx1, by1, bx2, by2 = best_box
                    center_x = bx1 + (bx2 - bx1) / 2.0
                    if center_x < frame_width / 3.0:
                        fire_direction = -1
                    elif center_x > 2.0 * frame_width / 3.0:
                        fire_direction = 1
                    else:
                        fire_direction = 0

                cam_fire_detected = (self._consecutive_fire_frames >= 1)
                if cam_fire_detected:
                    dispatch_telegram_alerts("Cyber-Vision System")

                # Update shared variables
                with self._yolo_lock:
                    self._latest_boxes = new_boxes
                    self._latest_telemetry = {
                        "fire_detected": cam_fire_detected,
                        "confidence":    int(max_conf * 100),
                        "visual_threat_level": int(round(max_threat)),
                        "fire_direction": fire_direction,
                    }
            except Exception as exc:
                log.warning(f"YOLO thread inference error: {exc}")
                time.sleep(0.01)

    def _run_inference(self, frame: np.ndarray) -> tuple[np.ndarray, list, dict]:
        """
        Passes the current frame to the YOLO thread and returns the latest boxes and telemetry.
        """
        with self._yolo_lock:
            self._latest_raw_frame = frame

        with self._yolo_lock:
            current_boxes = list(self._latest_boxes)
            current_telemetry = dict(self._latest_telemetry)

        # Do NOT draw boxes here, draw them in the generator!
        return frame, current_boxes, current_telemetry

    def _encode_frame(self, frame: np.ndarray) -> bytes:
        """Encode an OpenCV BGR frame to JPEG bytes."""
        _, jpeg = cv2.imencode(
            ".jpg", frame,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        )
        return jpeg.tobytes()

    # ── Main loop ─────────────────────────────────────────────────────────────
    def run(self) -> None:
        # Start companion YOLO thread
        threading.Thread(target=self._yolo_loop, daemon=True, name="YoloInferenceWorker").start()
        log.info("Companion YOLO inference worker thread started.")
        
        while not self._stop_event.is_set():
            switched = self._stream_session()
            if not switched:
                # Sleep RECONNECT_DELAY, checking for source change every 100ms
                sleep_start = time.time()
                while time.time() - sleep_start < RECONNECT_DELAY:
                    with self._source_lock:
                        if self._source_changed:
                            break
                    time.sleep(0.1)

    def _stream_session(self) -> bool:
        """
        One "session" of streaming: open the configured camera source, read frames
        until it breaks or is switched, then return.
        
        Returns True if session ended due to source switch (instant reconnect),
        False if ended due to connection failure (needs delay before retry).
        """
        with self._source_lock:
            source = self._camera_source
            self._source_changed = False

        if source == "esp32":
            # Extract host and port to check reachability before calling connection
            import urllib.parse
            try:
                parsed = urllib.parse.urlparse(ESP32_URL)
                host = parsed.hostname
                port = parsed.port or (443 if parsed.scheme == "https" else 80)
                log.info(f"Pinging ESP32-CAM at {host}:{port} to check reachability...")
                with socket.create_connection((host, port), timeout=1.0) as s:
                    pass
            except Exception as e:
                log.warning(f"ESP32-CAM at {ESP32_URL} is unreachable ({e}). Skipping connection to prevent thread hang.")
                self._serve_disconnected()
                return False

            # Custom HTTP MJPEG reader using requests to support strict timeouts and avoid FFmpeg hangs
            try:
                log.info(f"Connecting to ESP32-CAM stream via HTTP at {ESP32_URL} …")
                resp = requests.get(ESP32_URL, stream=True, timeout=3.0)
                if resp.status_code != 200:
                    log.warning(f"ESP32-CAM stream returned status {resp.status_code}")
                    self._serve_disconnected()
                    return False
                
                log.info("✔ ESP32-CAM stream connected successfully.")
                frame_buffer.put_telemetry({
                    "system_status":   "ONLINE",
                    "radar":           "LOCKED" if self._latest_telemetry["fire_detected"] else "SCANNING",
                    "stream_ok":       True,
                })

                bytes_buffer = bytes()
                for chunk in resp.iter_content(chunk_size=4096):
                    if self._stop_event.is_set():
                        break
                    
                    # Check if source switched
                    with self._source_lock:
                        if self._source_changed:
                            log.info("Camera source switch detected. Closing HTTP stream...")
                            resp.close()
                            return True
                    
                    bytes_buffer += chunk
                    a = bytes_buffer.find(b'\xff\xd8') # JPEG SOI
                    b = bytes_buffer.find(b'\xff\xd9') # JPEG EOI
                    if a != -1 and b != -1 and a < b:
                        jpg_bytes = bytes_buffer[a:b+2]
                        bytes_buffer = bytes_buffer[b+2:]
                        
                        frame = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if frame is not None:
                            # AI inference (does not draw boxes, just gets boxes & telemetry)
                            raw_frame, current_boxes, inf_telem = self._run_inference(frame)

                            # Publish raw frame and latest boxes
                            frame_buffer.put_frame(raw_frame)
                            frame_buffer.put_latest_bounding_box(current_boxes)

                            # Trigger Telegram alerts if fire detected
                            if inf_telem["fire_detected"]:
                                dispatch_telegram_alerts("Cyber-Vision System")

                            # Build full telemetry snapshot
                            fire    = inf_telem["fire_detected"]
                            conf    = inf_telem["confidence"]
                            threat  = inf_telem.get("visual_threat_level", 0)
                            direction = inf_telem.get("fire_direction", 0)
                            telem   = {
                                "fire_detected":   fire,
                                "confidence":      conf,
                                "visual_threat_level": threat,
                                "fire_direction":  direction,
                                "system_status":   "ONLINE",
                                "radar":           "LOCKED" if fire else "SCANNING",
                                "acoustic_weapon": "ACTIVE" if fire else "STANDBY",
                                "stream_ok":       True,
                            }
                            frame_buffer.put_telemetry(telem)
                
                resp.close()
                log.info("HTTP stream connection closed cleanly.")
                self._serve_disconnected()
                return False
            except Exception as e:
                log.warning(f"HTTP stream reading error: {e}")
                self._serve_disconnected()
                return False
        else:
            url_or_id = 0
            log.info("Connecting to Laptop built-in webcam (cv2.VideoCapture(0)) …")
            cap = cv2.VideoCapture(url_or_id)

            if not cap.isOpened():
                log.warning(f"Could not open camera source '{source}' — will retry.")
                self._serve_disconnected()
                return False

            log.info(f"✔ Camera source '{source}' connected successfully.")
            frame_buffer.put_telemetry({
                "system_status":   "ONLINE",
                "radar":           "LOCKED" if self._latest_telemetry["fire_detected"] else "SCANNING",
                "stream_ok":       True,
            })

            empty_reads = 0

            # ── Frame loop (local camera) ─────────────────────────────────────────
            while not self._stop_event.is_set():
                # Check if source was switched
                with self._source_lock:
                    if self._source_changed:
                        log.info("Camera source switch detected in stream loop. Releasing capture...")
                        cap.release()
                        return True

                ret, frame = cap.read()

                # Handle empty / corrupt reads
                if not ret or frame is None:
                    empty_reads += 1
                    log.debug(f"Empty read #{empty_reads}")
                    if empty_reads >= MAX_EMPTY_READS:
                        log.warning("Too many empty reads — stream assumed broken.")
                        break
                    time.sleep(0.05)
                    continue

                empty_reads = 0  # reset on good frame

                # AI inference (does not draw boxes, just gets boxes & telemetry)
                raw_frame, current_boxes, inf_telem = self._run_inference(frame)

                # Publish raw frame and latest boxes
                frame_buffer.put_frame(raw_frame)
                frame_buffer.put_latest_bounding_box(current_boxes)

                # Trigger Telegram alerts if fire detected
                if inf_telem["fire_detected"]:
                    dispatch_telegram_alerts("Cyber-Vision System")

                # Build full telemetry snapshot
                fire    = inf_telem["fire_detected"]
                conf    = inf_telem["confidence"]
                threat  = inf_telem.get("visual_threat_level", 0)
                direction = inf_telem.get("fire_direction", 0)
                telem   = {
                    "fire_detected":   fire,
                    "confidence":      conf,
                    "visual_threat_level": threat,
                    "fire_direction":  direction,
                    "system_status":   "ONLINE",
                    "radar":           "LOCKED" if fire else "SCANNING",
                    "acoustic_weapon": "ACTIVE" if fire else "STANDBY",
                    "stream_ok":       True,
                }
                frame_buffer.put_telemetry(telem)

            cap.release()
            log.info("Stream session ended.")
            self._serve_disconnected()
            return False

    def _serve_disconnected(self) -> None:
        """Push a styled error frame + degraded telemetry into the buffer."""
        frame_buffer.put_frame(_make_disconnected_frame())
        frame_buffer.put_telemetry({
            "fire_detected":   False,
            "confidence":      0,
            "visual_threat_level": 0,
            "fire_direction":  0,
            "system_status":   "STREAM ERROR",
            "radar":           "OFFLINE",
            "acoustic_weapon": "STANDBY",
            "stream_ok":       False,
        })


# ─────────────────────────────────────────────────────────────────────────────
# FLASK APPLICATION
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="../", static_url_path="")

# Allow any origin — tighten in production to your dashboard's origin
CORS(app, resources={r"/*": {"origins": "*"}})


# ── Route: POST /api/switch_camera ──────────────────────────────────────────
@app.route("/api/switch_camera", methods=["POST"])
def api_switch_camera() -> Response:
    """
    Switch camera source dynamically.
    Payload: { "source": "esp32" | "laptop" }
    """
    payload = request.get_json(silent=True)
    if payload is None or "source" not in payload:
        return jsonify({"error": "Invalid or missing JSON payload"}), 400

    source = payload["source"]
    if source not in ["esp32", "laptop"]:
        return jsonify({"error": "Invalid camera source. Use 'esp32' or 'laptop'."}), 400

    if worker is not None:
        worker.switch_source(source)
        return jsonify({"status": "success", "source": source}), 200
    else:
        return jsonify({"error": "StreamWorker background thread is offline."}), 500


# ── Route: /video_feed ────────────────────────────────────────────────────────
@app.route("/video_feed")
def video_feed() -> Response:
    """
    Server-Sent MJPEG stream.

    Consumed by the frontend as:
        <img src="http://<server>:5000/video_feed" />

    The multipart boundary keeps the connection alive and pushes a new JPEG
    every time a frame is available.
    """
    def generate():
        boundary = b"--frame\r\n"
        header   = b"Content-Type: image/jpeg\r\n\r\n"
        while True:
            raw_frame, jpeg, boxes = frame_buffer.get_frame_and_boxes()
            if raw_frame is not None:
                # Draw the latest bounding boxes on the frame
                for box_info in boxes:
                    if len(box_info) == 6:
                        x1, y1, x2, y2, conf, threat = box_info
                    else:
                        x1, y1, x2, y2, conf = box_info
                        threat = 0.0
                    raw_frame = _draw_fire_detection(raw_frame, x1, y1, x2, y2, conf, threat)
                
                # Draw HUD overlay (always on top of the bounding boxes)
                raw_frame = _draw_hud_overlay(raw_frame)
                
                # Encode the resulting frame as JPEG
                _, encoded_jpeg = cv2.imencode(
                    ".jpg", raw_frame,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
                )
                yield boundary + header + encoded_jpeg.tobytes() + b"\r\n"
            elif jpeg:
                yield boundary + header + jpeg + b"\r\n"
            else:
                # Buffer not yet populated; send a brief placeholder
                yield boundary + header + _make_disconnected_frame("INITIALISING…") + b"\r\n"
            time.sleep(0.033)   # ~30 fps cap on the streaming side

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            # Prevent any proxy/browser from caching the stream
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma":        "no-cache",
            "Expires":       "0",
        },
    )


# ── Route: POST /api/telemetry ───────────────────────────────────────────────
@app.route("/api/telemetry", methods=["POST"])
def api_telemetry_ingest() -> Response:
    """
    Receives real-time Wi-Fi telemetry pushed by the ESP32-S3 over HTTP.

    Expected JSON body (all fields optional; missing fields are ignored):
    {
        "distance":       <float>,   // ultrasonic distance in cm
        "fire_intensity": <int>,     // IR/analogue fire sensor ADC value
        "gas_level":      <int>,     // MQ-series gas sensor ADC value
        "fire_detected":  <bool>,    // firmware-level fire flag
        "gas_leak":       <bool>     // firmware-level gas-leak flag
    }

    Returns HTTP 200 on success, 400 on bad/missing JSON.
    """
    payload = request.get_json(silent=True)
    if payload is None:
        log.warning("/api/telemetry — received non-JSON or empty body")
        return jsonify({"error": "Invalid or missing JSON body"}), 400

    hardware_telemetry.update(payload)
    log.debug("/api/telemetry — updated: %s", payload)

    # Trigger Telegram alert immediately if hardware sensors detect fire
    if payload.get("fire_detected"):
        dispatch_telegram_alerts("Hardware Sensors")

    # ── Piggyback the current rover control state onto the ACK ─────────────
    # The ESP32-S3 reads this JSON response after every POST and switches
    # between autonomous and manual-drive mode without an extra request.
    yolo_telem = frame_buffer.get_telemetry()
    cam_fire_detected = yolo_telem.get("fire_detected", False)
    fire_direction = yolo_telem.get("fire_direction", 0)

    ctrl = rover_control.snapshot()
    return jsonify({
        "status": "success",
        "mode": ctrl["mode"].lower(),
        "command": ctrl["command"],
        "cam_fire_detected": cam_fire_detected,
        "fire_direction": fire_direction
    }), 200


# ── Route: GET /api/status ───────────────────────────────────────────────────
@app.route("/api/status")
def api_status() -> Response:
    """
    Returns a merged JSON snapshot of the current system telemetry.

    The response combines:
      • Vision/YOLO data from the FrameBuffer (fire confidence, stream health)
      • Live sensor data from the HardwareTelemetry store (ESP32-S3 readings)

    Hardware sensor fields take precedence for overlapping keys (e.g.
    fire_detected) so that the physical sensor is always authoritative.

    Example response:
    {
        "fire_detected":   true,
        "confidence":      95,
        "system_status":   "ONLINE",
        "radar":           "LOCKED",
        "acoustic_weapon": "ACTIVE",
        "motor_speed":     0,
        "target_distance": "--",
        "stream_ok":       true,
        "distance":        42.7,
        "fire_intensity":  312,
        "gas_level":       198,
        "gas_leak":        false,
        "last_updated":    "2025-01-01T12:00:00"
    }
    """
    # Start with YOLO / stream telemetry …
    data = frame_buffer.get_telemetry()
    cam_fire_detected = data.get("fire_detected", False)
    # … then overlay live hardware sensor readings (hardware is authoritative)
    data.update(hardware_telemetry.snapshot())
    # … and include the current rover control state (mode, command)
    data.update(rover_control.snapshot())

    # Preserve/add cam_fire_detected explicitly
    data["cam_fire_detected"] = cam_fire_detected

    resp = jsonify(data)
    resp.headers["Cache-Control"] = "no-cache"
    return resp


# ── Route: POST /api/command ────────────────────────────────────────────
@app.route("/api/command", methods=["POST"])
def api_command() -> Response:
    """
    Accept a mode change or manual drive command from the remote dashboard.

    Accepted payload fields (all optional, at least one required):
        { "mode": "MANUAL" }              — activate manual drive
        { "mode": "AUTO"   }              — return to autonomous mode
        { "command": "FORWARD" }          — set manual drive direction
        { "mode": "MANUAL", "command": "LEFT" }
    """
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Invalid or missing JSON body"}), 400

    errors = []
    if "mode" in payload:
        if not rover_control.set_mode(payload["mode"]):
            errors.append(f"Invalid mode '{payload['mode']}' — must be AUTO or MANUAL")
    if "command" in payload:
        if not rover_control.set_command(payload["command"]):
            errors.append(f"Invalid command '{payload['command']}' — must be FORWARD/BACKWARD/LEFT/RIGHT/STOP")

    if errors:
        return jsonify({"error": errors}), 422

    ctrl = rover_control.snapshot()
    log.info("/api/command — rover state: %s", ctrl)
    return jsonify({"status": "ok", **ctrl}), 200


# ── Route: GET /remote ─────────────────────────────────────────────────
@app.route("/remote")
def remote_control() -> Response:
    """
    Serve a fully self-contained, mobile-responsive tactical controller.
    Forced landscape layout, detailed analog joystick and action clusters,
    plus real-time telemetry polling on a retro-futuristic CRT screen.
    """
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<title>Autonix Rugged Handheld Controller</title>
<style>
  * {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
    -webkit-tap-highlight-color: transparent;
    font-family: 'Consolas', 'Courier New', Courier, monospace, system-ui;
  }
  body {
    background: #06080b;
    color: #fff;
    margin: 0;
    padding: 0;
    width: 100vw;
    height: 100dvh;            /* dvh: accounts for mobile URL-bar resize */
    min-height: 100svh;        /* svh: smallest viewport fallback */
    overflow: hidden;
    overscroll-behavior: none; /* Blocks pull-to-refresh rubber-band */
    display: flex;
    justify-content: center;
    align-items: center;
    user-select: none;
    -webkit-user-select: none;
    touch-action: none;
  }
  
  /* Landscape Force warning */
  .portrait-warning {
    display: none;
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background: #080a0f;
    z-index: 9999;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    padding: 24px;
    box-sizing: border-box;
  }
  .portrait-warning svg {
    width: 70px;
    height: 70px;
    fill: #ffaa00;
    margin-bottom: 20px;
    filter: drop-shadow(0 0 10px rgba(255, 170, 0, 0.5));
    animation: rotateDevice 2.2s infinite ease-in-out;
  }
  .portrait-warning h2 {
    font-size: 1.1rem;
    font-weight: 800;
    letter-spacing: 0.1em;
    color: #ffaa00;
    text-shadow: 0 0 8px rgba(255, 170, 0, 0.4);
    margin-bottom: 10px;
    text-transform: uppercase;
  }
  .portrait-warning p {
    font-size: 0.75rem;
    color: rgba(255,255,255,0.6);
    letter-spacing: 0.05em;
  }
  @keyframes rotateDevice {
    0% { transform: rotate(0deg); }
    50% { transform: rotate(-90deg); }
    100% { transform: rotate(0deg); }
  }
  
  @media (orientation: portrait) {
    .portrait-warning { display: flex; }
    .bezel-frame { display: none; }
  }
  
  /* Metallic Bezel Frame */
  .bezel-frame {
    display: flex;
    flex-direction: column;
    width: 96vw;
    height: 92vh;
    max-width: 1200px;
    max-height: 600px;
    background: linear-gradient(135deg, #444a54 0%, #292d35 50%, #15171a 100%);
    border: 8px solid #323740;
    border-radius: 24px;
    box-shadow: 
      inset 0 4px 6px rgba(255,255,255,0.15), 
      inset 0 -4px 6px rgba(0,0,0,0.6), 
      0 15px 35px rgba(0,0,0,0.8),
      0 0 0 2px #0c0d10;
    padding: 16px 16px 8px 16px;
    position: relative;
    overflow: hidden;
    justify-content: space-between;
    z-index: 1;
  }
  
  /* Screw heads on bezel */
  .screw-head {
    position: absolute;
    width: 12px;
    height: 12px;
    background: radial-gradient(circle at 35% 35%, #8c96a3, #4b525c 60%, #1d2024 90%);
    border-radius: 50%;
    box-shadow: inset 0 1px 1px rgba(255,255,255,0.4), 0 2px 3px rgba(0,0,0,0.6);
    z-index: 10;
  }
  .screw-head::before, .screw-head::after {
    content: '';
    position: absolute;
    background: #111;
    top: 50%; left: 50%;
    transform: translate(-50%, -50%);
  }
  .screw-head::before { width: 7px; height: 1.5px; }
  .screw-head::after { width: 1.5px; height: 7px; }
  .screw-head.tl { top: 10px; left: 10px; transform: rotate(15deg); }
  .screw-head.tr { top: 10px; right: 10px; transform: rotate(45deg); }
  .screw-head.bl { bottom: 35px; left: 10px; transform: rotate(115deg); }
  .screw-head.br { bottom: 35px; right: 10px; transform: rotate(70deg); }

  /* Carbon fiber faceplate */
  .faceplate {
    display: flex;
    flex: 1;
    width: 100%;
    background-color: #111215;
    background-image: 
      linear-gradient(45deg, #070709 25%, transparent 25%), 
      linear-gradient(-45deg, #070709 25%, transparent 25%), 
      linear-gradient(45deg, transparent 75%, #070709 75%), 
      linear-gradient(-45deg, transparent 75%, #070709 75%);
    background-size: 8px 8px;
    background-position: 0 0, 0 4px, 4px -4px, -4px 0px;
    border-radius: 14px;
    border: 3px solid #1a1c22;
    box-shadow: inset 0 0 20px rgba(0,0,0,0.85);
    gap: 12px;
    padding: 12px;
    position: relative;
    overflow: hidden;
  }
  
  /* Modular Panel Base */
  .panel {
    flex: 1;
    background: rgba(18, 20, 24, 0.88);
    border: 2px solid #282d38;
    border-radius: 10px;
    box-shadow: inset 0 0 12px rgba(0,0,0,0.7), 0 4px 6px rgba(0,0,0,0.4);
    position: relative;
    padding: 10px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    z-index: 2;
  }
  .left-panel { flex: 1.1; }
  .center-panel { flex: 1.3; }
  .right-panel { flex: 1.1; }

  /* Panel corner screws */
  .panel-screw {
    position: absolute;
    width: 6px;
    height: 6px;
    background: radial-gradient(circle at 35% 35%, #6e7582, #3c414a 60%, #15181c 90%);
    border-radius: 50%;
    box-shadow: inset 0 1px 1px rgba(255,255,255,0.3), 0 1px 2px rgba(0,0,0,0.7);
  }
  .panel-screw.tl { top: 5px; left: 5px; }
  .panel-screw.tr { top: 5px; right: 5px; }
  .panel-screw.bl { bottom: 5px; left: 5px; }
  .panel-screw.br { bottom: 5px; right: 5px; }

  .panel-title {
    font-size: 0.58rem;
    font-weight: 800;
    color: rgba(255,255,255,0.35);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    padding-bottom: 3px;
    width: 100%;
    text-align: center;
  }

  /* Lock Overlay (only on Left Panel) */
  .panel-lock-overlay {
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: rgba(4, 5, 8, 0.95);
    backdrop-filter: blur(4px);
    -webkit-backdrop-filter: blur(4px);
    border-radius: 8px;
    z-index: 100;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    padding: 12px;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.3s ease;
    border: 2px solid rgba(57, 255, 20, 0.1);
  }
  .panel-lock-overlay.active {
    opacity: 1;
    pointer-events: auto;
  }
  .lock-icon {
    width: 32px;
    height: 32px;
    fill: #39ff14;
    margin-bottom: 6px;
    filter: drop-shadow(0 0 6px rgba(57,255,20,0.6));
  }
  .lock-text {
    font-size: 0.62rem;
    font-weight: 800;
    letter-spacing: 0.1em;
    color: #39ff14;
    text-transform: uppercase;
    text-shadow: 0 0 5px rgba(57, 255, 20, 0.4);
  }
  .lock-subtext {
    font-size: 0.52rem;
    color: rgba(255, 255, 255, 0.45);
    margin-top: 3px;
    letter-spacing: 0.05em;
  }

  /* Left Panel: 3D Joystick Socket & Knob */
  .joystick-socket {
    position: relative;
    width: min(150px, 35vh);
    height: min(150px, 35vh);
    background: radial-gradient(circle, #090a0d 30%, #15181f 70%, #242933 100%);
    border: 4px solid #1c2029;
    border-radius: 50%;
    box-shadow: 
      inset 0 0 16px rgba(0,0,0,0.95),
      0 4px 6px rgba(0,0,0,0.5),
      0 0 0 1px #0e1014;
    display: flex;
    justify-content: center;
    align-items: center;
    margin: auto;
  }
  .direction-marking {
    position: absolute;
    font-size: 0.5rem;
    font-weight: 800;
    color: rgba(255, 255, 255, 0.2);
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }
  .marking-up { top: 6px; }
  .marking-down { bottom: 6px; }
  .marking-left { left: 6px; }
  .marking-right { right: 6px; }

  /* 3D Knurled Analog Joystick Knob */
  .joystick-knob {
    position: absolute;
    width: min(64px, 15vh);
    height: min(64px, 15vh);
    border-radius: 50%;
    background: 
      radial-gradient(circle at 35% 35%, rgba(255,255,255,0.15) 0%, transparent 60%),
      repeating-conic-gradient(from 0deg, #1b1e24 0deg 4deg, #0e1014 4deg 8deg);
    box-shadow: 
      0 6px 12px rgba(0,0,0,0.75),
      inset 0 2px 3px rgba(255,255,255,0.15),
      inset 0 -3px 8px rgba(0,0,0,0.5);
    display: flex;
    justify-content: center;
    align-items: center;
    cursor: grab;
    touch-action: none;
    z-index: 5;
    transition: transform 0.05s ease-out;
  }
  .joystick-knob:active {
    cursor: grabbing;
    transform: scale(0.97);
  }
  .joystick-cap {
    width: 62%;
    height: 62%;
    border-radius: 50%;
    background: conic-gradient(from 0deg, #161a20, #4d5868, #161a20, #4d5868, #161a20);
    box-shadow: 
      0 3px 5px rgba(0,0,0,0.6),
      inset 0 1px 1px rgba(255,255,255,0.3);
    display: flex;
    justify-content: center;
    align-items: center;
    border: 1px solid #0b0d10;
  }
  .joystick-center-dot {
    width: 32%;
    height: 32%;
    border-radius: 50%;
    background: radial-gradient(circle, #00ffff 10%, #007788 90%);
    box-shadow: 
      0 0 6px #00ffff,
      inset 0 1px 1px rgba(255,255,255,0.5);
  }

  /* Center Panel: Status Screen & Dials */
  .lcd-screen-wrapper {
    width: 100%;
    height: 62%;
    background: #02070a;
    border: 3px solid #142129;
    border-radius: 8px;
    box-shadow: 
      inset 0 0 12px rgba(0,0,0,0.9),
      0 2px 4px rgba(0, 255, 255, 0.05);
    position: relative;
    overflow: hidden;
    padding: 8px;
  }
  .lcd-screen {
    width: 100%;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
  }
  .scanlines {
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: linear-gradient(rgba(18, 16, 16, 0) 50%, rgba(0, 0, 0, 0.22) 50%);
    background-size: 100% 4px;
    pointer-events: none;
    z-index: 10;
  }
  .screen-flicker {
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: rgba(0, 255, 255, 0.01);
    pointer-events: none;
    z-index: 9;
    animation: flicker 0.2s infinite;
  }
  .lcd-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid rgba(0, 255, 255, 0.2);
    padding-bottom: 3px;
  }
  .lcd-title {
    font-size: 0.7rem;
    font-weight: 900;
    color: #00ffff;
    letter-spacing: 0.08em;
    text-shadow: 0 0 4px rgba(0, 255, 255, 0.6);
  }
  .lcd-subtitle {
    font-size: 0.48rem;
    color: rgba(0, 255, 255, 0.55);
    letter-spacing: 0.05em;
  }
  .lcd-grid {
    display: flex;
    flex-direction: column;
    gap: 3px;
    flex: 1;
    justify-content: center;
  }
  .lcd-row {
    display: flex;
    justify-content: space-between;
    font-size: 0.58rem;
    line-height: 1.2;
  }
  .lcd-lbl {
    color: rgba(255, 255, 255, 0.45);
    letter-spacing: 0.02em;
  }
  .lcd-val {
    font-weight: 700;
    text-shadow: 0 0 3px currentColor;
    letter-spacing: 0.02em;
  }
  .cyan-glow { color: #00ffff; }
  .green-glow { color: #39ff14; }
  .red-glow { 
    color: #ff2020; 
    animation: blinkRed 1s infinite;
  }
  .amber-glow { color: #ffaa00; }
  @keyframes blinkRed {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
  }
  .lcd-footer {
    font-size: 0.5rem;
    color: rgba(0, 255, 255, 0.45);
    border-top: 1px solid rgba(0, 255, 255, 0.1);
    padding-top: 3px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    letter-spacing: 0.02em;
  }

  /* Rotary dials below LCD */
  .rotary-switches-container {
    display: flex;
    width: 100%;
    justify-content: space-around;
    margin-top: 6px;
    padding: 0 4px;
  }
  .rotary-switch-group {
    display: flex;
    flex-direction: column;
    align-items: center;
    position: relative;
    width: 84px;
  }
  .rotary-label {
    font-size: 0.5rem;
    font-weight: 800;
    color: rgba(255,255,255,0.5);
    letter-spacing: 0.08em;
    margin-bottom: 2px;
    text-transform: uppercase;
  }
  .rotary-switch {
    width: 38px;
    height: 38px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 35%, #3e4552, #1b1f24 70%, #0d0f12 100%);
    border: 3px solid #2b313d;
    box-shadow: 
      0 3px 5px rgba(0,0,0,0.65),
      inset 0 1px 1px rgba(255,255,255,0.25),
      inset 0 -2px 4px rgba(0,0,0,0.7);
    position: relative;
    cursor: pointer;
    transition: transform 0.2s cubic-bezier(0.25, 0.8, 0.25, 1);
    transform: rotate(-40deg); /* default state is AUTO or OPEN */
  }
  .rotary-switch:active {
    transform: scale(0.94);
  }
  .rotary-pointer {
    position: absolute;
    top: 3px;
    left: 50%;
    transform: translateX(-50%);
    width: 2.5px;
    height: 15px;
    background: #ffaa00;
    border-radius: 1.5px;
    box-shadow: 0 0 3px rgba(255, 170, 0, 0.7);
  }
  .rotary-ticks {
    width: 100%;
    display: flex;
    justify-content: space-between;
    margin-top: 2px;
  }
  .tick {
    font-size: 0.44rem;
    font-weight: 700;
    color: rgba(255,255,255,0.3);
    transition: color 0.15s;
  }
  .tick.active {
    color: #ffaa00;
    text-shadow: 0 0 3px rgba(255, 170, 0, 0.4);
  }

  /* Right Panel: Diamond Buttons */
  .button-diamond {
    position: relative;
    width: min(130px, 30vh);
    height: min(130px, 30vh);
    margin: auto;
  }
  .diamond-btn {
    position: absolute;
    width: 38px;
    height: 38px;
    border-radius: 50%;
    border: 3px solid #232933;
    outline: none;
    cursor: pointer;
    user-select: none;
    display: flex;
    justify-content: center;
    align-items: center;
    transition: all 0.1s ease;
    box-shadow: 
      0 3px 5px rgba(0,0,0,0.6),
      inset 0 1px 1px rgba(255,255,255,0.2);
  }
  .diamond-btn:active {
    transform: scale(0.9);
    box-shadow: 0 1px 2px rgba(0,0,0,0.5);
  }
  .btn-label {
    font-family: 'Consolas', monospace;
    font-size: 0.9rem;
    font-weight: 900;
    text-shadow: 0 0 3px rgba(0,0,0,0.7);
  }
  .btn-text-desc {
    position: absolute;
    font-size: 0.42rem;
    font-weight: 800;
    color: rgba(255,255,255,0.4);
    letter-spacing: 0.05em;
    text-transform: uppercase;
    pointer-events: none;
  }

  /* Button Placements & Styling */
  .btn-a {
    top: 0; left: 50%; transform: translateX(-50%);
    background: radial-gradient(circle at 35% 35%, #ff8c00, #a85400 80%, #5c2e00 100%);
    border-color: #ff991a;
    color: #fff;
  }
  .btn-a:active, .btn-a.active {
    box-shadow: 0 0 10px #ff8c00, inset 0 1px 1px rgba(255,255,255,0.4);
    border-color: #ffaa33;
  }
  .desc-a { top: -11px; left: 50%; transform: translateX(-50%); }

  .btn-b {
    top: 50%; left: 0; transform: translateY(-50%);
    background: radial-gradient(circle at 35% 35%, #ffd700, #a38a00 80%, #5c4e00 100%);
    border-color: gold;
    color: #fff;
  }
  .btn-b:active, .btn-b.active {
    box-shadow: 0 0 10px #ffd700, inset 0 1px 1px rgba(255,255,255,0.4);
    border-color: #ffe34d;
  }
  .desc-b { top: 50%; left: -32px; transform: translateY(-50%); }

  .btn-c {
    top: 50%; right: 0; transform: translateY(-50%);
    background: radial-gradient(circle at 35% 35%, #39ff14, #209c0b 80%, #125706 100%);
    border-color: #39ff14;
    color: #fff;
  }
  .btn-c:active, .btn-c.active {
    box-shadow: 0 0 10px #39ff14, inset 0 1px 1px rgba(255,255,255,0.4);
    border-color: #5eff40;
  }
  .desc-c { top: 50%; right: -28px; transform: translateY(-50%); }

  .btn-s {
    bottom: 0; left: 50%; transform: translateX(-50%);
    background: radial-gradient(circle at 35% 35%, #ff2020, #ab0b0b 80%, #570505 100%);
    border-color: #ff2020;
    color: #fff;
  }
  .btn-s:active, .btn-s.active {
    box-shadow: 0 0 10px #ff2020, inset 0 1px 1px rgba(255,255,255,0.4);
    border-color: #ff4d4d;
  }
  .desc-s { bottom: -11px; left: 50%; transform: translateX(-50%); }

  /* Bottom branding strip */
  .branding {
    text-align: center;
    font-family: 'Consolas', monospace;
    font-size: 0.95rem;
    font-weight: 900;
    letter-spacing: 0.75em;
    color: #1c2025;
    text-shadow: 
      -1px -1px 1px rgba(0,0,0,0.85),
      1px 1px 1px rgba(255,255,255,0.08);
    margin-top: 6px;
    text-transform: uppercase;
  }
</style>
</head>
<body style="margin:0;padding:0;overflow:hidden;height:100dvh;min-height:100svh;width:100vw;touch-action:none;overscroll-behavior:none;">

<!-- Device orientation overlay -->
<div class="portrait-warning">
  <svg viewBox="0 0 24 24">
    <path d="M16 1H8C6.34 1 5 2.34 5 4v16c0 1.66 1.34 3 3 3h8c1.66 0 3-1.34 3-3V4c0-1.66-1.34-3-3-3zm-2 20h-4v-1h4v1zm3-3H7V4h10v14z"/>
  </svg>
  <h2>Rotate Your Device</h2>
  <p>Please switch your screen to Landscape mode for tactical operation.</p>
</div>

<!-- Main Bezel Frame -->
<div class="bezel-frame">
  <div class="screw-head tl"></div>
  <div class="screw-head tr"></div>
  <div class="screw-head bl"></div>
  <div class="screw-head br"></div>
  
  <!-- Faceplate -->
  <div class="faceplate">
    
    <!-- Left Panel: 3D Knurled Joystick -->
    <div class="panel left-panel">
      <div class="panel-screw tl"></div>
      <div class="panel-screw tr"></div>
      <div class="panel-screw bl"></div>
      <div class="panel-screw br"></div>
      
      <!-- Lock overlay active in AUTO mode -->
      <div class="panel-lock-overlay active" id="left-lock">
        <svg class="lock-icon" viewBox="0 0 24 24">
          <path d="M18 8h-1V6c0-2.76-2.24-5-5-5S7 3.24 7 6v2H6c-1.1 0-2 .9-2 2v10c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2V10c0-1.1-.9-2-2-2zm-6 9c-1.1 0-2-.9-2-2s.9-2 2-2 2 .9 2 2-.9 2-2 2zm3.1-9H8.9V6c0-1.71 1.39-3.1 3.1-3.1 1.71 0 3.1 1.39 3.1 3.1v2z"/>
        </svg>
        <div class="lock-text">Auto Pilot Engaged</div>
        <div class="lock-subtext">Manual joystick inputs locked</div>
      </div>
      
      <div class="panel-title">Movement Joystick</div>
      
      <!-- Joystick socket and detailed 3D knob -->
      <div class="joystick-socket" id="joy-boundary">
        <span class="direction-marking marking-up">FORWARD</span>
        <span class="direction-marking marking-left">L</span>
        <span class="direction-marking marking-right">R</span>
        <span class="direction-marking marking-down">BACKWARD</span>
        
        <div class="joystick-knob" id="joy-knob">
          <div class="joystick-cap">
            <div class="joystick-center-dot"></div>
          </div>
        </div>
      </div>
    </div>
    
    <!-- Center Panel: LCD Screen & Dials -->
    <div class="panel center-panel">
      <div class="panel-screw tl"></div>
      <div class="panel-screw tr"></div>
      <div class="panel-screw bl"></div>
      <div class="panel-screw br"></div>
      
      <!-- Embedded LCD Telemetry Screen -->
      <div class="lcd-screen-wrapper">
        <div class="lcd-screen">
          <div class="scanlines"></div>
          <div class="screen-flicker"></div>
          
          <div class="lcd-header">
            <div class="lcd-title">AUTONIX OS v2.1</div>
            <div class="lcd-subtitle" id="status-battery">BATT: 98% [OK]</div>
          </div>
          
          <div class="lcd-grid">
            <div class="lcd-row">
              <span class="lcd-lbl">AI YOLO FEED:</span>
              <span class="lcd-val cyan-glow" id="status-yolo">SCANNING...</span>
            </div>
            <div class="lcd-row">
              <span class="lcd-lbl">MQ-6 GAS SENSOR:</span>
              <span class="lcd-val cyan-glow" id="status-gas">--- ppm</span>
            </div>
            <div class="lcd-row">
              <span class="lcd-lbl">PROX RADAR DIST:</span>
              <span class="lcd-val cyan-glow" id="status-dist">--- cm</span>
            </div>
            <div class="lcd-row">
              <span class="lcd-lbl">BLUETOOTH LINK:</span>
              <span class="lcd-val green-glow" id="status-bt">CONNECTED</span>
            </div>
          </div>
          
          <div class="lcd-footer" id="status-msg">SYSTEM: INITIALIZING LINK...</div>
        </div>
      </div>
      
      <!-- Rotary Dials Container -->
      <div class="rotary-switches-container">
        <!-- MODE Dial -->
        <div class="rotary-switch-group">
          <span class="rotary-label">MODE SELECT</span>
          <div class="rotary-switch" id="dial-mode" onclick="toggleModeDial()">
            <div class="rotary-pointer"></div>
          </div>
          <div class="rotary-ticks">
            <span class="tick active" id="tick-auto">AUTO</span>
            <span class="tick" id="tick-man">MAN</span>
          </div>
        </div>
        
        <!-- GRIP Dial -->
        <div class="rotary-switch-group">
          <span class="rotary-label">GRIPPER CONTROL</span>
          <div class="rotary-switch" id="dial-grip" onclick="toggleGripDial()">
            <div class="rotary-pointer"></div>
          </div>
          <div class="rotary-ticks">
            <span class="tick active" id="tick-open">OPEN</span>
            <span class="tick" id="tick-lock">LOCK</span>
          </div>
        </div>
      </div>
    </div>
    
    <!-- Right Panel: Diamond Action Zone -->
    <div class="panel right-panel">
      <div class="panel-screw tl"></div>
      <div class="panel-screw tr"></div>
      <div class="panel-screw bl"></div>
      <div class="panel-screw br"></div>
      
      <div class="panel-title">Action Cluster</div>
      
      <!-- Diamond Layout Buttons -->
      <div class="button-diamond">
        <!-- Button A (Top): Acoustic Fire -->
        <button class="diamond-btn btn-a" id="btn-a" onclick="pressButtonA()">
          <span class="btn-label">A</span>
          <span class="btn-text-desc desc-a">FIRE</span>
        </button>
        
        <!-- Button B (Left): Manual Override -->
        <button class="diamond-btn btn-b" id="btn-b" onclick="pressButtonB()">
          <span class="btn-label">B</span>
          <span class="btn-text-desc desc-b">MANUAL</span>
        </button>
        
        <!-- Button C (Right): Auto Pilot -->
        <button class="diamond-btn btn-c" id="btn-c" onclick="pressButtonC()">
          <span class="btn-label">C</span>
          <span class="btn-text-desc desc-c">AUTO</span>
        </button>
        
        <!-- Button S (Bottom): Emergency Stop -->
        <button class="diamond-btn btn-s" id="btn-s" onclick="pressButtonS()">
          <span class="btn-label">S</span>
          <span class="btn-text-desc desc-s">E-STOP</span>
        </button>
      </div>
    </div>
    
  </div>
  
  <!-- Laser engraved bottom bezel branding -->
  <div class="branding">A U T O N I X</div>
</div>

<script>
  const API_CMD = '/api/command';
  const API_STATUS = '/api/status';
  
  let activeMode = 'AUTO'; // default
  let isGripLocked = false;
  let isDragging = false;
  let startX = 0, startY = 0;
  let lastCommand = 'STOP';
  
  const joyBoundary = document.getElementById('joy-boundary');
  const joyKnob = document.getElementById('joy-knob');
  
  const statusYolo = document.getElementById('status-yolo');
  const statusGas = document.getElementById('status-gas');
  const statusDist = document.getElementById('status-dist');
  const statusBt = document.getElementById('status-bt');
  const statusMsg = document.getElementById('status-msg');
  const leftLock = document.getElementById('left-lock');
  
  // Dials and ticks
  const dialMode = document.getElementById('dial-mode');
  const tickAuto = document.getElementById('tick-auto');
  const tickMan = document.getElementById('tick-man');
  
  const dialGrip = document.getElementById('dial-grip');
  const tickOpen = document.getElementById('tick-open');
  const tickLock = document.getElementById('tick-lock');
  
  // Buttons
  const btnA = document.getElementById('btn-a');
  const btnB = document.getElementById('btn-b');
  const btnC = document.getElementById('btn-c');
  const btnS = document.getElementById('btn-s');

  function updateStatusMsg(text) {
    statusMsg.textContent = text.toUpperCase();
  }

  // API Client: POST commands
  async function postCommand(body) {
    try {
      const response = await fetch(API_CMD, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body)
      });
      const data = await response.json();
      if (data.mode) {
        syncModeUI(data.mode);
      }
    } catch (e) {
      console.error("API error:", e);
      updateStatusMsg("LINK ERROR: TRANSMISSION TIMEOUT");
    }
  }

  function sendDriveCommand(cmd) {
    if (activeMode !== 'MANUAL') return;
    postCommand({ mode: 'MANUAL', command: cmd });
  }

  // Sync mode layout
  function syncModeUI(mode) {
    activeMode = mode;
    if (mode === 'AUTO') {
      leftLock.classList.add('active');
      
      // Rotate MODE dial to AUTO (left tick: -40deg)
      dialMode.style.transform = 'rotate(-40deg)';
      tickAuto.classList.add('active');
      tickMan.classList.remove('active');
      
      // Highlight Button C (Auto)
      btnC.classList.add('active');
      btnB.classList.remove('active');
      
      updateStatusMsg("SYSTEM: AUTONOMOUS COGNITION ACTIVE");
    } else {
      leftLock.classList.remove('active');
      
      // Rotate MODE dial to MANUAL (right tick: 40deg)
      dialMode.style.transform = 'rotate(40deg)';
      tickMan.classList.add('active');
      tickAuto.classList.remove('active');
      
      // Highlight Button B (Manual)
      btnB.classList.add('active');
      btnC.classList.remove('active');
      
      updateStatusMsg("SYSTEM: MANUAL CONTROL OVERRIDE GRANTED");
    }
  }

  // Toggle mode via dial tap
  function toggleModeDial() {
    const targetMode = activeMode === 'AUTO' ? 'MANUAL' : 'AUTO';
    postCommand({ mode: targetMode });
  }

  // Toggle grip dial tap
  function toggleGripDial() {
    isGripLocked = !isGripLocked;
    if (isGripLocked) {
      dialGrip.style.transform = 'rotate(40deg)';
      tickLock.classList.add('active');
      tickOpen.classList.remove('active');
      updateStatusMsg("GRIPPER: SECURED / ACTUATORS LOCK");
    } else {
      dialGrip.style.transform = 'rotate(-40deg)';
      tickOpen.classList.add('active');
      tickLock.classList.remove('active');
      updateStatusMsg("GRIPPER: RELEASED / ACTUATORS OPEN");
    }
  }

  // Button handlers
  function pressButtonA() {
    // Acoustic Fire
    btnA.classList.add('active');
    setTimeout(() => btnA.classList.remove('active'), 200);
    
    if (activeMode !== 'MANUAL') {
      updateStatusMsg("SAFETY BLOCKED: ENGAGE MANUAL OVERRIDE FIRST");
      return;
    }
    updateStatusMsg("TACTICAL: ACOUSTIC CANNON DISCHARGED");
    sendDriveCommand('STOP');
    postCommand({ mode: 'MANUAL', command: 'STOP', weapon: 'FIRE' }); 
  }

  function pressButtonB() {
    // Manual Override
    postCommand({ mode: 'MANUAL' });
  }

  function pressButtonC() {
    // Auto Pilot
    postCommand({ mode: 'AUTO' });
  }

  function pressButtonS() {
    // Emergency Stop
    btnS.classList.add('active');
    setTimeout(() => btnS.classList.remove('active'), 200);
    
    updateStatusMsg("E-STOP TRIGGERED: ALL MOTORS STOPPED");
    postCommand({ mode: 'MANUAL', command: 'STOP' });
  }

  // Joystick Math and Event Listeners
  const maxDistance = 40; // pixels
  
  function getBoundaryCenter() {
    const rect = joyBoundary.getBoundingClientRect();
    return {
      x: rect.left + rect.width / 2,
      y: rect.top + rect.height / 2
    };
  }

  function handleJoyStart(e) {
    if (activeMode !== 'MANUAL') return;
    isDragging = true;
    
    const center = getBoundaryCenter();
    startX = center.x;
    startY = center.y;
    
    document.addEventListener('mousemove', handleJoyMove);
    document.addEventListener('mouseup', handleJoyEnd);
    document.addEventListener('touchmove', handleJoyMove, { passive: false });
    document.addEventListener('touchend', handleJoyEnd);
    
    handleJoyMove(e);
  }

  function handleJoyMove(e) {
    if (!isDragging) return;
    if (e.cancelable) e.preventDefault();

    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;

    let dx = clientX - startX;
    let dy = clientY - startY;       // +dy = DOWN in browser coordinates

    const distance = Math.sqrt(dx * dx + dy * dy);

    // Clamp knob travel to maxDistance radius
    if (distance > maxDistance) {
      dx = (dx / distance) * maxDistance;
      dy = (dy / distance) * maxDistance;
    }

    joyKnob.style.transform = `translate(${dx}px, ${dy}px)`;

    let currentCmd = 'STOP';

    // Dead-zone: ignore micro-drags smaller than 25% of max travel
    const deadZone = maxDistance * 0.25;
    if (distance > deadZone) {
      // atan2(dy, dx) returns angle in radians from the +X axis (East).
      // In browser coords +Y is DOWN, so atan2 naturally maps:
      //   0°        → East  (right)
      //   90°  / π/2 → South (DOWN = BACKWARD)
      //  -90° / -π/2 → North (UP   = FORWARD)
      //  ±180°       → West  (left)
      const angle = Math.atan2(dy, dx) * (180 / Math.PI); // -180 to +180 degrees

      // Divide circle into strict 90° sectors centred on each cardinal direction:
      //   FORWARD  : -135° to  -45°  (top arc, negative Y = up)
      //   BACKWARD :   45° to  135°  (bottom arc, positive Y = down)
      //   RIGHT    :  -45° to   45°  (right arc)
      //   LEFT     :  135° to  180°  and  -180° to -135°  (left arc, wrap-around)
      if (angle > -45 && angle <= 45) {
        currentCmd = 'RIGHT';
      } else if (angle > 45 && angle <= 135) {
        currentCmd = 'BACKWARD';   // dy is positive → joystick pushed DOWN → backward
      } else if (angle > -135 && angle <= -45) {
        currentCmd = 'FORWARD';    // dy is negative → joystick pushed UP   → forward
      } else {
        currentCmd = 'LEFT';       // |angle| > 135 → left side of circle
      }
    }

    if (currentCmd !== lastCommand) {
      lastCommand = currentCmd;
      sendDriveCommand(currentCmd);
      if (currentCmd !== 'STOP') {
        updateStatusMsg('MANUAL: STEERING ' + currentCmd);
      } else {
        updateStatusMsg('MANUAL: ROVER IDLE');
      }
    }
  }

  function handleJoyEnd() {
    if (!isDragging) return;
    isDragging = false;
    
    joyKnob.style.transform = 'translate(0px, 0px)';
    
    document.removeEventListener('mousemove', handleJoyMove);
    document.removeEventListener('mouseup', handleJoyEnd);
    document.removeEventListener('touchmove', handleJoyMove);
    document.removeEventListener('touchend', handleJoyEnd);
    
    if (lastCommand !== 'STOP') {
      lastCommand = 'STOP';
      sendDriveCommand('STOP');
      updateStatusMsg("MANUAL: ROVER IDLE");
    }
  }

  joyBoundary.addEventListener('mousedown', handleJoyStart);
  joyBoundary.addEventListener('touchstart', handleJoyStart);

  // Poll status from /api/status
  async function pollStatus() {
    try {
      const response = await fetch(API_STATUS);
      const data = await response.json();
      
      // Update YOLOv8 AI Feed status
      if (data.fire_detected) {
        const conf = data.confidence || 90;
        statusYolo.textContent = `ALERT: FIRE DETECTED (${conf}%)`;
        statusYolo.className = "lcd-val red-glow";
      } else {
        statusYolo.textContent = "CLEAR (0% THREAT)";
        statusYolo.className = "lcd-val cyan-glow";
      }
      
      // Update Gas level
      if (data.gas_level !== null && data.gas_level !== undefined) {
        const gasVal = data.gas_level;
        const statusStr = gasVal > 1200 ? "LEAK ALERT" : "NORMAL";
        statusGas.textContent = `${gasVal} ppm (${statusStr})`;
        statusGas.className = "lcd-val " + (gasVal > 1200 ? "red-glow" : "cyan-glow");
      } else {
        statusGas.textContent = "--- ppm";
        statusGas.className = "lcd-val cyan-glow";
      }
      
      // Update Distance
      if (data.distance !== null && data.distance !== undefined) {
        const distVal = data.distance.toFixed(1);
        const obstacleText = distVal < 20 ? " [OBSTACLE]" : "";
        statusDist.textContent = `${distVal} cm${obstacleText}`;
        statusDist.className = "lcd-val " + (distVal < 20 ? "amber-glow" : "cyan-glow");
      } else {
        statusDist.textContent = "--- cm";
        statusDist.className = "lcd-val cyan-glow";
      }
      
      // Update BT connection status (stream_ok represents ESP32 link)
      if (data.stream_ok) {
        statusBt.textContent = "CONNECTED (100%)";
        statusBt.className = "lcd-val green-glow";
      } else {
        statusBt.textContent = "DISCONNECTED";
        statusBt.className = "lcd-val red-glow";
      }
      
      // Sync mode if not currently dragging joystick
      if (!isDragging && data.mode) {
        syncModeUI(data.mode);
      }
    } catch (e) {
      console.error("Failed to poll status:", e);
    }
  }

  // Start polling every 50ms — real-time command streaming for joystick responsiveness
  setInterval(pollStatus, 50);
  pollStatus();

  // Prevent context menus on mobile
  document.addEventListener('contextmenu', e => e.preventDefault());
</script>

<script>
  // Auto-Fullscreen on first interaction
  function enableFullscreen() {
    const docEl = document.documentElement;
    if (docEl.requestFullscreen) {
      docEl.requestFullscreen().catch(err => console.log("Fullscreen request rejected", err));
    } else if (docEl.webkitRequestFullscreen) {
      docEl.webkitRequestFullscreen();
    } else if (docEl.msRequestFullscreen) {
      docEl.msRequestFullscreen();
    }
    document.body.removeEventListener('click', enableFullscreen);
    document.body.removeEventListener('touchstart', enableFullscreen);
  }
  document.body.addEventListener('click', enableFullscreen);
  document.body.addEventListener('touchstart', enableFullscreen);
</script>

<script>
  // PWA Add-to-Home-Screen hint (only shows in browser, not in standalone mode)
  (function() {
    const isStandalone = window.matchMedia('(display-mode: standalone)').matches
                      || window.navigator.standalone === true;
    if (!isStandalone) {
      const hint = document.createElement('div');
      hint.id = 'pwa-hint';
      hint.textContent = '\u2B06 Add to Home Screen for Native Experience';
      hint.style.cssText = [
        'position:fixed',
        'bottom:10px',
        'left:50%',
        'transform:translateX(-50%)',
        'background:rgba(0,255,255,0.1)',
        'border:1px solid #00ffff55',
        'color:#00ffff',
        'font-size:0.6rem',
        'letter-spacing:0.08em',
        'padding:5px 14px',
        'border-radius:20px',
        'pointer-events:none',
        'z-index:9998',
        'white-space:nowrap',
        'backdrop-filter:blur(6px)',
        'text-shadow:0 0 6px #00ffff'
      ].join(';');
      document.body.appendChild(hint);
      // Fade out after 6 seconds
      setTimeout(() => {
        hint.style.transition = 'opacity 1.2s ease';
        hint.style.opacity = '0';
        setTimeout(() => hint.remove(), 1300);
      }, 6000);
    }
  })();
</script>
</body>
</html>
"""
    resp = Response(html_content, mimetype="text/html")
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp



# ── Route: /api/health ────────────────────────────────────────────────────────
@app.route("/api/health")
def api_health() -> Response:
    """
    Lightweight liveness probe for load-balancers / Docker health checks.
    Returns HTTP 200 with a minimal JSON payload.
    """
    return jsonify({"status": "ok", "server": "Autonix-Backend", "version": "1.0.0"})


# ── Route: / (root — serves the dashboard index.html dynamically) ─────────────
@app.route("/")
def index() -> Response:
    """
    Serves the dashboard index.html dynamically, injecting the detected LOCAL_IP.
    """
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(backend_dir)
    index_path = os.path.join(root_dir, "index.html")
    
    if os.path.exists(index_path):
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            # Inject LOCAL_IP into the QR code API URL and remote URL text block
            content = re.sub(
                r"data=http://[0-9\.]+:(5000/remote)",
                f"data=http://{LOCAL_IP}:\\1",
                content
            )
            content = re.sub(
                r">http://[0-9\.]+:(5000/remote)<",
                f">http://{LOCAL_IP}:\\1<",
                content
            )
            return Response(content, mimetype="text/html")
        except Exception as e:
            log.error("Failed to read/inject index.html: %s", e)
            return Response(f"Error serving dashboard: {e}", status=500)
    else:
        return Response("index.html not found on server", status=404)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    # Update index.html and js/main.js on disk at startup
    update_static_files_with_ip(LOCAL_IP)

    print("\n" + "═" * 62)
    print("  Autonix — Cyber-Physical Rescue System  |  Backend")
    print("═" * 62)
    print(f"  ESP32-CAM  : {ESP32_URL}")
    print(f"  YOLO Model : {MODEL_PATH}")
    print(f"  Confidence : ≥ {int(CONFIDENCE_THRESHOLD * 100)}%")
    print(f"  Server     : http://{SERVER_HOST}:{SERVER_PORT}  (Local: http://{LOCAL_IP}:{SERVER_PORT})")
    print(f"  Endpoints  : /video_feed  |  GET /api/status  |  /api/health")
    print(f"             : POST /api/telemetry  ← ESP32-S3 sensor ingest")
    print(f"             : POST /api/command    ← remote drive commands")
    print(f"             : GET  /remote         ← mobile D-Pad controller")
    print("═" * 62)

    # Heavily formatted ESP32 configuration helper log
    arduino_url = f"http://{LOCAL_IP}:{SERVER_PORT}/api/telemetry"
    print("\n" + "★" * 80)
    print(f"  [ESP32 CONFIG] Paste this into Arduino:")
    print(f"  const char* serverUrl = \"{arduino_url}\";")
    print("★" * 80 + "\n")

    # 1. Load YOLO model (blocking — must finish before threads start)
    model = _load_model()

    # 2. Seed the buffer so /video_feed never returns an empty response
    frame_buffer.put_frame(_make_disconnected_frame("CONNECTING TO ESP32-CAM…"))
    frame_buffer.put_telemetry({"system_status": "CONNECTING"})

    # 3. Start the background stream worker
    global worker
    worker = StreamWorker(model)
    worker.start()
    log.info("StreamWorker thread started.")

    # 4. Start Flask (threaded=True so multiple clients can read simultaneously)
    app.run(
        host=SERVER_HOST,        # "0.0.0.0" — reachable from any LAN device
        port=SERVER_PORT,        # 5000
        threaded=True,
        debug=True,              # enabled for development on LAN
        use_reloader=False,      # Reloader would start a second StreamWorker
    )


if __name__ == "__main__":
    main()
