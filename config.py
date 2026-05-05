# ── Camera ────────────────────────────────────────────────────────────
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ── YOLOv8-World (Zero-Shot) ──────────────────────────────────────────
YOLO_MODEL = "yolov8s-world.pt"
YOLO_CONFIDENCE = 0.10          # Adjust as needed (zero-shot models often need lower confidence thresholds)

# ── Debounce / cooldown ──────────────────────────────────────────────
COOLDOWN_SECONDS = 3.0          # seconds before the same action can fire again

# ── Trigger maps ─────────────────────────────────────────────────────
# Maps a detected YOLO class name → action name
OBJECT_TRIGGERS = {
    "pen": "open_leetcode",
}

# Maps a physical gesture directly → action name
GESTURE_TRIGGERS = {
    "tongue_out": "show_kittens",
}
