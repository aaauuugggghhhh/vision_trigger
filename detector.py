import threading
import time
import cv2
import numpy as np

from ultralytics import YOLO
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import torch

import config


# ── YOLO-World Object Detector (Background Thread) ─────────────────────

class ObjectDetector:
    """Non-blocking object detector running YOLO-World on a background thread."""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None
        self._result = []
        self._running = True

        # Load model and determine device
        self._device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"[INFO] Initializing YOLO-World on: {self._device.upper()}")
        
        if self._device == 'cuda':
            torch.backends.cudnn.benchmark = True

        self._yolo_model = YOLO(config.YOLO_MODEL)
        self._yolo_model.to(self._device)

        # Initialize zero-shot classes
        custom_classes = list(config.OBJECT_TRIGGERS.keys())
        if custom_classes:
            self._yolo_model.set_classes(custom_classes)

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def update_frame(self, frame):
        with self._lock:
            self._frame = frame

    def get_objects(self):
        with self._lock:
            return self._result

    def stop(self):
        self._running = False

    def _analyze(self, frame):
        # Use half precision (FP16) tensor cores if running on an Nvidia GPU
        results = self._yolo_model(frame, verbose=False, half=(self._device == 'cuda'))
        labels = []
        seen = set()

        for result in results:
            for box in result.boxes:
                confidence = float(box.conf[0])
                if confidence < config.YOLO_CONFIDENCE:
                    continue
                class_id = int(box.cls[0])
                class_name = self._yolo_model.names[class_id]
                if class_name not in seen:
                    seen.add(class_name)
                    labels.append(class_name)

        return labels

    def _loop(self):
        while self._running:
            with self._lock:
                frame = self._frame

            if frame is None:
                time.sleep(0.01)
                continue

            result = self._analyze(frame)

            with self._lock:
                self._result = result
                self._frame = None  # mark as consumed

            # Yield slightly to avoid starving the main thread
            time.sleep(0.005)


# ── MediaPipe Gesture Detector (Background Thread) ─────────────────────

class GestureDetector:
    """Non-blocking physical gesture detector using MediaPipe Tasks API."""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None
        self._result = None
        self._running = True

        print("[INFO] Initializing MediaPipe Face Landmarker...")
        base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            num_faces=1
        )
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def update_frame(self, frame):
        with self._lock:
            self._frame = frame

    def get_gesture(self):
        with self._lock:
            return self._result

    def stop(self):
        self._running = False

    def _analyze(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        timestamp_ms = int(time.time() * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        results = self.face_landmarker.detect_for_video(mp_image, timestamp_ms)

        if not results.face_landmarks:
            return None

        h, w, _ = frame.shape
        landmarks = results.face_landmarks[0]

        pt13 = landmarks[13]
        pt14 = landmarks[14]
        pt78 = landmarks[78]
        pt308 = landmarks[308]

        y13, y14 = int(pt13.y * h), int(pt14.y * h)
        x78, x308 = int(pt78.x * w), int(pt308.x * w)

        mouth_width = abs(x308 - x78)
        mouth_height = abs(y14 - y13)
        
        if mouth_width == 0:
            return None
            
        mar = mouth_height / mouth_width

        if mar > 0.4:  
            roi_y1 = max(0, y13)
            roi_y2 = min(h, y14)
            roi_x1 = max(0, min(x78, x308))
            roi_x2 = min(w, max(x78, x308))
            
            if roi_y2 > roi_y1 and roi_x2 > roi_x1:
                roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
                hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                
                lower_red1 = np.array([0, 50, 50])
                upper_red1 = np.array([10, 255, 255])
                lower_red2 = np.array([160, 50, 50])
                upper_red2 = np.array([179, 255, 255])
                
                mask1 = cv2.inRange(hsv_roi, lower_red1, upper_red1)
                mask2 = cv2.inRange(hsv_roi, lower_red2, upper_red2)
                tongue_mask = mask1 + mask2
                
                total_pixels = roi.shape[0] * roi.shape[1]
                if total_pixels > 0:
                    tongue_pixels = cv2.countNonZero(tongue_mask)
                    tongue_ratio = tongue_pixels / total_pixels
                    
                    if tongue_ratio > 0.15:
                        return "tongue_out"

        return None

    def _loop(self):
        while self._running:
            with self._lock:
                frame = self._frame

            if frame is None:
                time.sleep(0.01)
                continue

            result = self._analyze(frame)

            with self._lock:
                self._result = result
                self._frame = None

            time.sleep(0.005)
