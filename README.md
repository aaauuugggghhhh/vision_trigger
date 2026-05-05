# Vision Trigger

A high-performance Python desktop application that uses real-time computer vision to trigger system actions. It combines YOLO-World for zero-shot object detection and MediaPipe for precise physical gesture detection, optimized for NVIDIA GPU acceleration.

## 🚀 Optimized Features

- **Hardware Acceleration:** Uses NVIDIA GPU (CUDA) with FP16 half-precision and cuDNN autotuning for lightning-fast inference.
- **Efficient Capture:** Sets camera resolution at the hardware level to eliminate CPU resizing overhead.
- **Multithreaded Pipeline:** Non-blocking architecture with zero-copy frame sharing between detection threads.
- **Smart Tracking:** Uses MediaPipe's Video Mode for smooth, temporal gesture tracking instead of static frame analysis.

## 🎯 What it does

| Trigger Type | Input | Action |
|---|---|---|
| **Object** | Pen held up | Opens LeetCode in your browser |
| **Gesture** | Tongue sticking out | Shows you cute kittens |

## 🛠️ Project Structure

```
vision_trigger/
├── README.md          ← project overview (this file)
├── main.py            ← optimized webcam loop and orchestration
├── detector.py        ← YOLO-World + MediaPipe background detectors
├── config.py          ← trigger rules, YAML classes, and thresholds
├── actions.py         ← registry of triggerable system actions
├── yolov8s-world.pt   ← YOLO-World weights
└── face_landmarker.task ← MediaPipe Face Mesh model
```

## 💻 Tech Stack

- **OpenCV:** Hardware-synced webcam capture and UI overlay.
- **Ultralytics (YOLO-World):** Zero-shot object detection (GPU Accelerated).
- **MediaPipe:** High-fidelity facial landmarking and gesture tracking.
- **PyTorch:** Backend for GPU-accelerated deep learning.

## ⚡ Quick Start

> [!IMPORTANT]
> **Python Version:** Use **Python 3.9, 3.10, or 3.11**. These versions have the best compatibility with the current MediaPipe and PyTorch release binaries for Windows.

1. **Create and Activate a Virtual Environment:**
   ```bash
   # Create a virtual environment
   python -m venv .venv
   
   # Activate it (Windows)
   .venv\Scripts\activate
   ```

2. **Install Dependencies:**
   ```bash
   pip install ultralytics mediapipe opencv-python torch torchvision
   ```

2. **Run the App:**
   ```bash
   python main.py
   ```

3. **Controls:**
   - Press **'Q'** in the preview window to stop.
   - Triggers have a built-in cooldown (configurable in `config.py`) to prevent double-firing.

---
*Optimized for Performance. Built with Antigravity.*
