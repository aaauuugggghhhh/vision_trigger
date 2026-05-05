import time
import cv2

import config
from detector import ObjectDetector, GestureDetector
from actions import ACTION_REGISTRY


def resolve_triggers(object_labels, gesture):
    """Check detector outputs against config trigger maps."""
    for label in object_labels:
        if label in config.OBJECT_TRIGGERS:
            return config.OBJECT_TRIGGERS[label]

    if gesture and gesture in config.GESTURE_TRIGGERS:
        return config.GESTURE_TRIGGERS[gesture]

    return None


def fire_if_ready(action_name, last_fired):
    now = time.time()
    last = last_fired.get(action_name, 0)

    if now - last < config.COOLDOWN_SECONDS:
        return False

    action_fn = ACTION_REGISTRY.get(action_name)
    if action_fn is None:
        print(f"[WARNING] No action registered for '{action_name}'")
        return False

    print(f"[ACTION] Firing: {action_name}")
    action_fn()
    last_fired[action_name] = now
    return True


def draw_overlay(frame, object_labels, gesture, last_action, fps):
    lines = [
        f"Preview FPS: {fps:.1f}",
        f"Objects : {', '.join(object_labels) if object_labels else '---'}",
        f"Gesture : {gesture or '---'}",
        f"Last action: {last_action or '---'}",
    ]

    padding = 10
    line_height = 24
    overlay_h = padding * 2 + line_height * len(lines)
    overlay_w = 400

    overlay_h = min(overlay_h, frame.shape[0])
    overlay_w = min(overlay_w, frame.shape[1])

    if overlay_h <= 0 or overlay_w <= 0:
        return

    overlay = frame[:overlay_h, :overlay_w].copy()
    cv2.rectangle(frame, (0, 0), (overlay_w, overlay_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4, frame[:overlay_h, :overlay_w], 0.6, 0,
                    frame[:overlay_h, :overlay_w])

    for i, line in enumerate(lines):
        y = padding + line_height * (i + 1) - 4
        # Highlight Gesture if detected
        color = (0, 215, 255) if (i == 2 and gesture) else (0, 255, 0)
        cv2.putText(frame, line, (padding, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1,
                    cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    # Optimization: Set resolution on hardware side to bypass raw HD transfer & CPU resize
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera (index={config.CAMERA_INDEX}).")
        return

    print("[INFO] Vision Trigger is running. Press Q in the preview window to quit.")
    print("[INFO] Watching for:", list(config.OBJECT_TRIGGERS.keys()),
          "+", list(config.GESTURE_TRIGGERS.keys()))

    # Start the background detectors
    obj_detector = ObjectDetector()
    gesture_detector = GestureDetector()

    last_fired = {}
    last_action = None
    prev_time = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Send frame to background threads
        obj_detector.update_frame(frame)
        gesture_detector.update_frame(frame)

        # Retrieve the most recent results instantly
        object_labels = obj_detector.get_objects()
        gesture = gesture_detector.get_gesture()

        # Check for triggers
        action_name = resolve_triggers(object_labels, gesture)
        if action_name:
            fired = fire_if_ready(action_name, last_fired)
            if fired:
                last_action = action_name

        # Calculate Preview FPS
        now = time.time()
        fps = 1.0 / max(now - prev_time, 0.001)
        prev_time = now

        # Draw on a copy to avoid passing half-drawn frames to detectors next iteration.
        # This replaces two .copy() operations in the background threads with just one here.
        display_frame = frame.copy()
        draw_overlay(display_frame, object_labels, gesture, last_action, fps)
        cv2.imshow("Vision Trigger", display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    obj_detector.stop()
    gesture_detector.stop()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Vision Trigger gracefully stopped.")


if __name__ == "__main__":
    main()
