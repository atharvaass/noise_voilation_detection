import cv2
import time
import threading
from collections import deque

import numpy as np
from ultralytics import YOLO

from vehicle_sound_matching import match_sound_to_vehicle
from mic_reader import WavMicSource, SerialMicSource, dbfs
from gcc_phat_circular_test import estimate_direction

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "yolov8n.pt"
CAMERA_INDEX = 0

# COCO vehicle classes:
# 2 = car, 3 = motorcycle, 5 = bus, 7 = truck
vehicle_classes = [2, 3, 5, 7]

CONFIDENCE = 0.25
IMAGE_SIZE = 640            # 1280 is very slow on a laptop CPU; raise it if you have a GPU

# ---- Audio source ----
# "wav"    -> simulated 4-channel file (no hardware)
# "serial" -> live ESP32-S3 microphone array
AUDIO_SOURCE = "wav"
WAV_FILE = "sim_4ch_10deg.wav"
SERIAL_PORT = "COM7"

# ---- Sound detection / violation ----
BLOCK_SAMPLES = 4096        # samples per channel per direction estimate (~85 ms at 48 kHz)
MIN_DBFS = -55.0            # below this the direction estimate is not trusted
VIOLATION_DBFS = -30.0      # level above this counts as loud (tune with a sound-meter app)
VIOLATION_SECONDS = 1.0     # loud + matched must last this long to flag a violation
SMOOTHING_BLOCKS = 5        # average this many recent angle estimates

# ==========================================
# AUDIO THREAD (sound level + direction)
# ==========================================

latest = {"angle": None, "db": -100.0}
recent_angles = deque(maxlen=SMOOTHING_BLOCKS)


def circular_mean(angles_deg):
    """Average of angles that handles the 359 -> 0 wrap-around."""
    rad = np.radians(angles_deg)
    return float(np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360)


def audio_loop(src):
    try:
        while True:
            block = src.read_block(BLOCK_SAMPLES)
            block -= block.mean(axis=1, keepdims=True)      # remove mic DC offset

            level = dbfs(block)
            latest["db"] = level

            if level > MIN_DBFS:
                recent_angles.append(estimate_direction(block))
                latest["angle"] = circular_mean(list(recent_angles))
            else:
                recent_angles.clear()
                latest["angle"] = None
    except Exception as error:
        print("Audio thread stopped:", error)
        latest["angle"] = None


if AUDIO_SOURCE == "serial":
    audio_src = SerialMicSource(SERIAL_PORT)
else:
    audio_src = WavMicSource(WAV_FILE)

threading.Thread(target=audio_loop, args=(audio_src,), daemon=True).start()
print(f"Audio source: {AUDIO_SOURCE}")

# ==========================================
# LOAD YOLO MODEL
# ==========================================

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("YOLO model loaded successfully.")

# ==========================================
# START CAMERA
# ==========================================

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("ERROR: Cannot open camera.")
    raise SystemExit

print("Camera started.")
print("Press Q to quit.")

last_print_time = 0
violation_start = None
last_evidence_time = 0

# ==========================================
# MAIN PROCESSING LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Cannot read camera frame.")
        break

    frame_height, frame_width = frame.shape[:2]

    # ======================================
    # YOLO VEHICLE TRACKING
    # ======================================

    results = model.track(
        frame,
        persist=True,
        classes=vehicle_classes,
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        verbose=False
    )

    detected_vehicles = []

    # ======================================
    # EXTRACT VEHICLE INFORMATION
    # ======================================

    if results and results[0].boxes is not None:

        for box in results[0].boxes:

            # Bounding box
            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].cpu().numpy()
            )

            # Tracking ID
            if box.id is not None:
                track_id = int(
                    box.id[0].cpu().numpy()
                )
            else:
                track_id = -1

            # Vehicle class
            class_id = int(box.cls[0].cpu().numpy())
            class_name = model.names[class_id]

            # Detection confidence
            confidence = float(
                box.conf[0].cpu().numpy()
            )

            # Vehicle center
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Store vehicle data
            vehicle_data = {
                "track_id": track_id,
                "class_name": class_name,
                "class_id": class_id,
                "confidence": confidence,
                "bbox": (x1, y1, x2, y2),
                "center": (center_x, center_y),
                "timestamp": time.time()
            }

            detected_vehicles.append(vehicle_data)

            # ==================================
            # DRAW VEHICLE BOX
            # ==================================

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = f"ID: {track_id} | {class_name}"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (0, 0, 255),
                -1
            )

    # ======================================
    # SOUND-TO-VEHICLE MATCHING
    # ======================================

    sound_angle = latest["angle"]
    sound_db = latest["db"]

    match = None

    if sound_angle is not None:
        match = match_sound_to_vehicle(
            detected_vehicles,
            sound_angle,
            frame_width=frame_width
        )

    # ======================================
    # VIOLATION DECISION
    # (matched vehicle + loud, for a sustained time)
    # ======================================

    violation = False

    if match is not None and sound_db > VIOLATION_DBFS:
        if violation_start is None:
            violation_start = time.time()
        elif time.time() - violation_start >= VIOLATION_SECONDS:
            violation = True
    else:
        violation_start = None

    # ======================================
    # DISPLAY MATCHING RESULT
    # ======================================

    if match:

        match_text = (
            f"SOUND MATCHED: "
            f"ID {match['vehicle_id']} "
            f"{match['vehicle_type']}"
        )

        cv2.putText(
            frame,
            match_text,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        # Avoid flooding the terminal
        if time.time() - last_print_time >= 1:

            print(
                f"SOUND MATCHED | "
                f"Vehicle ID: {match['vehicle_id']} | "
                f"Type: {match['vehicle_type']} | "
                f"Angular error: "
                f"{match['angular_error']:.2f} degrees | "
                f"Level: {sound_db:.1f} dBFS"
            )

            last_print_time = time.time()

    else:

        cv2.putText(
            frame,
            "NO VEHICLE MATCH",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    if violation:

        cv2.putText(
            frame,
            f"NOISE VIOLATION: ID {match['vehicle_id']}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            3
        )

        # Save evidence at most once every 5 seconds
        if time.time() - last_evidence_time > 5:
            filename = f"violation_{int(time.time())}.jpg"
            cv2.imwrite(filename, frame)
            print("VIOLATION saved:", filename)
            last_evidence_time = time.time()

    # ======================================
    # DISPLAY INFORMATION
    # ======================================

    cv2.putText(
        frame,
        f"Vehicles detected: {len(detected_vehicles)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    if sound_angle is not None:
        direction_text = f"Sound direction: {sound_angle:.1f} deg  |  {sound_db:.1f} dBFS"
    else:
        direction_text = f"Sound direction: none (quiet)  |  {sound_db:.1f} dBFS"

    cv2.putText(
        frame,
        direction_text,
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # ======================================
    # SHOW CAMERA
    # ======================================

    cv2.imshow(
        "Noise Violation - Vehicle Sound Matching",
        frame
    )

    # ======================================
    # EXIT
    # ======================================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==========================================
# RELEASE RESOURCES
# ==========================================

cap.release()
cv2.destroyAllWindows()
audio_src.close()