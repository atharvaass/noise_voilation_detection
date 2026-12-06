import cv2
import time
from ultralytics import YOLO

from vehicle_sound_matching import match_sound_to_vehicle

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "yolov8n.pt"
CAMERA_INDEX = 0

# COCO vehicle classes:
# 2 = car, 3 = motorcycle, 5 = bus, 7 = truck
vehicle_classes = [2, 3, 5, 7]

CONFIDENCE = 0.25
IMAGE_SIZE = 1280

# Temporary simulated GCC-PHAT direction.
# Replace this with the actual GCC-PHAT output later.
simulated_sound_angle = 0.0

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

    match = match_sound_to_vehicle(
        detected_vehicles,
        simulated_sound_angle,
        frame_width=frame_width
    )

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
                f"{match['angular_error']:.2f} degrees"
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

    cv2.putText(
        frame,
        f"Sound direction: {simulated_sound_angle:.1f} deg",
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

print("Vehicle and sound matching stopped.")