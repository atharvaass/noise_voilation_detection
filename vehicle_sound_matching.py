import math
import time

# ==========================================
# CAMERA CONFIGURATION
# ==========================================

CAMERA_FOV_HORIZONTAL = 70.0  # Example; calibrate later
CAMERA_YAW_OFFSET = 0.0       # Camera alignment correction
MAX_ANGLE_ERROR = 15.0        # Example matching tolerance


# ==========================================
# ANGLE CALCULATION
# ==========================================

def calculate_vehicle_angle(center_x, frame_width):
    """
    Convert vehicle horizontal pixel position
    into an angle relative to the camera.
    """

    if frame_width <= 0:
        raise ValueError("Frame width must be positive")

    normalized_x = (
        center_x - frame_width / 2
    ) / (frame_width / 2)

    angle = normalized_x * (CAMERA_FOV_HORIZONTAL / 2)

    # Positive angle means right of camera center.
    angle += CAMERA_YAW_OFFSET

    return angle % 360


def angular_difference(angle1, angle2):
    """Smallest circular difference between two angles."""

    return abs((angle1 - angle2 + 180) % 360 - 180)


# ==========================================
# SOUND-TO-VEHICLE MATCHING
# ==========================================

def match_sound_to_vehicle(
    vehicles,
    sound_angle,
    frame_width
):
    """
    Find the tracked vehicle whose camera angle
    is closest to the GCC-PHAT sound direction.

    Expected vehicle fields:
        track_id
        class_name
        center
    """

    if not vehicles:
        return None

    best_match = None
    smallest_error = float("inf")

    for vehicle in vehicles:

        track_id = vehicle.get("track_id", -1)

        # Ignore vehicles without a valid tracking ID.
        if track_id < 0:
            continue

        center_x, center_y = vehicle["center"]

        vehicle_angle = calculate_vehicle_angle(
            center_x,
            frame_width
        )

        error = angular_difference(
            sound_angle,
            vehicle_angle
        )

        if error < smallest_error:

            smallest_error = error

            best_match = {
                "vehicle_id": track_id,
                "vehicle_type": vehicle["class_name"],
                "vehicle_center": (center_x, center_y),
                "sound_angle": sound_angle,
                "vehicle_angle": vehicle_angle,
                "angular_error": error,
                "timestamp": time.time()
            }

    if best_match is None:
        return None

    if smallest_error <= MAX_ANGLE_ERROR:
        return best_match

    return None


# ==========================================
# TEST WITH SIMULATED VEHICLE DATA
# ==========================================

if __name__ == "__main__":

    print("VEHICLE SOUND MATCHING TEST")
    print("===========================")

    # Example vehicle data from YOLO.
    # Frame width: 1280 pixels.

    vehicles = [
        {
            "track_id": 1,
            "class_name": "car",
            "center": (300, 350)
        },
        {
            "track_id": 2,
            "class_name": "truck",
            "center": (640, 300)
        },
        {
            "track_id": 3,
            "class_name": "motorcycle",
            "center": (950, 400)
        }
    ]

    # Example GCC-PHAT direction.
    simulated_sound_angle = 0.0

    result = match_sound_to_vehicle(
        vehicles,
        simulated_sound_angle,
        frame_width=1280
    )

    if result:

        print("\nMATCH FOUND")
        print("---------------------------")
        print("Vehicle ID:", result["vehicle_id"])
        print("Vehicle type:", result["vehicle_type"])
        print("Sound angle:", result["sound_angle"])
        print("Vehicle angle:", round(result["vehicle_angle"], 2))
        print("Angular error:", round(result["angular_error"], 2))

    else:

        print("\nNo matching vehicle found.")

    print("\nTest completed.")