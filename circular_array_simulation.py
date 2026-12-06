
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

SPEED_OF_SOUND = 343       # metres per second
SAMPLING_RATE = 16000      # Hz
ARRAY_RADIUS = 0.05        # 5 cm in metres
SOURCE_DISTANCE = 1.0      # 1 metre from array centre

# Sound source direction
# 0 = Front, 90 = Right, 180 = Rear, 270 = Left
SOURCE_ANGLE = 270

# ==========================================
# 2. MICROPHONE POSITIONS
# ==========================================

mic_angles = np.array([0, 90, 180, 270])

# Convert angles into radians
mic_angles_rad = np.radians(mic_angles)

# Calculate microphone coordinates
mic_x = ARRAY_RADIUS * np.sin(mic_angles_rad)
mic_y = ARRAY_RADIUS * np.cos(mic_angles_rad)

microphones = np.column_stack((mic_x, mic_y))

# ==========================================
# 3. SOUND SOURCE POSITION
# ==========================================

source_angle_rad = np.radians(SOURCE_ANGLE)

source_x = SOURCE_DISTANCE * np.sin(source_angle_rad)
source_y = SOURCE_DISTANCE * np.cos(source_angle_rad)

source = np.array([source_x, source_y])

# ==========================================
# 4. CALCULATE DISTANCE TO EACH MIC
# ==========================================

distances = np.linalg.norm(microphones - source, axis=1)

# ==========================================
# 5. CALCULATE SOUND ARRIVAL TIMES
# ==========================================

arrival_times = distances / SPEED_OF_SOUND

# Relative arrival times (earliest microphone = 0)
relative_times = arrival_times - np.min(arrival_times)

# Convert seconds to milliseconds
arrival_ms = arrival_times * 1000
relative_ms = relative_times * 1000

# Convert arrival differences into samples
relative_samples = relative_times * SAMPLING_RATE

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n===== CIRCULAR MICROPHONE ARRAY =====")

print(f"Source angle: {SOURCE_ANGLE} degrees")
print(f"Source distance: {SOURCE_DISTANCE} metres")
print(f"Array radius: {ARRAY_RADIUS * 100:.1f} cm")
print(f"Sampling rate: {SAMPLING_RATE} Hz")

print("\nMicrophone measurements:")

for i in range(4):
    print(f"\nMIC {i+1}")
    print(f"Position: X={mic_x[i]*100:.2f} cm, "
          f"Y={mic_y[i]*100:.2f} cm")
    print(f"Distance: {distances[i]:.4f} m")
    print(f"Arrival time: {arrival_ms[i]:.4f} ms")
    print(f"Relative delay: {relative_ms[i]:.4f} ms")
    print(f"Relative samples: {relative_samples[i]:.3f}")

# ==========================================
# 7. DRAW MICROPHONE ARRAY
# ==========================================

fig, ax = plt.subplots(figsize=(9, 9))

# Draw circular array boundary
circle = plt.Circle(
    (0, 0),
    ARRAY_RADIUS,
    fill=False,
    linestyle="--"
)
ax.add_patch(circle)

# Plot microphones
ax.scatter(
    mic_x,
    mic_y,
    s=180,
    marker="o",
    label="Microphones"
)

# Label microphones
for i in range(4):
    ax.text(
        mic_x[i],
        mic_y[i] + 0.008,
        f"MIC {i+1}",
        ha="center",
        fontsize=10
    )

# Plot array centre
ax.scatter(0, 0, marker="+", s=120, label="Centre")

# Plot sound source
ax.scatter(
    source_x,
    source_y,
    marker="*",
    s=250,
    label="Sound Source"
)

# Draw source direction
ax.annotate(
    "",
    xy=(source_x, source_y),
    xytext=(0, 0),
    arrowprops=dict(arrowstyle="->", linewidth=2)
)

ax.set_title(
    f"4-Microphone Circular Array\n"
    f"Sound Source Angle: {SOURCE_ANGLE} degrees"
)

ax.set_xlabel("X Position (metres)")
ax.set_ylabel("Y Position (metres)")

ax.set_xlim(-0.25, 1.15)
ax.set_ylim(-0.25, 1.15)

ax.set_aspect("equal")
ax.grid(True)
ax.legend()
plt.tight_layout()

plt.show()

# ==========================================
# 8. PLOT RELATIVE ARRIVAL TIMES
# ==========================================

plt.figure(figsize=(8, 4))

plt.bar(
    ["MIC 1", "MIC 2", "MIC 3", "MIC 4"],
    relative_ms
)

plt.title("Relative Sound Arrival Time")
plt.xlabel("Microphones")
plt.ylabel("Time Difference (milliseconds)")
plt.grid(axis="y")

plt.tight_layout()
plt.show()

print("\nSimulation completed successfully!")
