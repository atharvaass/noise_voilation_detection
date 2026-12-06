
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

FS = 48000
SOUND_SPEED = 343
RADIUS = 0.05
SOURCE_DISTANCE = 1.0

SOURCE_ANGLE = 270

DURATION = 0.25
NUM_SAMPLES = int(FS * DURATION)

# ==========================================
# 2. FOUR MICROPHONE POSITIONS
# ==========================================

mic_angles = np.array([0, 90, 180, 270])

angles_rad = np.radians(mic_angles)

mic_positions = np.column_stack((
    RADIUS * np.sin(angles_rad),
    RADIUS * np.cos(angles_rad)
))

# ==========================================
# 3. SOUND SOURCE POSITION
# ==========================================

theta = np.radians(SOURCE_ANGLE)

source = np.array([
    SOURCE_DISTANCE * np.sin(theta),
    SOURCE_DISTANCE * np.cos(theta)
])

# ==========================================
# 4. GENERATE ORIGINAL SOUND
# ==========================================

np.random.seed(42)

original_signal = np.random.randn(NUM_SAMPLES)

# ==========================================
# 5. SIMULATE FOUR MICROPHONE SIGNALS
# ==========================================

distances = np.linalg.norm(
    mic_positions - source,
    axis=1
)

arrival_times = distances / SOUND_SPEED

relative_times = arrival_times - np.min(arrival_times)

microphone_signals = []

sample_axis = np.arange(NUM_SAMPLES)

for delay in relative_times:

    delay_samples = delay * FS

    delayed_signal = np.interp(
        sample_axis - delay_samples,
        sample_axis,
        original_signal,
        left=0,
        right=0
    )

    microphone_signals.append(delayed_signal)

microphone_signals = np.array(microphone_signals)

# ==========================================
# 6. GCC-PHAT FUNCTION
# ==========================================

def gcc_phat(sig1, sig2, fs, max_tau):

    n = len(sig1) + len(sig2)

    SIG1 = np.fft.rfft(sig1, n=n)
    SIG2 = np.fft.rfft(sig2, n=n)

    R = SIG1 * np.conj(SIG2)

    R /= np.abs(R) + 1e-10

    cc = np.fft.irfft(R, n=n)

    max_shift = int(np.ceil(max_tau * fs)) + 2

    cc = np.concatenate((
        cc[-max_shift:],
        cc[:max_shift + 1]
    ))

    shift = np.argmax(np.abs(cc)) - max_shift

    # Positive result means sig2 arrived later than sig1
    delay = -shift / fs

    return delay

# ==========================================
# 7. CALCULATE ALL MICROPHONE PAIR DELAYS
# ==========================================

pair_delays = []

pair_indices = []

print("\n===== GCC-PHAT RESULTS =====")

for i in range(4):

    for j in range(i + 1, 4):

        baseline = np.linalg.norm(
            mic_positions[j] - mic_positions[i]
        )

        max_tau = baseline / SOUND_SPEED

        delay = gcc_phat(
            microphone_signals[i],
            microphone_signals[j],
            FS,
            max_tau
        )

        pair_delays.append(delay)
        pair_indices.append((i, j))

        print(
            f"MIC {i+1} to MIC {j+1}: "
            f"{delay * 1000:.4f} ms"
        )

# ==========================================
# 8. ESTIMATE SOURCE DIRECTION
# ==========================================

A = []
b = []

for delay, (i, j) in zip(pair_delays, pair_indices):

    baseline = mic_positions[j] - mic_positions[i]

    A.append(-baseline / SOUND_SPEED)
    b.append(delay)

A = np.array(A)
b = np.array(b)

direction, residuals, rank, singular_values = (
    np.linalg.lstsq(A, b, rcond=None)
)

# Direction vector components
ux, uy = direction

estimated_angle = np.degrees(
    np.arctan2(ux, uy)
) % 360

# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

print("\n===== DIRECTION ESTIMATION =====")

print("Actual angle:", SOURCE_ANGLE, "degrees")

print(
    "Estimated angle:",
    round(estimated_angle, 2),
    "degrees"
)

print(
    "Direction vector:",
    np.round(direction, 4)
)

# Circular angular error
error = (
    estimated_angle - SOURCE_ANGLE + 180
) % 360 - 180

print("Angular error:", round(error, 2), "degrees")

# ==========================================
# 10. VISUALIZE MICROPHONE ARRAY
# ==========================================

fig, ax = plt.subplots(figsize=(8, 8))

circle = plt.Circle(
    (0, 0),
    RADIUS,
    fill=False,
    linestyle="--"
)

ax.add_patch(circle)

ax.scatter(
    mic_positions[:, 0],
    mic_positions[:, 1],
    s=180,
    label="Microphones"
)

for i, (x, y) in enumerate(mic_positions):

    ax.text(
        x,
        y + 0.008,
        f"MIC {i+1}",
        ha="center"
    )

ax.scatter(
    0, 0,
    marker="+",
    s=150,
    label="Centre"
)

ax.scatter(
    source[0],
    source[1],
    marker="*",
    s=250,
    label="Actual Source"
)

# Estimated direction arrow
estimated_rad = np.radians(estimated_angle)

arrow_length = 0.8

ax.arrow(
    0,
    0,
    arrow_length * np.sin(estimated_rad),
    arrow_length * np.cos(estimated_rad),
    head_width=0.025,
    length_includes_head=True,
    color="red",
    label="Estimated Direction"
)

ax.set_title(
    f"Actual: {SOURCE_ANGLE} degrees | "
    f"Estimated: {estimated_angle:.2f} degrees"
)

ax.set_xlabel("X Position (metres)")
ax.set_ylabel("Y Position (metres)")

ax.set_xlim(-0.2, 1.2)
ax.set_ylim(-0.2, 1.2)

ax.set_aspect("equal")
ax.grid(True)
ax.legend()

plt.tight_layout()
plt.show()

print("\nFour-microphone GCC-PHAT simulation completed!")
