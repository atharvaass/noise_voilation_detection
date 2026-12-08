
import numpy as np

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

FS = 48000
SOUND_SPEED = 343
RADIUS = 0.05

# Four microphones: Front, Right, Rear, Left
MIC_ANGLES = np.array([0, 90, 180, 270])

ANGLES_RAD = np.radians(MIC_ANGLES)

MIC_POSITIONS = np.column_stack((
    RADIUS * np.sin(ANGLES_RAD),
    RADIUS * np.cos(ANGLES_RAD)
))


# ==========================================
# GCC-PHAT FUNCTION
# ==========================================

def gcc_phat(sig1, sig2, fs, max_tau):

    n = len(sig1) + len(sig2)

    SIG1 = np.fft.rfft(sig1, n=n)
    SIG2 = np.fft.rfft(sig2, n=n)

    R = SIG1 * np.conj(SIG2)
    R /= np.abs(R) ** 0.7 + 1e-10

    # keep only the band where vehicle sound is strong and the array
    # does not alias (spacing ~7-10 cm -> below ~2.5 kHz)
    freqs = np.fft.rfftfreq(n, 1 / fs)
    R[(freqs < 200) | (freqs > 2500)] = 0

    up = 8   # finer delay resolution than whole samples
    cc = np.fft.irfft(R, n=n * up)

    max_shift = int(np.ceil(max_tau * fs * up)) + 2 * up

    cc = np.concatenate((
        cc[-max_shift:],
        cc[:max_shift + 1]
    ))

    shift = np.argmax(np.abs(cc)) - max_shift

    return -shift / (fs * up)


# ==========================================
# FOUR-MICROPHONE DIRECTION ESTIMATION
# ==========================================

def estimate_direction(microphone_signals):

    microphone_signals = np.asarray(microphone_signals)

    if microphone_signals.ndim != 2:
        raise ValueError(
            "Input must have shape (4, number_of_samples)"
        )

    if microphone_signals.shape[0] != 4:
        raise ValueError(
            "Exactly four microphone channels are required."
        )

    if microphone_signals.shape[1] < 32:
        raise ValueError("Not enough audio samples.")

    if not np.all(np.isfinite(microphone_signals)):
        raise ValueError("Audio contains invalid values.")

    pair_delays = []
    pair_indices = []

    for i in range(4):

        for j in range(i + 1, 4):

            baseline = np.linalg.norm(
                MIC_POSITIONS[j] - MIC_POSITIONS[i]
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

    # Least-squares direction estimation
    A = []
    b = []

    for delay, (i, j) in zip(pair_delays, pair_indices):

        baseline = (
            MIC_POSITIONS[j] - MIC_POSITIONS[i]
        )

        A.append(-baseline / SOUND_SPEED)
        b.append(delay)

    A = np.array(A)
    b = np.array(b)

    direction, residuals, rank, singular_values = (
        np.linalg.lstsq(A, b, rcond=None)
    )

    ux, uy = direction

    estimated_angle = np.degrees(
        np.arctan2(ux, uy)
    ) % 360

    return round(float(estimated_angle), 2)
