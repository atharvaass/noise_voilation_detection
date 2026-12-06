

import numpy as np

def estimate_direction():
    fs = 44100
    sound_speed = 343
    mic_distance = 0.10

    np.random.seed(42)
    mic1 = np.random.randn(fs)

    delay_samples = 8
    mic2 = np.concatenate([
        np.zeros(delay_samples),
        mic1[:-delay_samples]
    ])

    n = len(mic1) + len(mic2)

    SIG1 = np.fft.rfft(mic1, n=n)
    SIG2 = np.fft.rfft(mic2, n=n)

    R = SIG1 * np.conj(SIG2)
    R /= np.abs(R) + 1e-10

    cc = np.fft.irfft(R, n=n)

    max_shift = int(fs * mic_distance / sound_speed)

    cc = np.concatenate([
        cc[-max_shift:],
        cc[:max_shift + 1]
    ])

    shift = np.argmax(np.abs(cc)) - max_shift
    delay = shift / fs

    sin_theta = delay * sound_speed / mic_distance
    sin_theta = np.clip(sin_theta, -1, 1)

    angle = np.degrees(np.arcsin(sin_theta))

    return round(angle, 2)
