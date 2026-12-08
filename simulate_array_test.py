"""
Hardware-free check of the circular-array pipeline.

Builds synthetic 4-channel recordings (what the INMP441 array would hear) for
sources at known angles, runs your estimate_direction() from
gcc_phat_circular_test.py, and prints the error. Also writes a 4-channel WAV
you can upload to dashboard.py.

Angle convention (same as your code): 0 deg = front, 90 deg = right,
measured clockwise, mics at 0/90/180/270 on a circle of RADIUS metres.
"""
import wave
import numpy as np
from gcc_phat_circular_test import estimate_direction, MIC_POSITIONS, FS, SOUND_SPEED


def simulate(angle_deg, seconds=0.5, snr_db=10.0, seed=0, source=None):
    rng = np.random.default_rng(seed)
    n = int(FS * seconds)
    s = source if source is not None else rng.standard_normal(n)
    n = len(s)
    th = np.radians(angle_deg)
    u = np.array([np.sin(th), np.cos(th)])          # unit vector toward the source
    # plane wave: a mic closer to the source hears it earlier
    t = -(MIC_POSITIONS @ u) / SOUND_SPEED
    S = np.fft.rfft(s)
    f = np.fft.rfftfreq(n, 1 / FS)
    mics = np.array([np.fft.irfft(S * np.exp(-2j * np.pi * f * ti), n) for ti in t])
    sig_pow = np.mean(mics ** 2)
    noise = rng.standard_normal(mics.shape) * np.sqrt(sig_pow / 10 ** (snr_db / 10))
    return mics + noise


def angdiff(a, b):
    return abs((a - b + 180) % 360 - 180)


def save_wav(path, data, fs=FS):
    data = data / (np.max(np.abs(data)) + 1e-12) * 0.8
    pcm = (data.T * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(data.shape[0]); w.setsampwidth(2); w.setframerate(fs)
        w.writeframes(pcm.tobytes())


if __name__ == "__main__":
    print(f"FS={FS}  mics (x,y) m:\n{np.round(MIC_POSITIONS, 3)}\n")
    for snr in (20, 10, 0):
        errs = []
        for a in range(0, 360, 15):
            est = estimate_direction(simulate(a, snr_db=snr, seed=a))
            errs.append(angdiff(est, a))
        print(f"SNR {snr:>3} dB: mean error {np.mean(errs):5.1f} deg, max {np.max(errs):5.1f} deg")
    print("\nSpot checks (true -> estimated):")
    for a in (0, 30, 90, 135, 180, 250, 315):
        print(f"  {a:>3} -> {estimate_direction(simulate(a, snr_db=20, seed=1))}")
    save_wav("sim_4ch_120deg.wav", simulate(120, seconds=3, snr_db=15, seed=5))
    print("\nWrote sim_4ch_120deg.wav (source at 120 deg)")