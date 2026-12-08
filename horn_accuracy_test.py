"""
Accuracy test with a REAL vehicle horn recording (no hardware needed).

Takes horn.wav.mp3, places it at known angles around the 4-mic circular array
(using simulate() from simulate_array_test.py), adds noise, and reports the
direction error. Use the output table/plot in your report.
"""
import numpy as np
import librosa
from simulate_array_test import simulate, angdiff
from gcc_phat_circular_test import estimate_direction, FS

horn, _ = librosa.load("horn.wav.mp3", sr=FS, mono=True)
horn = horn[int(0.5 * FS):int(4.5 * FS)]            # same section your real_audio_gcc_test.py uses
BLOCK = 4096

def run(snr_db, angles=range(0, 360, 15), blocks_per_angle=5):
    errors = []
    for a in angles:
        sig = simulate(a, snr_db=snr_db, seed=a, source=horn)
        est = []
        for k in range(blocks_per_angle):
            s = k * BLOCK * 2
            est.append(estimate_direction(sig[:, s:s + BLOCK]))
        rad = np.radians(est)
        mean_est = np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360
        errors.append(angdiff(mean_est, a))
    return np.array(errors)

print(f"{'SNR (dB)':>9} | {'mean err':>8} | {'median':>6} | {'max':>6} | within 10 deg")
for snr in (30, 20, 10, 5, 0, -5):
    e = run(snr)
    print(f"{snr:>9} | {e.mean():7.1f}° | {np.median(e):5.1f}° | {e.max():5.1f}° | {np.mean(e <= 10) * 100:4.0f}%")