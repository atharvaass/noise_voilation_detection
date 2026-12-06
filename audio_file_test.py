
import librosa
import numpy as np

# Load the downloaded MP3 recording
file_path = "horn.wav.mp3"

audio, sample_rate = librosa.load(
    file_path,
    sr=None,
    mono=True
)

print("===== AUDIO FILE INFORMATION =====")
print("Sample rate:", sample_rate, "Hz")
print("Duration:", round(len(audio) / sample_rate, 2), "seconds")
print("Number of samples:", len(audio))
print("Audio channels: Mono")
print("Signal standard deviation:", np.std(audio))

print("\nFirst 10 samples:")
print(audio[:10])

import matplotlib.pyplot as plt

time_axis = np.arange(len(audio)) / sample_rate

plt.figure(figsize=(12, 4))
plt.plot(time_axis, audio)

plt.title("Vehicle Horn Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.tight_layout()
plt.show()