
import librosa
import numpy as np
import matplotlib.pyplot as plt

# Load real vehicle horn recording
audio, sample_rate = librosa.load(
    "horn.wav.mp3",
    sr=48000,
    mono=True
)

# Select a section containing the horn
start_time = 0.5
end_time = 4.5

start_sample = int(start_time * sample_rate)
end_sample = int(end_time * sample_rate)

horn_signal = audio[start_sample:end_sample]

print("Maximum amplitude:", np.max(np.abs(horn_signal)))
print("RMS amplitude:", np.sqrt(np.mean(horn_signal**2)))

# Display information
print("===== REAL AUDIO TEST =====")
print("Sample rate:", sample_rate)
print("Selected duration:", len(horn_signal) / sample_rate)
print("Number of samples:", len(horn_signal))
print("Standard deviation:", np.std(horn_signal))

# Plot selected audio
time_axis = np.arange(len(horn_signal)) / sample_rate

plt.figure(figsize=(12, 4))
plt.plot(time_axis, horn_signal)
plt.title("Selected Vehicle Horn Recording")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.show()
