"""Record 4 mics from the ESP32, show levels, save a WAV, estimate direction.
Keep this file next to gcc_phat_circular_test.py. Close the Arduino Serial Monitor first."""
import time
import wave

import numpy as np
import serial

from gcc_phat_circular_test import estimate_direction

PORT = "COM7"          # change if Tools > Port shows another number
NAMES = ["Front", "Right", "Rear", "Left"]


def record(esp):
    esp.reset_input_buffer()
    esp.write(b"r")
    deadline = time.time() + 5
    while time.time() < deadline:
        line = esp.readline().strip()
        if line == b"ERROR":
            raise RuntimeError("ESP32 could not record: check jumpers 4-7 and 5-15")
        if line.startswith(b"DATA "):
            frames = int(line.split()[1])
            raw = esp.read(frames * 8)
            if len(raw) != frames * 8:
                raise RuntimeError("Transfer was cut off, try again")
            return np.frombuffer(raw, dtype="<i2").reshape(frames, 4)
    raise RuntimeError("No reply: check the port and press RESET on the board")


with serial.Serial(PORT, 921600, timeout=3) as esp:
    time.sleep(2)
    while True:
        input("\nPress Enter, then make a steady sound (Ctrl+C to quit)")
        data = record(esp)
        with wave.open("capture.wav", "wb") as f:
            f.setnchannels(4)
            f.setsampwidth(2)
            f.setframerate(48000)
            f.writeframes(data.tobytes())
        signals = data.T.astype(float) / 32768
        signals -= signals.mean(axis=1, keepdims=True)
        for name, s in zip(NAMES, signals):
            print(f"{name:5s} {20 * np.log10(s.std() + 1e-12):6.1f} dBFS")
        print("Direction:", estimate_direction(signals), "degrees")