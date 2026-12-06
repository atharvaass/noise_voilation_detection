
import serial
import time
import numpy as np

# ESP32 connection
PORT = "COM7"
BAUD_RATE = 115200

# Collect 4096 samples per channel
BLOCK_SIZE = 4096

channels = [[], [], [], []]

try:
    esp32 = serial.Serial(PORT, BAUD_RATE, timeout=2)
    time.sleep(2)

    print("ESP32 connected!")
    print("Collecting four-channel data...\n")

    while True:
        line = esp32.readline().decode(
            "utf-8", errors="ignore"
        ).strip()

        if not line:
            continue

        values = line.split(",")

        if len(values) != 4:
            continue

        try:
            samples = list(map(int, values))
        except ValueError:
            continue

        for i in range(4):
            channels[i].append(samples[i])

        if len(channels[0]) >= BLOCK_SIZE:

            audio_block = np.array(channels)

            print("\nFour-channel block collected!")
            print("Shape:", audio_block.shape)

            print("First 10 samples from each channel:")

            for i in range(4):
                print(f"MIC{i+1}:", audio_block[i][:10])

            for i in range(4):
                print(
                    f"MIC{i+1}: "
                    f"Mean={np.mean(audio_block[i]):.2f}, "
                    f"Std={np.std(audio_block[i]):.2f}"
                )

            # Clear buffers for the next block
            channels = [[], [], [], []]

except serial.SerialException as error:
    print("Serial connection error:", error)

except KeyboardInterrupt:
    print("\nData collection stopped.")

finally:
    if "esp32" in locals() and esp32.is_open:
        esp32.close()
