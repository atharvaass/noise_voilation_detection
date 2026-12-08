"""
Reads the 4-channel stream from the ESP32-S3 (or a 4-channel WAV) and feeds your
existing GCC-PHAT code. Both sources give the same thing: a (4, N) float array
in the order Front, Right, Rear, Left.

    python mic_reader.py --port COM7          # live from ESP32
    python mic_reader.py --wav sim_4ch_120deg.wav   # no hardware needed
    python mic_reader.py --port COM7 --lagtest      # overhead-sound offset check
"""
import argparse
import struct
import time
import wave

import numpy as np

SYNC = b"\xa5\x5a"
HEADER = struct.Struct("<2sHH")        # sync, seq, frames
BLOCK = 4096                           # samples per channel per estimate (~85 ms at 48 kHz)
MIN_DBFS = -55.0                       # below this, don't trust a direction estimate


class SerialMicSource:
    def __init__(self, port, baud=2_000_000, timeout=1.0):
        import serial
        self.ser = serial.Serial(port, baud, timeout=timeout)
        self.ser.reset_input_buffer()
        self.buf = bytearray()
        self.last_seq = None
        self.gaps = 0

    def _fill(self, n):
        while len(self.buf) < n:
            chunk = self.ser.read(max(n - len(self.buf), self.ser.in_waiting, 1))
            if not chunk:
                raise TimeoutError("No data from ESP32 (check port / USB CDC settings)")
            self.buf.extend(chunk)

    def read_packet(self):
        while True:
            self._fill(HEADER.size)
            i = self.buf.find(SYNC)
            if i < 0:
                del self.buf[:-1]
                continue
            del self.buf[:i]
            self._fill(HEADER.size)
            _, seq, n = HEADER.unpack_from(self.buf)
            if n == 0 or n > 4096:           # false sync marker
                del self.buf[:1]
                continue
            total = HEADER.size + 4 * n * 2
            self._fill(total)
            payload = bytes(self.buf[HEADER.size:total])
            del self.buf[:total]
            return seq, np.frombuffer(payload, dtype="<i2").reshape(4, n)

    def read_block(self, num_samples):
        parts, have = [], 0
        while have < num_samples:
            seq, blk = self.read_packet()
            if self.last_seq is not None and seq != (self.last_seq + 1) & 0xFFFF:
                self.gaps += 1               # lost data: a block spanning it would be corrupt
                parts, have = [], 0
            self.last_seq = seq
            parts.append(blk)
            have += blk.shape[1]
        return np.concatenate(parts, axis=1)[:, :num_samples].astype(np.float64)

    def close(self):
        self.ser.close()


class WavMicSource:
    """4-channel 16-bit PCM WAV, played back in a loop like a live stream."""

    def __init__(self, path):
        with wave.open(path, "rb") as w:
            assert w.getnchannels() == 4 and w.getsampwidth() == 2, "need 4-ch 16-bit WAV"
            self.fs = w.getframerate()
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        self.data = raw.reshape(-1, 4).T.astype(np.float64)
        self.pos = 0
        self.gaps = 0

    def read_block(self, num_samples):
        idx = (self.pos + np.arange(num_samples)) % self.data.shape[1]
        self.pos += num_samples
        time.sleep(num_samples / self.fs)    # pace it like real time
        return self.data[:, idx]

    def close(self):
        pass


def dbfs(block):
    return 20 * np.log10(np.sqrt(np.mean((block / 32768.0) ** 2)) + 1e-10)


def lag_vs_ch0(block, max_lag=20):
    """Peak lag (samples) of each channel against channel 0, using PHAT weighting."""
    n = block.shape[1] * 2
    X = np.fft.rfft(block, n=n, axis=1)
    lags = []
    for ch in range(4):
        R = X[ch] * np.conj(X[0])
        R /= np.abs(R) + 1e-10
        cc = np.fft.irfft(R, n=n)
        cc = np.concatenate((cc[-max_lag:], cc[:max_lag + 1]))
        lags.append(int(np.argmax(np.abs(cc))) - max_lag)
    return lags


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--port")
    g.add_argument("--wav")
    ap.add_argument("--lagtest", action="store_true")
    args = ap.parse_args()

    from gcc_phat_circular_test import estimate_direction, FS
    src = SerialMicSource(args.port) if args.port else WavMicSource(args.wav)
    print(f"Using FS={FS} Hz from gcc_phat_circular_test.py - firmware SAMPLE_RATE must match.")

    try:
        while True:
            block = src.read_block(BLOCK)
            block -= block.mean(axis=1, keepdims=True)       # remove mic DC offset
            level = dbfs(block)
            rms = np.sqrt(np.mean(block ** 2, axis=1))
            line = f"level {level:6.1f} dBFS  ch rms F/R/B/L = " + " ".join(f"{r:7.0f}" for r in rms)
            if args.lagtest:
                line += f"  lags vs Front = {lag_vs_ch0(block)}"
            elif level > MIN_DBFS:
                line += f"  angle {estimate_direction(block):6.1f} deg"
            print(line + f"  gaps {src.gaps}")
    except KeyboardInterrupt:
        pass
    finally:
        src.close()


if __name__ == "__main__":
    main()