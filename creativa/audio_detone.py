"""Remove sustained tones (a sung/synth chord) from a stretch of audio, keep the noise-like sounds.

Usage: audio_detone.py IN.mp4 OUT.wav START END
Writes the whole track as 48 kHz stereo WAV. Inside START..END every STFT bin that stands
more than THRESH dB above the local spectral floor is pulled down to that floor (phase kept).
Wind, cloth, footsteps are broadband and pass; a held chord is a set of narrow peaks and goes.
Edges cross over in 0.15 s so the processed stretch cannot click.
"""
import subprocess
import sys
import wave

import numpy as np

FFMPEG = "C:/ffmpeg/bin/ffmpeg.exe"
SR = 48000
N, HOP = 4096, 1024
THRESH = 8.0       # dB above the local floor that counts as a tone
FLOOR_BINS = 15    # ±15 bins ≈ ±175 Hz for the running median
F_LO, F_HI = 60, 8000
XFADE = 0.15


def stft_detone(x):
    win = np.sqrt(np.hanning(N + 1)[:-1])           # sqrt-Hann analysis + synthesis, 75 % overlap
    pad = np.concatenate([np.zeros(N), x, np.zeros(N)])
    out = np.zeros_like(pad)
    norm = np.zeros_like(pad)
    freqs = np.fft.rfftfreq(N, 1 / SR)
    band = np.where((freqs > F_LO) & (freqs < F_HI))[0]
    for i in range(0, len(pad) - N, HOP):
        spec = np.fft.rfft(pad[i:i + N] * win)
        mag = np.abs(spec)
        db = 20 * np.log10(mag + 1e-12)
        floor = db.copy()
        for j in band:
            floor[j] = np.median(db[max(0, j - FLOOR_BINS):j + FLOOR_BINS + 1])
        hot = band[(db[band] - floor[band]) > THRESH]
        # widen each tone by one bin either side: a partial leaks into its neighbours
        hot = np.unique(np.clip(np.concatenate([hot - 1, hot, hot + 1]), 0, len(spec) - 1))
        scale = np.ones_like(mag)
        scale[hot] = np.minimum(1.0, 10 ** (floor[hot] / 20) / (mag[hot] + 1e-12))
        out[i:i + N] += np.fft.irfft(spec * scale, N) * win
        norm[i:i + N] += win ** 2
    out = out / np.maximum(norm, 1e-9)
    return out[N:N + len(x)]


src, dst, start, end = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
raw = subprocess.run([FFMPEG, "-v", "error", "-i", src, "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
                     capture_output=True, check=True).stdout
y = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).astype(np.float64)

a, b = int(start * SR), int(end * SR)
f = int(XFADE * SR)
ramp = np.ones(b - a)
ramp[:f] = np.linspace(0, 1, f)
ramp[-f:] = np.linspace(1, 0, f)
for ch in range(2):
    seg = y[a:b, ch]
    clean = stft_detone(seg)
    y[a:b, ch] = seg * (1 - ramp) + clean * ramp

pcm = (np.clip(y, -1, 1) * 32767).astype("<i2")
with wave.open(dst, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print(dst, f"{len(y) / SR:.3f}s")
