"""Find sustained tonal components (hums, drones, sung notes) in a stretch of audio.

Usage: audio_tones.py FILE START END
Prints, per 0.5 s window, the strongest peaks that stand well above the local spectral
floor, with note names — wind, cloth and footsteps are broadband and do not show up.
"""
import subprocess
import sys

import numpy as np

FFMPEG = "C:/ffmpeg/bin/ffmpeg.exe"
SR = 48000
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note(f):
    m = 69 + 12 * np.log2(f / 440)
    n = int(round(m))
    return f"{NAMES[n % 12]}{n // 12 - 1}{(m - n) * 100:+.0f}c"


path, start, end = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
raw = subprocess.run([FFMPEG, "-v", "error", "-ss", str(start), "-to", str(end), "-i", path,
                      "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
y = np.frombuffer(raw, dtype=np.float32)

win = SR // 2
freqs = np.fft.rfftfreq(win * 2, 1 / SR)          # zero-padded for finer bins
band = (freqs > 60) & (freqs < 4000)
for i in range(0, len(y) - win, win):
    seg = y[i:i + win] * np.hanning(win)
    spec = 20 * np.log10(np.abs(np.fft.rfft(seg, win * 2)) + 1e-9)
    s, f = spec[band], freqs[band]
    # local floor: running median over ~60 Hz
    k = 31
    floor = np.array([np.median(s[max(0, j - k):j + k]) for j in range(len(s))])
    prom = s - floor
    peaks = [j for j in range(1, len(s) - 1) if prom[j] > 18 and s[j] >= s[j - 1] and s[j] >= s[j + 1]]
    peaks = sorted(peaks, key=lambda j: -s[j])[:4]
    rms = 20 * np.log10(np.sqrt(np.mean(y[i:i + win] ** 2)) + 1e-9)
    desc = "  ".join(f"{f[j]:7.1f}Hz {note(f[j]):>8} +{prom[j]:.0f}dB" for j in peaks)
    print(f"{start + i / SR:6.1f}s  rms {rms:5.1f}  {desc}")
