"""Objective checks for generated songs: length, tempo, loudness, energy curve. Usage: music_measure.py FILE..."""
import re
import subprocess
import sys

import numpy as np

FFMPEG = "C:/ffmpeg/bin/ffmpeg.exe"
SR = 11025


def pcm(path):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def tempo(y):
    hop = 128
    frames = len(y) // hop
    energy = np.sqrt(np.mean(y[: frames * hop].reshape(frames, hop) ** 2, axis=1))
    onset = np.maximum(0, np.diff(np.log(energy + 1e-6)))
    onset -= onset.mean()
    ac = np.correlate(onset, onset, "full")[len(onset) - 1:]
    fps = SR / hop
    lags = np.arange(len(ac))
    bpm = 60 * fps / np.maximum(lags, 1)
    window = (bpm >= 70) & (bpm <= 190)
    best = lags[window][np.argmax(ac[window])]
    return 60 * fps / best


def loudness(path):
    err = subprocess.run([FFMPEG, "-hide_banner", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    return re.findall(r"I:\s+(-?[\d.]+) LUFS", err)[-1], re.findall(r"Peak:\s+(-?[\d.]+) dBFS", err)[-1]


for path in sys.argv[1:]:
    y = pcm(path)
    seg = [20 * np.log10(np.sqrt(np.mean(y[a * SR:(a + 10) * SR] ** 2)) + 1e-9) for a in range(0, len(y) // SR, 10)]
    lufs, tp = loudness(path)
    print(f"{path.split('/')[-1][:8]}  {len(y) / SR:.1f}s  tempo~{tempo(y):.1f} bpm  {lufs} LUFS  TP {tp} dBFS")
    print("   energy dB per 10 s:", " ".join(f"{v:.0f}" for v in seg))
