"""Assemble the Existential Echoes story film + export single clips.

Usage: video_assemble.py OUTDIR

- Chain order S01, T01-02, S02, ... S10. Every clip after the first drops its frame 0,
  which duplicates the previous clip's last frame (both are the same source image).
- Audio is cut per clip to exactly its video length, so 19 joins cannot drift,
  with 15 ms ramps at each seam against clicks.
- Single clips are copied unchanged next to the film with readable names.
"""
import asyncio
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import settings  # noqa: E402
from core.db import engine  # noqa: E402
from core.models import Video  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402

from video_plan import chain  # noqa: E402

FFMPEG = "C:/ffmpeg/bin/ffmpeg.exe"
FFPROBE = "C:/ffmpeg/bin/ffprobe.exe"
FPS = 24
RAMP = 0.015


def nb_frames(path: Path) -> int:
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_packets",
                          "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True)
    return int(out.stdout.strip())


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


async def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(Path(__file__).with_name("video_jobs.json").read_text())
    clips = []
    async with AsyncSession(engine) as s:
        for key, title, *_ in chain():
            v = await s.get(Video, jobs[key]["id"])
            if v is None or not v.filepath:
                sys.exit(f"{key} has no finished file (status {v.status if v else None})")
            clips.append((key, title, settings.storage_dir / v.filepath))

    singles = out / "clips"; singles.mkdir(exist_ok=True)
    for n, (key, title, path) in enumerate(clips, 1):
        name = title.replace("EE ", "").replace("→", "-")
        shutil.copy2(path, singles / f"{n:02d}_{key}_{slug(name)}.mp4")

    inputs, parts, labels = [], [], []
    for i, (_, _, path) in enumerate(clips):
        inputs += ["-i", str(path)]
        skip = 0 if i == 0 else 1
        frames = nb_frames(path) - skip
        dur = frames / FPS
        parts.append(f"[{i}:v]trim=start_frame={skip}:end_frame={skip + frames},setpts=PTS-STARTPTS,"
                     f"fps={FPS},format=yuv420p[v{i}]")
        parts.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo,"
                     f"atrim=start={skip / FPS:.6f},asetpts=PTS-STARTPTS,apad,atrim=0:{dur:.6f},"
                     f"afade=t=in:d={RAMP},afade=t=out:st={dur - RAMP:.6f}:d={RAMP}[a{i}]")
        labels.append(f"[v{i}][a{i}]")
    graph = ";".join(parts) + ";" + "".join(labels) + f"concat=n={len(clips)}:v=1:a=1[v][a]"

    film = out / "Existential_Echoes_creAtIva_AR_2K.mp4"
    cmd = [FFMPEG, "-y", "-v", "error", *inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
           "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-profile:v", "high", "-pix_fmt", "yuv420p",
           "-r", str(FPS), "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(film)]
    subprocess.run(cmd, check=True)
    print(film)


asyncio.run(main())
