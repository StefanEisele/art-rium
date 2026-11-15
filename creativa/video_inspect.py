"""Contact strip + seam check for finished chain clips. Usage: video_inspect.py OUTDIR KEY [KEY ...] | all"""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image as PI
from PIL import ImageChops, ImageStat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import settings  # noqa: E402
from core.db import engine  # noqa: E402
from core.models import Image, Video  # noqa: E402
from services.image.rendition import resolve_image_path  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402

from video_plan import chain  # noqa: E402

FFMPEG = "C:/ffmpeg/bin/ffmpeg.exe"
FFPROBE = "C:/ffmpeg/bin/ffprobe.exe"


def probe(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "stream=codec_type,width,height,r_frame_rate,nb_frames",
                          "-show_entries", "format=duration", "-of", "json", str(path)], capture_output=True, text=True)
    return json.loads(out.stdout)


def frame(path, t, sseof=False):
    args = [FFMPEG, "-v", "error"] + (["-sseof", str(t)] if sseof else ["-ss", str(t)]) + \
           ["-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]
    import io
    return PI.open(io.BytesIO(subprocess.run(args, capture_output=True).stdout)).convert("RGB")


def diff(a, b):
    a = a.resize((180, 320)); b = b.resize((180, 320))
    return round(sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3, 1)


async def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(Path(__file__).with_name("video_jobs.json").read_text())
    keys = sys.argv[2:]
    plan = [c for c in chain() if c[0] in jobs and (keys == ["all"] or c[0] in keys)]
    async with AsyncSession(engine) as s:
        for key, title, first, last, seconds, _ in plan:
            v = await s.get(Video, jobs[key]["id"])
            if v is None or not v.filepath:
                print(key, "not ready", v.status if v else None); continue
            path = settings.storage_dir / v.filepath
            p = probe(path)
            vs = next(x for x in p["streams"] if x["codec_type"] == "video")
            has_audio = any(x["codec_type"] == "audio" for x in p["streams"])
            dur = float(p["format"]["duration"])
            frames = [frame(path, dur * f) for f in (0, .25, .5, .75)] + [frame(path, -0.1, sseof=True)]
            src_a = PI.open(resolve_image_path(await s.get(Image, first))).convert("RGB")
            src_b = PI.open(resolve_image_path(await s.get(Image, last))).convert("RGB")
            print(f"{key}: {vs['width']}x{vs['height']} {vs['r_frame_rate']} {dur:.2f}s frames={vs.get('nb_frames')} "
                  f"audio={has_audio} | start~img {diff(frames[0], src_a)}  end~img {diff(frames[-1], src_b)}  "
                  f"(0 = identical) | {path}")
            strip = PI.new("RGB", (5 * 216, 384), "white")
            for k, f in enumerate(frames):
                f = f.copy(); f.thumbnail((216, 384)); strip.paste(f, (k * 216, 0))
            strip.save(out / f"{key}.jpg", quality=85)


asyncio.run(main())
