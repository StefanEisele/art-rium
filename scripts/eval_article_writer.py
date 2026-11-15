"""
Run the article writer on real series from the database and write a report,
without touching the website repository or starting the server.

  python scripts/eval_article_writer.py --series "Alteration" --series "Calm in Chaos"
  python scripts/eval_article_writer.py --series "Alteration" --model gemma4:26b --drafts 3

Reports land in storage/article_eval/<timestamp>/ (one Markdown file per
series and model, plus summary.md). Read-only on the database.
"""
import argparse
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from core.config import settings  # noqa: E402
from core.db import AsyncSessionLocal  # noqa: E402
from core.models import Image, ImageSeries, ImageSeriesItem  # noqa: E402
from services.article_writer import checks, pipeline  # noqa: E402
from services.article_writer import facts as facts_mod  # noqa: E402
from services.image.rendition import resolve_image_path  # noqa: E402


async def load_series(title: str) -> tuple[ImageSeries, list[Image], dict[int, int]]:
    async with AsyncSessionLocal() as db:
        series = (await db.execute(select(ImageSeries).where(ImageSeries.title == title))).scalars().first()
        if series is None:
            raise SystemExit(f"No series titled {title!r}")
        images = (await db.execute(
            select(Image).join(ImageSeriesItem, ImageSeriesItem.image_id == Image.id)
            .where(ImageSeriesItem.series_id == series.id).order_by(ImageSeriesItem.position)
        )).scalars().all()
        images = list(images)[:6]
        return series, images, await facts_mod.prompt_siblings(db, images)


def body_of(mode: str, slots: dict) -> str:
    if mode == "work":
        return "\n\n".join(slots["body"])
    if mode == "essay":
        parts = list(slots["intro"])
        for mv in slots["movements"]:
            parts.append(f"## {mv['heading']}")
            parts.extend(mv["body"])
        return "\n\n".join(parts)
    parts = [f"## Problem\n\n{slots['problem']}", f"## Approach\n\n{slots['solution_intro']}", "## Steps"]
    parts += [f"{i}. {s}" for i, s in enumerate(slots["steps"], 1)]
    parts += [f"```{c['language']}\n{c['code']}\n```" for c in slots["code_blocks"]]
    parts += [f"## Result\n\n{slots['result']}", f"## Why it matters\n\n{slots['why_it_matters']}"]
    return "\n\n".join(parts)


def report(series: str, mode: str, model: str, seconds: float, result: dict) -> str:
    lines = [f"# {series} — {mode} — {model}", "", f"{seconds / 60:.1f} min", ""]
    first = next(iter(result.values()), {})
    if first.get("looks"):
        lines += ["**Look (qwen3-vl)**", "", *[f"{i}. {see}" for i, see in enumerate(first["looks"], 1)], ""]
    for lang, slots in result.items():
        body = body_of(mode, slots)
        words = checks.Doc.parse(pipeline.to_checkable(mode, body)).words()
        lines += [
            f"## {lang.upper()} · {words} words",
            "",
            f"- **Title:** {slots['title']} ({len(slots['title'])} chars)",
            f"- **Keyphrase:** {slots['focus_keyphrase']}",
            f"- **Excerpt:** {slots['excerpt']} ({len(slots['excerpt'])})",
            f"- **Meta:** {slots['meta_description']} ({len(slots['meta_description'])})",
            f"- **Tags:** {', '.join(slots['tags'])}",
            "",
            body,
            "",
            "**Alt texts**",
            "",
            *[f"{i}. {a}" for i, a in enumerate(slots.get("alts") or [], 1)],
            "",
            "**Critic**",
            "",
            *([f"- {c}" for c in slots.get("critic") or []] or ["- nothing flagged"]),
            "",
            "**Open findings**",
            "",
            *([f"- {r}" for r in slots.get("review") or []] or ["- none"]),
            "",
        ]
        for i, draft in enumerate(slots.get("drafts") or [], 1):
            lines += [
                f"<details><summary>Draft {i} · score {draft['score']:g} · facts used {draft.get('coverage', 0)}</summary>",
                "",
                *[f"- {f}" for f in draft["findings"]],
                "",
                draft["text"],
                "",
                "</details>",
                "",
            ]
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", action="append", required=True)
    parser.add_argument("--mode", default="work", choices=pipeline.MODES)
    parser.add_argument("--langs", default="en,de")
    parser.add_argument("--drafts", type=int, default=settings.article_drafts_per_language)
    parser.add_argument("--model", default=settings.ollama_article_model)
    parser.add_argument("--model-de", default=settings.ollama_article_model_de, help="Own model for German")
    parser.add_argument("--look-model", default=settings.ollama_article_look_model)
    parser.add_argument("--notes", default=None, help="Use these notes instead of the series notes")
    parser.add_argument("--notes-file", default=None, help="Read the notes from this UTF-8 file")
    parser.add_argument("--out", default=str(settings.storage_dir / "article_eval"))
    args = parser.parse_args()

    if args.notes_file:
        args.notes = Path(args.notes_file).read_text(encoding="utf-8").strip()
    settings.ollama_article_model = args.model
    settings.ollama_article_look_model = args.look_model
    settings.ollama_article_model_de = args.model_de
    settings.article_drafts_per_language = args.drafts
    out_dir = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    async def progress(message: str) -> None:
        print(f"  {datetime.now():%H:%M:%S} {message}", flush=True)

    summary = [f"# Article writer eval — {args.model}, {args.drafts} draft(s)/language", ""]
    for title in args.series:
        series, images, siblings = await load_series(title)
        print(f"\n== {title}: {len(images)} images", flush=True)
        started = time.time()
        result = await pipeline.write_article(
            [resolve_image_path(i) for i in images], images, mode=args.mode,
            series_name=series.title, notes=args.notes if args.notes is not None else series.notes,
            languages=tuple(args.langs.split(",")), progress=progress, siblings=siblings,
        )
        seconds = time.time() - started
        name = f"{pipeline._slug(title)}.{args.mode}.{pipeline._slug(args.model)}" + (f".de-{pipeline._slug(args.model_de)}" if args.model_de else "")
        (out_dir / f"{name}.md").write_text(report(title, args.mode, args.model, seconds, result), encoding="utf-8")
        (out_dir / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        for lang, slots in result.items():
            summary.append(f"- {title} {lang}: {len(slots.get('review') or [])} open finding(s), {seconds / 60:.1f} min")
        print(f"   done in {seconds / 60:.1f} min → {out_dir / name}.md", flush=True)
    (out_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"\nReports: {out_dir}")


if __name__ == "__main__":
    asyncio.run(main())
