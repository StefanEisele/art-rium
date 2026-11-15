"""
The facts an article may use, read from the studio database.

Everything here is true by construction: model, LoRAs and their weights,
prompt subjects, post-processing, dates, and Stefan's own notes. The writer is
told to use these and nothing else, which is what keeps it from inventing a
"Stable Diffusion + ControlNet" workflow for a Z-Image series.

Pure functions over objects with Image-like attributes, so tests can pass
SimpleNamespace instances.
"""
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from core.loras import LORAS as LORA_REGISTRY
from services.article_writer import studio

_MONTHS = ("January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December")
_DIGITS_ONLY = re.compile(r"#?\s*\d[\d\s]*")
_TRIGGERS = {spec["trigger"].lower() for spec in LORA_REGISTRY if spec.get("trigger")}


@dataclass
class LoraUse:
    name: str
    strength: float
    own: bool | None
    about: str


@dataclass
class ImageFacts:
    number: int
    model: str
    width: int | None
    height: int | None
    subject: str          # the variable part of the prompt; "" if none could be found
    tail: str             # the fixed style part ("in the style of …"), "" if absent
    loras: list[LoraUse]
    post: list[str]
    created: date | None
    rating: int | None
    title: str
    notes: str
    seed: int | None = None
    prompt: str = ""      # the whole prompt as stored, for "same prompt" comparisons


@dataclass
class ArticleFacts:
    mode: str
    series: str
    notes: str
    images: list[ImageFacts]
    parent_series: str = ""
    has_singulart: bool = False
    videos: list[str] = field(default_factory=list)
    # image number → how many other images in my archive share its exact prompt
    siblings: dict[int, int] = field(default_factory=dict)

    @property
    def year(self) -> str:
        years = sorted({i.created.year for i in self.images if i.created})
        if not years:
            return str(date.today().year)
        return str(years[0]) if len(years) == 1 else f"{years[0]}–{years[-1]}"

    @property
    def models(self) -> list[str]:
        return list(dict.fromkeys(i.model for i in self.images if i.model))

    def numbers(self) -> set[str]:
        """Every number the facts contain, as written ("0.15", "1080", "6"). The
        checks use it to spot numbers the model made up."""
        found = set(re.findall(r"\d+(?:\.\d+)?", render(self)))
        found.add(str(len(self.images)))
        return found


# ── extraction ──────────────────────────────────────────────────────────────


def split_prompt(prompt: str | None) -> tuple[str, str]:
    """(subject, tail) of a prompt. Leading LoRA trigger words and the formula
    head are dropped; the tail is everything from "in the style of" on."""
    text = " ".join((prompt or "").split())
    if not text:
        return "", ""
    parts = [p.strip() for p in text.split(",")]
    while parts and parts[0].lower() in _TRIGGERS:
        parts.pop(0)
    text = ", ".join(parts)
    tail = ""
    cut = text.lower().find(studio.FORMULA_TAIL_START)
    if cut != -1:
        tail = text[cut:].strip(" ,.")
        text = text[:cut]
    head = studio.FORMULA_HEAD.lower()
    if text.lower().startswith(head):
        text = text[len(head):]
        text = re.sub(r"^\s*(?:of\b)?", "", text)
    subject = re.sub(r"\s+,", ",", text).strip(" ,.")
    return subject[:300], tail


def _lora_uses(raw: Any) -> list[LoraUse]:
    uses: list[LoraUse] = []
    for item in raw or []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        filename = str(item["name"])
        known = studio.LORAS.get(filename, {})
        name = known.get("name") or re.sub(r"\.safetensors$", "", filename)
        try:
            strength = round(float(item.get("strength", 0)), 2)
        except (TypeError, ValueError):
            continue
        if strength <= 0:
            continue
        uses.append(LoraUse(name=name, strength=strength, own=known.get("own"), about=known.get("about", "")))
    return uses


def _post_steps(image: Any) -> list[str]:
    steps: list[str] = []
    if getattr(image, "enhance_strength", None):
        steps.append("automatic tone correction")
    grain = getattr(image, "grain_strength", None)
    if grain:
        steps.append(f"film grain {grain}")
    detail = getattr(image, "detail_amount", None)
    if detail:
        steps.append(f"Detail Daemon {detail:.2f}")
    scale = getattr(image, "upscale_scale", None)
    if scale:
        model = studio.UPSCALERS.get(getattr(image, "upscale_model", "") or "", getattr(image, "upscale_model", "") or "")
        steps.append(f"upscaled {scale:g}x" + (f" with {model}" if model else ""))
    crop = getattr(image, "crop_box", None)
    if isinstance(crop, dict):
        aspect = crop.get("aspect") or "original"
        steps.append("edges trimmed" if aspect == "original" else f"cropped to {aspect}")
    return steps


def _created(image: Any) -> date | None:
    value = getattr(image, "created_at", None)
    if isinstance(value, datetime):
        return value.date()
    return value if isinstance(value, date) else None


def image_facts(number: int, image: Any) -> ImageFacts:
    subject, tail = split_prompt(getattr(image, "prompt", None))
    workflow = getattr(image, "workflow_name", "") or ""
    width = getattr(image, "crop_width", None) or getattr(image, "upscale_width", None) or getattr(image, "width", None)
    height = getattr(image, "crop_height", None) or getattr(image, "upscale_height", None) or getattr(image, "height", None)
    return ImageFacts(
        number=number,
        model=studio.WORKFLOWS.get(workflow, workflow),
        width=width,
        height=height,
        subject=subject,
        tail=tail,
        loras=_lora_uses(getattr(image, "loras", None)),
        post=_post_steps(image),
        created=_created(image),
        rating=getattr(image, "rating", None),
        title=(getattr(image, "title", None) or "").strip(),
        notes=(getattr(image, "notes", None) or "").strip(),
        seed=getattr(image, "seed", None),
        prompt=" ".join((getattr(image, "prompt", None) or "").split()),
    )


def collect(
    images: list[Any],
    *,
    mode: str,
    series_name: str | None,
    notes: str | None,
    parent_series: dict[str, str] | None = None,
    has_singulart: bool = False,
    video_descriptions: list[str] | None = None,
    siblings: dict[int, int] | None = None,
) -> ArticleFacts:
    return ArticleFacts(
        mode=mode,
        series=(series_name or "").strip(),
        notes=(notes or "").strip(),
        images=[image_facts(i, image) for i, image in enumerate(images, 1)],
        parent_series=(parent_series or {}).get("name", ""),
        has_singulart=has_singulart,
        videos=list(video_descriptions or []),
        siblings=dict(siblings or {}),
    )


async def prompt_siblings(db: Any, images: list[Any]) -> dict[int, int]:
    """Image number → how many other images in the archive have exactly the
    same prompt and are not part of this set. "The prompt gave seven images,
    four are here" is a decision the text can name or ask about."""
    from sqlalchemy import func, select
    from core.models import Image

    ids = [getattr(image, "id", None) for image in images]
    counts: dict[str, int] = {}
    out: dict[int, int] = {}
    for number, image in enumerate(images, 1):
        prompt = getattr(image, "prompt", None)
        if not prompt:
            continue
        if prompt not in counts:
            query = select(func.count()).select_from(Image).where(Image.prompt == prompt)
            known = [i for i in ids if i is not None]
            if known:
                query = query.where(Image.id.notin_(known))
            counts[prompt] = int((await db.execute(query)).scalar() or 0)
        if counts[prompt]:
            out[number] = counts[prompt]
    return out


# ── rendering for the prompt ────────────────────────────────────────────────


def _numbers_label(numbers: list[int], total: int) -> str:
    if len(numbers) == total and total > 1:
        return f"all {total} images"
    if len(numbers) == 1:
        return f"image {numbers[0]}"
    return "images " + ", ".join(str(n) for n in numbers[:-1]) + f" and {numbers[-1]}"


def _range(values: list[float]) -> str:
    lo, hi = min(values), max(values)
    fmt = (lambda v: f"{v:g}") if all(float(v).is_integer() and v >= 1 for v in values) else (lambda v: f"{v:.2f}")
    return fmt(lo) if lo == hi else f"{fmt(lo)}–{fmt(hi)}"


def _period(images: list[ImageFacts]) -> str:
    dates = sorted(i.created for i in images if i.created)
    if not dates:
        return ""
    first, last = dates[0], dates[-1]
    if (first.year, first.month) == (last.year, last.month):
        return f"{_MONTHS[first.month - 1]} {first.year}"
    if first.year == last.year:
        return f"{_MONTHS[first.month - 1]}–{_MONTHS[last.month - 1]} {first.year}"
    return f"{_MONTHS[first.month - 1]} {first.year} – {_MONTHS[last.month - 1]} {last.year}"


def _format(images: list[ImageFacts]) -> str:
    sizes = Counter((i.width, i.height) for i in images if i.width and i.height)
    if not sizes:
        return ""
    parts = []
    for (w, h), n in sizes.most_common():
        shape = "portrait" if h > w else "landscape" if w > h else "square"
        parts.append(f"{shape} {w} × {h} px" + ("" if len(sizes) == 1 else f" ({n})"))
    return ", ".join(parts)


def notable(facts: ArticleFacts) -> list[str]:
    """Facts that are unusual enough to carry the "how it was made" paragraph.
    Picked by rule, so the model does not have to guess what is interesting."""
    imgs = facts.images
    total = len(imgs)
    out: list[str] = []
    empty = [i.number for i in imgs if not i.subject or _DIGITS_ONLY.fullmatch(i.subject)]
    if empty and total > 1:
        out.append(f"{len(empty)} of the {total} prompts name no subject at all, only my fixed style template"
                   + (" and a digit string" if any(i.subject for i in imgs if i.number in empty) else "")
                   + ": no person, object or place. The figures and things in images "
                   + ", ".join(str(n) for n in empty) + " were not asked for.")
    subjects = {i.subject for i in imgs if i.subject}
    if total > 1 and len(subjects) == 1 and not empty:
        out.append(f"All {total} images come from one and the same prompt subject: \"{subjects.pop()}\".")

    # The same prompt more than once: the differences come from the seed (and the weights).
    by_prompt: dict[str, list[ImageFacts]] = defaultdict(list)
    for image in imgs:
        if image.prompt:
            by_prompt[image.prompt].append(image)
    for group in by_prompt.values():
        if len(group) < 2 or len(group) == total and len(subjects) == 1:
            continue
        settings_differ = len({_settings(i) for i in group}) > 1
        out.append(f"{_numbers_label([i.number for i in group], total).capitalize()} come from the exact same prompt, "
                   f"word for word; " + ("only the seed and the LoRA weights changed." if settings_differ
                                         else "only the seed changed."))
        if settings_differ:
            by_settings: dict[tuple, list[int]] = defaultdict(list)
            for image in group:
                by_settings[_settings(image)].append(image.number)
            twins = [nums for nums in by_settings.values() if len(nums) > 1]
            if twins:
                out.append("; ".join(f"{_numbers_label(nums, total)} share every setting except the seed" for nums in twins).capitalize() + ".")

    # Other images from the same prompts that did not make it into the set: a selection.
    left: dict[str, tuple[list[int], int]] = {}
    for image in imgs:
        extra = facts.siblings.get(image.number, 0)
        if extra and image.prompt:
            numbers, _ = left.get(image.prompt, ([], extra))
            left[image.prompt] = (numbers + [image.number], extra)
    for numbers, extra in left.values():
        kept = len(numbers)
        out.append(f"The prompt of {_numbers_label(numbers, total)} gave {kept + extra} saved images in my archive; "
                   f"{kept} {'is' if kept == 1 else 'are'} in this set, {extra} {'is' if extra == 1 else 'are'} not. "
                   "Why these were kept is known only if my NOTES say it.")
    return out


# The search phrase for a work page, fixed by rule when a NOTABLE carries the
# text. Left to the model, it came back as strings of search words ("same
# prompt different seeds", "ein Prompt viele Samen") that broke every sentence
# they were put in. (keyphrase, title part) per language.
_PHRASES = {
    "no_subject": {"en": ("prompt with no subject", "a prompt with no subject"),
                   "de": ("Prompt ohne Motiv", "ein Prompt ohne Motiv")},
    "same_prompt": {"en": ("one prompt with different seeds", "one prompt, many seeds"),
                    "de": ("ein Prompt mit verschiedenen Seeds", "ein Prompt, viele Seeds")},
}


def particular(facts: ArticleFacts, lang: str) -> tuple[str, str] | None:
    """(keyphrase, title part) for what is particular about the series, or None."""
    imgs = facts.images
    if len(imgs) > 1 and any(not i.subject or _DIGITS_ONLY.fullmatch(i.subject) for i in imgs):
        return _PHRASES["no_subject"][lang]
    prompts = [i.prompt for i in imgs if i.prompt]
    if len(prompts) > len(set(prompts)):
        return _PHRASES["same_prompt"][lang]
    return None


def _settings(image: ImageFacts) -> tuple:
    """Everything but the seed that shapes an image from its prompt."""
    return image.model, tuple(sorted((u.name, u.strength) for u in image.loras))


def render(facts: ArticleFacts) -> str:
    """The FACTS block of the writer prompts. English, plain lines."""
    imgs = facts.images
    total = len(imgs)
    lines: list[str] = []
    if facts.series:
        lines.append(f"SERIES TITLE: {facts.series}")
    head = f"IMAGES: {total}, image 1 is the cover."
    fmt = _format(imgs)
    if fmt:
        head += f" Format: {fmt}."
    period = _period(imgs)
    if period:
        head += f" Made {period}."
    lines.append(head)

    models = Counter(i.model for i in imgs if i.model)
    if models:
        model_text = ", ".join(m if n == total else f"{m} ({n} of {total})" for m, n in models.most_common())
        lines.append(f"MODEL: {model_text}, run in {studio.RUNTIME}.")

    by_lora: dict[str, list[tuple[int, LoraUse]]] = defaultdict(list)
    for image in imgs:
        for use in image.loras:
            by_lora[use.name].append((image.number, use))
    if by_lora:
        lines.append("LORAS (several are stacked on each image; the number is the weight, 1.0 = full strength):")
        for name, uses in sorted(by_lora.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            first = uses[0][1]
            line = f"- {name}: {_range([u.strength for _, u in uses])}, in {len(uses)} of {total} images."
            if first.own:
                line += f" My own LoRA: {first.about}." if first.about else " My own LoRA."
            lines.append(line)

    subjects: dict[str, list[int]] = defaultdict(list)
    for image in imgs:
        subjects[image.subject].append(image.number)
    tails = Counter(i.tail for i in imgs if i.tail)
    if any(subjects):
        if tails:
            tail, n = tails.most_common(1)[0]
            lines.append(
                f"PROMPTS: {n} of {total} prompts use my fixed template "
                f"\"{studio.FORMULA_HEAD}, <subject>, {tail}\". The subject was:"
            )
        else:
            lines.append("PROMPTS (subject part):")
        for subject, numbers in subjects.items():
            label = _numbers_label(numbers, total)
            if not subject:
                lines.append(f"- {label}: no subject words at all.")
            elif _DIGITS_ONLY.fullmatch(subject):
                lines.append(f"- {label}: no words, only the digit string \"{subject}\".")
            else:
                lines.append(f"- {label}: \"{subject}\"")

    post: dict[str, list[int]] = defaultdict(list)
    for image in imgs:
        for step in image.post:
            key = re.sub(r"\d+(?:\.\d+)?", "#", step)
            post[key].append(image.number)
    # A work text names no post-processing (the page lists the tools); left out
    # here, a "Detail Daemon" in the text shows up as a tool the facts do not hold.
    if post and facts.mode != "work":
        parts = []
        for key, numbers in post.items():
            values = [s for i in imgs for s in i.post if re.sub(r"\d+(?:\.\d+)?", "#", s) == key]
            nums = sorted({float(m) for s in values for m in re.findall(r"\d+(?:\.\d+)?", s)})
            text = key.replace("#", _range(nums) if nums else "")
            parts.append(f"{text} on {len(numbers)} of {total}")
        lines.append("POST-PROCESSING: " + "; ".join(parts) + ".")

    for line in notable(facts):
        lines.append(f"NOTABLE: {line}")

    rated = [i.number for i in imgs if i.rating]
    if rated:
        lines.append("MY RATING: " + ", ".join(f"image {i.number} = {i.rating}/5" for i in imgs if i.rating) + ".")
    for image in imgs:
        if image.title or image.notes:
            bits = [f"title \"{image.title}\"" if image.title else "", f"note: {image.notes}" if image.notes else ""]
            lines.append(f"IMAGE {image.number}: " + "; ".join(b for b in bits if b))
    if facts.parent_series:
        lines.append(f"PART OF THE LARGER BODY OF WORK: {facts.parent_series}")
    if facts.has_singulart:
        lines.append("PRINTS: some works of this series are for sale on Singulart.")
    for video in facts.videos:
        lines.append(f"VIDEO: {video}")
    return "\n".join(lines)
