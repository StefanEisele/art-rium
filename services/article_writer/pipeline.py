"""
The article pipeline: facts → look → plan → write → check → repair → SEO.

Why this shape (measured 2026-11-13, see core/config.py and
scripts/eval_article_writer.py):

- The old writer gave one 27B model six images and a 340-line rule book and
  asked for EN+DE in one JSON object. It invented the tools ("Stable Diffusion,
  ControlNet"), copied the prompt's own example decision ("three heads … I kept
  it") as a fact, and explained meaning. On this machine it also stopped
  loading at all once images were attached.
- Here a small VLM looks at each image first, and the big model writes
  text-only from FACTS (the studio database), LOOK and Stefan's NOTES.
- Each language is written on its own, from the facts, with a prompt in that
  language. No translation, so no translated German.
- Prose comes back as plain text (a JSON constraint makes small models write
  stiffer sentences); only the short structured fields use JSON schemas.
- Several drafts per language, the cleanest by the house-style checks wins.
  Then a critic marks sentences that interpret or claim what the facts do not
  hold, and a repair pass rewrites only those sentences.
- Missing reasons become [TODO: …] for Stefan. The publisher refuses to put a
  post with an open TODO live.
"""
import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

from core.config import settings
from core.imaging import prepare_jpg_for_web
from services.article_writer import checks
from services.article_writer import facts as facts_mod
from services.article_writer.checks import Doc, Finding
from services.comfy.client import free_memory as comfy_free_memory
from services.ollama.chat import _chat_json, _read_prompt, chat_text, unload_model

logger = logging.getLogger(__name__)

Progress = Callable[[str], Awaitable[None]]

LANGS = ("en", "de")
MODES = ("work", "essay", "lab")
_PROMPTS = Path(__file__).resolve().parent.parent.parent / "prompts" / "article"

# Body length per mode and language, in words (docs/schreib-guide.md, "Rubriken").
WORD_RANGE = {
    "work":  {"en": (150, 320), "de": (130, 300)},
    "essay": {"en": (650, 1300), "de": (600, 1200)},
    "lab":   {"en": (450, 1300), "de": (400, 1200)},
}
TITLE_MAX = {"work": 44, "essay": 60, "lab": 70}
META_RANGE = (120, 156)
EXCERPT_MAX = 150

# Sampling for the writer. Qwen's own advice for non-thinking mode is
# temperature 0.7 / top_p 0.8 / top_k 20; presence_penalty keeps a quantised
# model from circling back to the same words.
WRITE_OPTIONS = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.0, "num_predict": 2500}
JSON_OPTIONS = {"temperature": 0.3, "top_p": 0.9, "num_predict": 1200}
KEEP_ALIVE = "15m"

_VIDEO_TOKEN = re.compile(r"^\[VIDEO_\d+\]$")
_TODO = re.compile(r"\[TODO:[^\]]*\]")

_LOOK_SCHEMA = {
    "type": "object",
    "properties": {"see": {"type": "string"}, "alt": {"type": "string"}},
    "required": ["see", "alt"],
}
_PLAN_SCHEMA = {
    "type": "object",
    "properties": {"keyphrase": {"type": "string"}, "title": {"type": "string"}},
    "required": ["keyphrase", "title"],
}
_CRITIC_SCHEMA = {
    "type": "object",
    "properties": {"issues": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "type": {"type": "string"}, "why": {"type": "string"}},
        "required": ["n", "type", "why"],
    }}},
    "required": ["issues"],
}
_REPAIR_SCHEMA = {
    "type": "object",
    "properties": {"fixes": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "text": {"type": "string"}},
        "required": ["n", "text"],
    }}},
    "required": ["fixes"],
}


def _finish_schema(lang: str) -> dict:
    props: dict[str, Any] = {
        "meta_description": {"type": "string"},
        "excerpt": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
    }
    if lang == "de":
        props["alt"] = {"type": "array", "items": {"type": "string"}}
    return {"type": "object", "properties": props, "required": list(props)}


# ── context ─────────────────────────────────────────────────────────────────


@dataclass
class Look:
    see: str
    alt: str


@dataclass
class Context:
    mode: str
    facts: facts_mod.ArticleFacts
    looks: list[Look]
    video_looks: list[str] = field(default_factory=list)
    keyphrase: dict[str, str] = field(default_factory=dict)
    title: dict[str, str] = field(default_factory=dict)

    @property
    def facts_text(self) -> str:
        return facts_mod.render(self.facts)

    @property
    def looks_text(self) -> str:
        lines = [f"Image {i}: {look.see}" for i, look in enumerate(self.looks, 1)]
        lines += [f"[VIDEO_{i}] (a frame from the video): {see}" for i, see in enumerate(self.video_looks, 1)]
        return "\n".join(lines)

    @property
    def notes(self) -> str:
        return self.facts.notes

    def example(self, lang: str) -> str:
        return pick_example(self.mode, lang, self.facts.series)

    def sources(self, *, de: bool = False) -> str:
        notes = self.notes or ("(keine)" if de else "(none)")
        return f"FACTS\n{self.facts_text}\n\nLOOK\n{self.looks_text}\n\nNOTES (Stefan's own words)\n{notes}"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")


def pick_example(mode: str, lang: str, series: str) -> str:
    """An example text of this mode and language about a *different* series,
    so the model never sees a finished answer for the series it writes about."""
    target = _slug(series)
    for path in sorted((_PROMPTS / "examples").glob(f"{mode}.*.{lang}.md")):
        name = path.name.split(".")[1]
        if name != target:
            return path.read_text(encoding="utf-8").strip()
    return ""


def _example_output(example: str) -> str:
    match = re.search(r"<(?:example_output|beispiel_ausgabe)>(.*?)</", example, re.S)
    return match.group(1) if match else example


# ── look ────────────────────────────────────────────────────────────────────


async def look_at(jpgs: list[bytes], hints: list[str], *, label: str = "image") -> list[Look]:
    """One VLM call per image: a plain description and an English alt text."""
    system = _read_prompt("article/look.md")
    looks: list[Look] = []
    for i, (jpg, hint) in enumerate(zip(jpgs, hints), 1):
        parsed = await _chat_json(
            model=settings.ollama_article_look_model,
            system=system,
            user_text=f"Generation prompt (a hint only): {hint or '(none)'}\n\nReturn the JSON.",
            jpgs=[jpg],
            options={"temperature": 0.2, "num_ctx": 8192, "num_predict": 300},
            keep_alive="2m",
            think=False,
            timeout=300,
            label=f"article_look[{label} {i}]",
            schema=_LOOK_SCHEMA,
            max_attempts=2,
        )
        parsed = _object(parsed)
        see = " ".join(str(parsed.get("see", "")).split())
        alt = " ".join(str(parsed.get("alt", "")).split()).rstrip(".")
        looks.append(Look(see=see, alt=_clip(alt, 125)))
    return looks


def _clip(text: str, limit: int) -> str:
    """Shorten to *limit* characters: at the last clause boundary if there is
    one in the second half, so an alt text never ends in "on a blanket in a"."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    head = text[:limit]
    for mark in (", ", "; ", " – ", " and ", " und "):
        cut = head.rfind(mark)
        if cut > limit // 2:
            return head[:cut].rstrip(",;:–- ")
    return head.rsplit(" ", 1)[0].rstrip(",;:–- ")


def _close_json(text: str) -> str:
    """Salvage a JSON object cut off or broken after its last complete list
    item: keep everything up to the last closing brace and close the rest."""
    cut = max(text.rfind("},"), text.rfind("}\n"), text.rfind("} "))
    if cut == -1:
        return text
    head = text[:cut + 1]
    return head + "]}" if head.count("[") > head.count("]") else head + "}"


def _items(parsed: Any, key: str) -> list:
    """The list under *key*. Ollama does not always hold the model to the schema:
    a bare list, or one wrapped object, comes back too."""
    if isinstance(parsed, list):
        if len(parsed) == 1 and isinstance(parsed[0], dict) and key in parsed[0]:
            return list(parsed[0].get(key) or [])
        return [x for x in parsed if isinstance(x, dict)]
    if isinstance(parsed, dict):
        value = parsed.get(key)
        return list(value) if isinstance(value, list) else []
    return []


def _object(parsed: Any) -> dict:
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list):
        return next((x for x in parsed if isinstance(x, dict)), {})
    return {}


# ── LLM stages ──────────────────────────────────────────────────────────────


def model_for(lang: str) -> str:
    """The writer model for a language. German can have its own
    (settings.ollama_article_model_de); empty means the same model."""
    if lang == "de" and settings.ollama_article_model_de:
        return settings.ollama_article_model_de
    return settings.ollama_article_model


def _options(**extra) -> dict:
    return {"num_ctx": settings.article_num_ctx, **extra}


_RUNNER_DIED = ("unexpectedly stopped", "runner process has terminated", "500 Internal Server Error")

# Critic findings a one-sentence fix can settle; "meaning" and "filler" need the revision.
CRITIC_FIXABLE = {"grammar", "wrong", "fragment"}


async def _once_more_on_crash(call: Callable[[], Awaitable[Any]], label: str) -> Any:
    """Run an Ollama call; if the model runner died, free the GPU and try once more."""
    try:
        return await call()
    except (httpx.HTTPStatusError, RuntimeError) as exc:
        if not any(sign in str(exc) for sign in _RUNNER_DIED):
            raise
        logger.warning("%s: the model runner stopped (%s); freeing VRAM and retrying once", label, exc)
        await _free_gpu(keep=None)
        return await call()


async def llm_json(*, label: str, **kwargs) -> dict:
    return await _once_more_on_crash(lambda: _chat_json(label=label, **kwargs), label)


async def llm_text(*, label: str, **kwargs) -> str:
    return await _once_more_on_crash(lambda: chat_text(label=label, **kwargs), label)


# Keyphrases that only name the genre. On a work page they turned into filler
# sentences ("This surreal AI art series holds these figures together").
GENRE_LABELS = {
    "surreal ai art", "ai art", "ai art series", "surreal ai art series", "ai image series", "generative ai art",
    "surreale ki-kunst", "ki-kunst", "ki-bildserie", "surreale ki-bildserie", "ki-bilder", "generative ki-kunst",
}


def _has_notable(ctx: "Context") -> bool:
    return bool(facts_mod.notable(ctx.facts))


async def plan(ctx: Context, lang: str) -> tuple[str, str]:
    """Keyphrase and Google title, checked for length and form."""
    series = ctx.facts.series
    user = (
        f"LANGUAGE: {'English' if lang == 'en' else 'German'}\nPAGE TYPE: {ctx.mode}\n"
        f"SERIES TITLE: {series or '(none)'}\n\n{ctx.sources()}\n\nReturn the JSON."
    )
    limit = TITLE_MAX[ctx.mode]
    fixed = facts_mod.particular(ctx.facts, lang) if ctx.mode == "work" else None
    if fixed:
        keyphrase, part = fixed
        title = f"{series}: {part}" if series else part[:1].upper() + part[1:]
        if len(title) <= limit:
            return keyphrase, title
    feedback = ""
    for attempt in range(3):
        parsed = await llm_json(
            model=model_for(lang), system=_read_prompt("article/seo-plan.md"),
            user_text=user + feedback, options=_options(**JSON_OPTIONS), keep_alive=KEEP_ALIVE,
            think=False, timeout=300, label=f"article_plan[{lang}]", schema=_PLAN_SCHEMA, max_attempts=2,
        )
        parsed = _object(parsed)
        keyphrase = " ".join(str(parsed.get("keyphrase", "")).split()).strip(" .\"'„“”")
        title = " ".join(str(parsed.get("title", "")).split()).strip(" .\"'„“”")
        problems = []
        if not 2 <= len(keyphrase.split()) <= 5:
            problems.append(f"the keyphrase has {len(keyphrase.split())} words, needs 2 to 5")
        if ctx.mode == "work" and keyphrase.lower() in GENRE_LABELS and _has_notable(ctx):
            problems.append(f"'{keyphrase}' is a bare genre label; name what is particular, from a NOTABLE line")
        if len(title) > limit:
            problems.append(f"the title has {len(title)} characters, needs at most {limit}")
        if ctx.mode == "work" and series and not title.lower().startswith(series.lower()):
            problems.append(f"the title must start with the series title '{series}'")
        if not problems:
            return keyphrase, title
        feedback = "\n\nYour last answer: " + str(parsed) + "\nFix this: " + "; ".join(problems) + "."
    fallback_kp = {"en": "AI art series", "de": "KI-Bildserie"}[lang] if ctx.mode == "work" else keyphrase
    fallback_title = f"{series}: {fallback_kp}" if series else title
    return fallback_kp, _clip(fallback_title, limit)


def _user_message(ctx: Context, lang: str) -> str:
    de = lang == "de"
    parts = [f"KEYPHRASE: {ctx.keyphrase.get(lang, '')}"]
    if ctx.facts.series:
        parts.append(f"{'SERIENTITEL' if de else 'SERIES TITLE'}: {ctx.facts.series}")
    parts.append(ctx.sources(de=de))
    if ctx.video_looks:
        parts.append(
            "Setze jeden [VIDEO_K] einmal als eigene Zeile dort, wo er passt." if de
            else "Put each [VIDEO_K] once on a line of its own where it fits."
        )
    ask = {
        "work": ("Write the text now.", "Schreib jetzt den Text."),
        "essay": ("Write the essay now.", "Schreib jetzt den Aufsatz."),
        "lab": ("Write the lab note now.", "Schreib jetzt die Labor-Notiz."),
    }[ctx.mode]
    parts.append(ask[1] if de else ask[0])
    return "\n\n".join(parts)


_PREAMBLE = re.compile(r"^(?:here is|here's|hier ist|hier sind|sure|gerne)\b.*$", re.I | re.M)


def clean_prose(text: str, mode: str) -> str:
    """Plain prose from the model's answer: no preamble, no Markdown emphasis.
    Essay keeps its ## headings, lab its headings, lists and code fences."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:markdown|md|text)?\s*\n(.*?)\n```\s*$", r"\1", text, flags=re.S)
    text = _PREAMBLE.sub("", text, count=1).strip()
    if mode == "lab":
        return text
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", text)
    text = re.sub(r"(?m)^#{1}\s.*$", "", text)          # a stray H1 title
    if mode == "work":
        text = re.sub(r"(?m)^#{2,6}\s.*$", "", text)
        text = re.sub(r"(?m)^[ \t]*[-*•][ \t]+", "", text)
    return text.strip()


async def write_draft(ctx: Context, lang: str, *, temperature: float) -> str:
    system = _read_prompt(f"article/{ctx.mode}.{lang}.md").replace("{example}", ctx.example(lang))
    raw = await llm_text(
        model=model_for(lang),
        system=system,
        user_text=_user_message(ctx, lang),
        options=_options(**{**WRITE_OPTIONS, "temperature": temperature}),
        keep_alive=KEEP_ALIVE,
        think=False,
        timeout=900,
        label=f"article_write[{ctx.mode}/{lang}]",
    )
    return clean_prose(raw, ctx.mode)


async def critic(ctx: Context, doc: Doc, lang: str) -> dict[int, list[str]]:
    """Sentences that interpret, claim what the facts do not hold, or break
    German grammar. A failed critic costs a check, never the article."""
    kind = {"work": "a work text", "essay": "an essay", "lab": "a lab note"}[ctx.mode]
    user = f"MODE: {kind}\n\n{ctx.sources()}\n\nDRAFT\n{doc.numbered()}\n\nReturn the JSON."
    try:
        parsed = await llm_json(
            model=model_for(lang), system=_read_prompt("article/critic.md"), user_text=user,
            options=_options(temperature=0.1, num_predict=1500), keep_alive=KEEP_ALIVE, think=False,
            timeout=600, label="article_critic", schema=_CRITIC_SCHEMA, max_attempts=2,
            salvage=_close_json,
        )
    except RuntimeError as exc:
        logger.warning("Critic failed, going on without it: %s", exc)
        return {}
    sents = doc.flat()
    out: dict[int, list[str]] = {}
    for issue in _items(parsed, "issues")[:6]:
        try:
            n = int(issue.get("n"))
        except (TypeError, ValueError):
            continue
        if not 1 <= n <= len(sents) or _VIDEO_TOKEN.match(sents[n - 1]) or _TODO.fullmatch(sents[n - 1].strip()):
            continue
        out.setdefault(n, []).append(f"{issue.get('type', 'issue')}: {issue.get('why', '')}".strip())
    return out


async def repair(ctx: Context, doc: Doc, lang: str, problems: dict[int, list[str]]) -> dict[int, str]:
    """A replacement for each listed sentence ("" = delete), not yet applied."""
    sents = doc.flat()
    listing = "\n".join(
        f"[{n}] {sents[n - 1]}\n    problem: {'; '.join(p)}" for n, p in sorted(problems.items())
    )
    user = f"{ctx.sources(de=lang == 'de')}\n\nDRAFT\n{doc.numbered()}\n\nSENTENCES TO FIX\n{listing}\n\nReturn the JSON."
    try:
        parsed = await llm_json(
            model=model_for(lang), system=_read_prompt(f"article/repair.{lang}.md"), user_text=user,
            options=_options(temperature=0.4, num_predict=1500), keep_alive=KEEP_ALIVE, think=False,
            timeout=600, label=f"article_repair[{lang}]", schema=_REPAIR_SCHEMA, max_attempts=2,
            salvage=_close_json,
        )
    except RuntimeError as exc:
        logger.warning("Repair failed, keeping the sentences: %s", exc)
        return {}
    fixes: dict[int, str] = {}
    for fix in _items(parsed, "fixes"):
        try:
            n = int(fix.get("n"))
        except (TypeError, ValueError):
            continue
        if n in problems:
            fixes[n] = clean_prose(str(fix.get("text", "")), "work")
    return fixes


_INTERVIEW_SCHEMA = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {
        "type": "object",
        "properties": {"question": {"type": "string"}, "about": {"type": "string"}},
        "required": ["question", "about"],
    }}},
    "required": ["questions"],
}
MAX_QUESTIONS = 3


async def interview(facts: facts_mod.ArticleFacts, *, job_running: bool = False) -> list[dict[str, str]]:
    """Two or three questions for Stefan before the text is written: about the
    NOTABLE facts, one decision, and his intention if the notes lack it. His
    answers go into the NOTES, the only source the writer may take reasons
    from. Text-only, from the database facts: about half a minute."""
    model = model_for("de")
    if not job_running and model not in await _resident_models():
        await _free_gpu(keep=None)
    user = (f"FACTS\n{facts_mod.render(facts)}\n\nNOTES\n{facts.notes or '(none)'}\n\n"
            f"PAGE TYPE: {facts.mode}\n\nReturn the JSON.")
    parsed = await llm_json(
        model=model, system=_read_prompt("article/interview.md"), user_text=user,
        options=_options(temperature=0.3, num_predict=800), keep_alive=WEAVE_KEEP_ALIVE, think=False,
        timeout=600, label="article_interview", schema=_INTERVIEW_SCHEMA, max_attempts=2, salvage=_close_json,
    )
    questions: list[dict[str, str]] = []
    for item in _items(parsed, "questions"):
        question = " ".join(str(item.get("question") or "").split())
        if question and question not in (q["question"] for q in questions):
            questions.append({"question": question, "about": " ".join(str(item.get("about") or "").split())})
    return questions[:MAX_QUESTIONS]


def notes_with_answers(notes: str | None, answers: list[dict[str, str]] | None) -> str:
    """Stefan's notes plus his answers to the interview, as the NOTES block."""
    parts = [(notes or "").strip()]
    pairs = [(a.get("question", "").strip(), a.get("answer", "").strip()) for a in answers or []]
    pairs = [(q, a) for q, a in pairs if q and a]
    if pairs:
        parts.append("MY ANSWERS TO QUESTIONS ABOUT THIS SERIES:\n" + "\n".join(f"Q: {q}\nA: {a}" for q, a in pairs))
    return "\n\n".join(p for p in parts if p)


_WEAVE_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
}
WEAVE_KEEP_ALIVE = "5m"      # short: ComfyUI wants the VRAM back soon after


async def weave_answer(
    *,
    lang: str,
    mode: str,
    question: str,
    before: str,
    after: str,
    notes: str,
    job_running: bool = False,
) -> dict[str, Any]:
    """The sentence(s) for the spot of a [TODO] question, from Stefan's notes
    (often keywords) in the draft's voice. Only that spot is written; the rest
    of the paragraph stays as it is, so nothing else can drift.

    Returns {"text": plain text, "findings": house-style findings on it}.
    `job_running`: an article job holds the GPU, so nothing is unloaded."""
    if lang not in LANGS:
        raise ValueError(f"lang must be one of {LANGS}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    notes = " ".join((notes or "").split())
    if not notes:
        raise ValueError("Write a few words first")
    model = model_for(lang)
    if not job_running and model not in await _resident_models():
        await _free_gpu(keep=None)   # ComfyUI or the VLM would push the 27B onto the CPU
    user = (
        f"BEFORE\n{before.strip() or '(start of the paragraph)'}\n\n"
        f"QUESTION\n{question.strip()}\n\n"
        f"AFTER\n{after.strip() or '(end of the paragraph)'}\n\n"
        f"NOTES\n{notes}\n\nReturn the JSON."
    )
    parsed = await llm_json(
        model=model, system=_read_prompt(f"article/weave.{lang}.md"), user_text=user,
        options=_options(temperature=0.4, num_predict=400), keep_alive=WEAVE_KEEP_ALIVE, think=False,
        timeout=600, label=f"article_weave[{lang}]", schema=_WEAVE_SCHEMA, max_attempts=2,
    )
    text = " ".join(clean_prose(str(_object(parsed).get("text") or ""), "work").split())
    text = _TODO.sub("", text).strip().strip('"„“”').strip()
    if not text:
        raise RuntimeError("The model returned no text. Try again, or put your answer in as written.")
    # Tools and numbers named around the spot or in the notes are known, not invented.
    found = checks.check(Doc.parse(text), lang=lang, mode=mode, facts_text=f"{before}\n{after}", notes=notes)
    findings = [f"{f.rule}: {f.message}" for f in found if f.rule in checks.SENTENCE_RULES]
    return {"text": text, "findings": findings}


async def finish(ctx: Context, lang: str, body: str) -> dict[str, Any]:
    """Meta description, excerpt, tags (and German alt texts), length-checked."""
    keyphrase = ctx.keyphrase.get(lang, "")
    looks = "\n".join(f"Image {i}: {look.see}" for i, look in enumerate(ctx.looks, 1))
    user = f"KEYPHRASE: {keyphrase}\n\nLOOK\n{looks}\n\nARTICLE\n{body}\n\nReturn the JSON."
    feedback = ""
    best: dict[str, Any] = {}
    for attempt in range(3):
        parsed = await llm_json(
            model=model_for(lang), system=_read_prompt(f"article/seo-finish.{lang}.md"),
            user_text=user + feedback, options=_options(**JSON_OPTIONS), keep_alive=KEEP_ALIVE, think=False,
            timeout=600, label=f"article_finish[{lang}]", schema=_finish_schema(lang), max_attempts=2,
        )
        parsed = _object(parsed)
        meta = " ".join(str(parsed.get("meta_description", "")).split()).strip("\"'„“”")
        excerpt = " ".join(str(parsed.get("excerpt", "")).split()).strip("\"'„“”")
        problems = [f"meta_description {p}" for p in checks.meta_findings(meta, lang=lang, keyphrase=keyphrase, lo=META_RANGE[0], hi=META_RANGE[1])]
        if len(excerpt) > EXCERPT_MAX:
            problems.append(f"excerpt has {len(excerpt)} characters, needs at most {EXCERPT_MAX}")
        if lang == "de" and len(parsed.get("alt") or []) != len(ctx.looks):
            problems.append(f"alt needs exactly {len(ctx.looks)} entries, one per image, got {len(parsed.get('alt') or [])}")
        best = {**parsed, "meta_description": meta, "excerpt": excerpt, "problems": problems}
        if not problems:
            break
        feedback = (
            f"\n\nYour last answer had meta_description = {meta!r} ({len(meta)} characters) "
            f"and excerpt = {excerpt!r} ({len(excerpt)} characters)."
            f"\nFix this: {'; '.join(problems)}."
        )
    tags = [" ".join(str(t).lower().split()) for t in best.get("tags") or [] if str(t).strip()][:6]
    alts = [_clip(str(a).rstrip("."), 125) for a in best.get("alt") or []] if lang == "de" else []
    return {
        "meta_description": _clip(best.get("meta_description", ""), META_RANGE[1]),
        "excerpt": _clip(best.get("excerpt", ""), EXCERPT_MAX),
        "tags": tags,
        "alts": alts,
        "problems": best.get("problems", []),
    }


# ── per language ────────────────────────────────────────────────────────────


@dataclass
class Draft:
    doc: Doc
    findings: list[Finding]

    @property
    def score(self) -> float:
        return checks.score(self.findings)


def _evaluate(ctx: Context, lang: str, text_or_doc: str | Doc) -> Draft:
    doc = text_or_doc if isinstance(text_or_doc, Doc) else Doc.parse(to_checkable(ctx.mode, text_or_doc))
    lo, hi = WORD_RANGE[ctx.mode][lang]
    findings = checks.check(
        doc, lang=lang, mode=ctx.mode, facts_text=ctx.facts_text, notes=ctx.notes, looks_text=ctx.looks_text,
        example_text=_example_output(ctx.example(lang)), keyphrase=ctx.keyphrase.get(lang, ""),
        min_words=lo, max_words=hi,
    )
    findings = [f for f in findings if not (f.sentence and _VIDEO_TOKEN.match(doc.flat()[f.sentence - 1]))]
    return Draft(doc, findings)


def to_checkable(mode: str, text: str) -> str:
    """The prose of a draft, without headings, list markers and code."""
    if mode == "work":
        return text
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"(?m)^#{1,6}\s.*$", "", text)
    return re.sub(r"(?m)^[ \t]*(?:\d+[.)]|[-*•])[ \t]+", "", text)


def _problems(ctx: Context, lang: str, draft: Draft, critic_found: dict[int, list[str]]) -> dict[int, list[str]]:
    problems = checks.by_sentence(draft.findings)
    for n, notes in critic_found.items():
        problems.setdefault(n, []).extend(notes)
    if any(f.rule == "keyphrase" for f in draft.findings) and draft.doc.paras:
        problems.setdefault(len(draft.doc.paras[0]), []).append(
            f"keyphrase: the phrase '{ctx.keyphrase.get(lang)}' must appear once in the first paragraph"
        )
    return dict(sorted(problems.items()))


_REVISE_ASK = {
    "en": ("Above is your draft, with numbered sentences, and the problems found in it.\n"
           "Rewrite the whole text. Fix every listed problem. Keep the sentences that have no problem as they are. "
           "Keep the structure and the length. Split long sentences into whole sentences with verbs, never into lists. "
           "Answer with the text only, without the [n] numbers."),
    "de": ("Oben stehen dein Entwurf mit nummerierten Sätzen und die Probleme, die darin gefunden wurden.\n"
           "Schreib den ganzen Text neu. Behebe jedes genannte Problem. Lass die Sätze ohne Problem, wie sie sind. "
           "Behalte Aufbau und Länge. Teile lange Sätze in ganze Sätze mit Verb, nie in Aufzählungen. "
           "Antworte nur mit dem Text, ohne die Nummern [n]."),
}


async def revise(ctx: Context, lang: str, doc: Doc, problems: dict[int, list[str]]) -> str:
    """The writer rewrites its own draft with the list of problems."""
    sents = doc.flat()
    listing = "\n".join(f"[{n}] {sents[n - 1]}\n    → {'; '.join(p)}" for n, p in problems.items() if 0 < n <= len(sents))
    label = "ENTWURF" if lang == "de" else "DRAFT"
    head = "PROBLEME" if lang == "de" else "PROBLEMS"
    user = f"{_user_message(ctx, lang)}\n\n{label}\n{doc.numbered()}\n\n{head}\n{listing}\n\n{_REVISE_ASK[lang]}"
    system = _read_prompt(f"article/{ctx.mode}.{lang}.md").replace("{example}", ctx.example(lang))
    raw = await llm_text(
        model=model_for(lang), system=system, user_text=user,
        options=_options(**{**WRITE_OPTIONS, "temperature": 0.5}), keep_alive=KEEP_ALIVE, think=False,
        timeout=900, label=f"article_revise[{ctx.mode}/{lang}]",
    )
    return clean_prose(re.sub(r"\[\d+\]\s*", "", raw), ctx.mode)


async def _fix_one_by_one(
    ctx: Context, lang: str, draft: Draft, hard: dict[int, list[str]], lenient: set[int] = frozenset(),
) -> tuple[Draft, dict[int, tuple[str, str]]]:
    """Sentence fixes, each kept only if it helps. From the back, so a split or
    a deleted sentence does not shift the rest. A fix for a critic finding
    (grammar, a wrong detail) cannot lower the check score, so it only has to
    leave the score where it was. Returns the draft and {n: (old, new)}."""
    fixed = await repair(ctx, draft.doc, lang, hard)
    applied: dict[int, tuple[str, str]] = {}
    for n in sorted(fixed, reverse=True):
        old = draft.doc.flat()[n - 1]
        candidate = _evaluate(ctx, lang, draft.doc.replace({n: fixed[n]}))
        if candidate.score < draft.score or (n in lenient and candidate.score <= draft.score):
            draft = candidate
            applied[n] = (old, fixed[n])
    return draft, applied


async def write_language(ctx: Context, lang: str, progress: Progress | None = None) -> dict[str, Any]:
    async def say(message: str) -> None:
        if progress:
            await progress(message)

    # Several drafts only for works: an essay draft is four times as long.
    n = max(1, settings.article_drafts_per_language) if ctx.mode == "work" else 1
    raw_drafts: list[str] = []
    for i in range(n):
        await say(f"{lang.upper()}: draft {i + 1} of {n}…")
        raw_drafts.append(await write_draft(ctx, lang, temperature=0.7 if i == 0 else 0.85))
    # Every draft goes past the critic: the checks cannot see grammar or an
    # invented reason, the critic can. Fewest problems wins; ties go to the
    # draft that uses more of the concrete facts.
    await say(f"{lang.upper()}: checking {n} draft(s)…")
    scored = []
    for raw in raw_drafts:
        draft = _evaluate(ctx, lang, raw)
        scored.append((draft, raw, await critic(ctx, draft.doc, lang)))

    def weight(item) -> float:
        draft, _, found = item
        return draft.score + 2 * len(found) - 0.5 * min(checks.coverage(draft.doc, ctx.facts_text), 6)

    best, best_raw, critic_found = min(scored, key=weight)
    logger.info("Article %s/%s drafts weighed %s", ctx.mode, lang, [round(weight(item), 1) for item in scored])

    # Critic and checks mark the problems; the writer rewrites the whole text
    # with that list. Sentence-by-sentence repair made the prose choppy
    # (measured 2026-11-13), a full revision keeps it flowing. The revision
    # only wins if it leaves fewer problems than the draft.
    best_text = best.doc.text() if ctx.mode == "work" else best_raw
    problems = _problems(ctx, lang, best, critic_found)
    if problems:
        await say(f"{lang.upper()}: revising ({len(problems)} problem sentence(s))…")
        revised_raw = await revise(ctx, lang, best.doc, problems)
        revised = _evaluate(ctx, lang, revised_raw)
        revised_critic = await critic(ctx, revised.doc, lang)
        before = best.score + 2 * len(critic_found)
        after = revised.score + 2 * len(revised_critic)
        logger.info("Article %s/%s revision: %.1f → %.1f", ctx.mode, lang, before, after)
        if after < before and revised.doc.words() >= WORD_RANGE[ctx.mode][lang][0] * 0.8:
            best, best_text, critic_found = revised, revised_raw, revised_critic

    # Last pass, one sentence at a time: hard rule breaks, plus what the critic
    # found that a single sentence can settle (grammar, a wrong detail).
    if ctx.mode in ("work", "essay"):
        hard = checks.by_sentence(best.findings, rules=checks.HARD_RULES)
        settle = {n: [v for v in vs if v.split(":", 1)[0].strip() in CRITIC_FIXABLE] for n, vs in critic_found.items()}
        settle = {n: vs for n, vs in settle.items() if vs}
        for n, vs in settle.items():
            hard.setdefault(n, []).extend(vs)
        if hard:
            await say(f"{lang.upper()}: fixing {len(hard)} sentence(s)…")
            best, applied = await _fix_one_by_one(ctx, lang, best, hard, lenient=set(settle))
            critic_found = {n: v for n, v in critic_found.items() if n not in applied}
            if ctx.mode == "work":
                best_text = best.doc.text()
            else:   # the essay keeps its headings: patch the sentences into the Markdown
                for old, new in applied.values():
                    best_text = best_text.replace(old, new, 1)
    critic_notes = [f"[{n}] {'; '.join(v)}" for n, v in sorted(critic_found.items())]
    body_text = best_text

    await say(f"{lang.upper()}: meta description, excerpt, tags…")
    extra = await finish(ctx, lang, to_checkable(ctx.mode, body_text) if ctx.mode != "work" else body_text)
    review = ([str(f) for f in best.findings if f.rule != "todo"]
              + [f"critic {note}" for note in critic_notes]
              + [f"meta: {p}" for p in extra["problems"]])
    drafts = [{"score": d.score, "coverage": checks.coverage(d.doc, ctx.facts_text),
               "findings": [str(f) for f in d.findings]
                           + [f"critic [{n}] {'; '.join(v)}" for n, v in sorted(found.items())],
               "text": raw} for d, raw, found in scored]
    return {"body_text": body_text, "findings": best.findings, "review": review, "drafts": drafts,
            "critic": critic_notes, **extra}


# ── slots for the renderers in services/site_publisher/markdown.py ──────────


def _paragraph_list(text: str) -> list[str]:
    return [p for p in checks.paragraphs(text)]


def work_slots(ctx: Context, lang: str, out: dict) -> dict:
    de = lang == "de"
    models = ctx.facts.models
    size = facts_mod._format(ctx.facts.images)
    medium = ", ".join(models) + " in ComfyUI" if models else ""
    metadata = {
        "medium": (f"KI-generiertes Bild ({medium})" if de else f"AI-generated image ({medium})") if medium else "",
        "dimensions": re.sub(r"^(portrait|landscape|square) ", "", size.split(",")[0]) if size else "",
    }
    available = None
    if ctx.facts.has_singulart:
        available = ("Einige Arbeiten dieser Serie gibt es als Druck bei Singulart." if de
                     else "Prints of some works from this series are available on Singulart.")
    larger = None
    if ctx.facts.parent_series:
        larger = ["Die Serie gehört zu [PARENT_SERIES]." if de else "The series is part of [PARENT_SERIES]."]
    return {
        "title": ctx.title.get(lang) or ctx.facts.series,
        "display_title": ctx.facts.series,
        "opening_line": "",
        "body": _paragraph_list(out["body_text"]),
        "available_works_intro": available,
        "larger_practice": larger,
        "metadata": metadata,
        "excerpt": out["excerpt"],
        "meta_description": out["meta_description"],
        "focus_keyphrase": ctx.keyphrase.get(lang, ""),
        "tags": out["tags"],
        "og_image_idea": "",
        "alts": out["alts"] or [look.alt for look in ctx.looks],
        "review": out["review"],
        "drafts": out.get("drafts", []),
        "critic": out.get("critic", []),
        "looks": [look.see for look in ctx.looks],
    }


def essay_slots(ctx: Context, lang: str, out: dict) -> dict:
    intro: list[str] = []
    movements: list[dict] = []
    for block in re.split(r"\n\s*\n", out["body_text"].strip()):
        block = block.strip()
        heading = re.match(r"^#{2,3}\s+(.*)$", block.splitlines()[0]) if block else None
        if heading:
            movements.append({"heading": heading.group(1).strip(" #*"), "body": []})
            rest = " ".join(block.splitlines()[1:]).strip()
            if rest:
                movements[-1]["body"].append(" ".join(rest.split()))
        elif block:
            text = " ".join(block.split())
            (movements[-1]["body"] if movements else intro).append(text)
    if not movements:
        movements = [{"heading": ctx.title.get(lang, ""), "body": intro[1:]}]
        intro = intro[:1]
    movements = [m for m in movements if m["body"]]
    return {
        "title": ctx.title.get(lang, ""),
        "intro": intro,
        "movements": movements,
        "closing": "",
        "excerpt": out["excerpt"],
        "meta_description": out["meta_description"],
        "focus_keyphrase": ctx.keyphrase.get(lang, ""),
        "tags": out["tags"],
        "og_image_idea": "",
        "alts": out["alts"] or [look.alt for look in ctx.looks],
        "review": out["review"],
        "drafts": out.get("drafts", []),
        "critic": out.get("critic", []),
        "looks": [look.see for look in ctx.looks],
    }


_LAB_SECTIONS = {
    "problem": ("problem",),
    "solution_intro": ("approach", "ansatz", "solution", "lösung"),
    "steps": ("steps", "schritte"),
    "result": ("result", "ergebnis"),
    "why_it_matters": ("why", "warum"),
}


def lab_slots(ctx: Context, lang: str, out: dict) -> dict:
    sections: dict[str, list[str]] = {key: [] for key in _LAB_SECTIONS}
    current = "problem"
    for line in out["body_text"].splitlines():
        heading = re.match(r"^#{2,3}\s+(.*)$", line)
        if heading:
            name = heading.group(1).lower()
            current = next((k for k, words in _LAB_SECTIONS.items() if any(w in name for w in words)), current)
            continue
        sections[current].append(line)
    steps_text = "\n".join(sections["steps"])
    code_blocks = [
        {"language": (m.group(1) or "text").lower(), "code": m.group(2).strip("\n"), "caption": ""}
        for m in re.finditer(r"```([\w+-]*)\n(.*?)```", steps_text, re.S)
    ]
    steps_text = re.sub(r"```.*?```", "", steps_text, flags=re.S)
    steps: list[str] = []
    for line in steps_text.splitlines():
        item = re.match(r"^\s*\d+[.)]\s+(.*)$", line)
        if item:
            steps.append(item.group(1).strip())
        elif line.strip() and steps:
            steps[-1] += " " + line.strip()
    prose = lambda key: "\n\n".join(checks.paragraphs("\n".join(sections[key])))  # noqa: E731
    text_all = out["body_text"]
    tools = [name for name, pattern in checks._TOOLS.items() if re.search(pattern, text_all, re.I)]
    month = date.today().strftime("%B %Y")
    de = lang == "de"
    hardware = (f"Stand: {_month_de(date.today())}. {settings_hardware(de)}" if de
                else f"Status: {month}. {settings_hardware(de)}")
    return {
        "title": ctx.title.get(lang, ""),
        "problem": prose("problem"),
        "solution_intro": prose("solution_intro"),
        "tool_stack": [t.lower() for t in tools],
        "hardware_context": hardware,
        "steps": steps,
        "code_blocks": code_blocks,
        "result": prose("result"),
        "why_it_matters": prose("why_it_matters"),
        "excerpt": out["excerpt"],
        "meta_description": out["meta_description"],
        "focus_keyphrase": ctx.keyphrase.get(lang, ""),
        "tags": out["tags"],
        "og_image_idea": "",
        "alts": out["alts"] or [look.alt for look in ctx.looks],
        "review": out["review"],
        "drafts": out.get("drafts", []),
        "critic": out.get("critic", []),
        "looks": [look.see for look in ctx.looks],
    }


_MONTHS_DE = ("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August",
              "September", "Oktober", "November", "Dezember")


def _month_de(day: date) -> str:
    return f"{_MONTHS_DE[day.month - 1]} {day.year}"


def settings_hardware(de: bool) -> str:
    from services.article_writer import studio
    return studio.HARDWARE.replace("with", "mit") if de else studio.HARDWARE


# ── entry point ─────────────────────────────────────────────────────────────


async def _resident_models() -> list[str]:
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"{settings.ollama_host}/api/ps")
        return [m.get("name", "") for m in r.json().get("models", [])]
    except Exception as exc:
        logger.warning("Ollama /api/ps failed (%s)", exc)
        return []


async def _free_gpu(keep: str | None = None, timeout: float = 45.0) -> None:
    """Unload every other model and wait until the VRAM is really free.

    unload_model only waits for Ollama to accept the eviction. Loading the
    27B writer while the VLM still holds its 7 GB makes Ollama plan with
    stale numbers, fall back to a CPU split, and that split crashes in
    ggml_cuda_cpy (Ollama 0.17.1, measured 2026-11-13). So: poll /api/ps."""
    for name in await _resident_models():
        if name != keep:
            await unload_model(name)
    async with httpx.AsyncClient() as client:
        await comfy_free_memory(client)
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        others = [m for m in await _resident_models() if m != keep]
        if not others:
            break
        await asyncio.sleep(0.5)
    else:
        logger.warning("Ollama still holds %s after %.0fs", others, timeout)
    await asyncio.sleep(2.0)   # the runner process lets go of CUDA memory a moment after /api/ps


async def jpgs_for(paths: list[Path], max_edge: int = 1024) -> list[bytes]:
    return [(await prepare_jpg_for_web(p, max_edge=max_edge, quality=85))[0] for p in paths]


async def write_article(
    image_paths: list[Path],
    images: list[Any],
    *,
    mode: str,
    series_name: str | None = None,
    notes: str | None = None,
    parent_series: dict[str, str] | None = None,
    has_singulart: bool = False,
    video_descriptions: list[str] | None = None,
    video_frames: list[list[bytes]] | None = None,
    languages: tuple[str, ...] = LANGS,
    progress: Progress | None = None,
    siblings: dict[int, int] | None = None,
) -> dict[str, dict]:
    """Write an article in *languages* from the images, their database rows and
    Stefan's notes. Returns {lang: slots} in the shape the site renderers take,
    plus "alts" (alt text per image) and "review" (open findings) per language."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if not images or len(images) != len(image_paths):
        raise ValueError("write_article needs images and one path per image")

    async def say(message: str) -> None:
        logger.info("Article: %s", message)
        if progress:
            await progress(message)

    facts = facts_mod.collect(
        images, mode=mode, series_name=series_name, notes=notes, parent_series=parent_series,
        has_singulart=has_singulart, video_descriptions=video_descriptions, siblings=siblings,
    )

    await say("Looking at the images…")
    await _free_gpu(keep=settings.ollama_article_look_model)
    looks = await look_at(await jpgs_for(image_paths), [i.subject for i in facts.images])
    video_looks: list[str] = []
    for k, frames in enumerate(video_frames or [], 1):
        if frames:
            middle = frames[len(frames) // 2]
            video_looks.append((await look_at([middle], [""], label=f"video {k}"))[0].see)

    ctx = Context(mode=mode, facts=facts, looks=looks, video_looks=video_looks)
    await say("Loading the writer model…")
    await _free_gpu(keep=None)

    result: dict[str, dict] = {}
    try:
        loaded = model_for(languages[0]) if languages else ""
        for lang in languages:
            if model_for(lang) != loaded:
                await say(f"{lang.upper()}: switching to {model_for(lang)}…")
                await _free_gpu(keep=None)
                loaded = model_for(lang)
            await say(f"{lang.upper()}: keyphrase and title…")
            ctx.keyphrase[lang], ctx.title[lang] = await plan(ctx, lang)
            out = await write_language(ctx, lang, progress)
            slots = {"work": work_slots, "essay": essay_slots, "lab": lab_slots}[mode](ctx, lang, out)
            result[lang] = slots
            logger.info("Article %s/%s: %d words, review: %s", mode, lang, Doc.parse(to_checkable(mode, out["body_text"])).words(), slots["review"])
    finally:
        for model in {settings.ollama_article_model, settings.ollama_article_model_de}:
            if model:
                await unload_model(model)
    return result
