"""
House-style checks for generated articles, sentence by sentence.

The lexical rules mirror scripts/voice-check.mjs in the website repo (the
source of truth, docs/schreib-guide.md). On top come checks that only make
sense for machine drafts: tools or numbers that are not in the facts, phrases
copied from the prompt's example, English colour names in German prose.

Findings name the sentence they belong to, so the repair pass can rewrite
just that sentence instead of the whole text.
"""
import re
from dataclasses import dataclass

# ── text model ──────────────────────────────────────────────────────────────

_ABBREV = re.compile(r"\b(?:z\. ?B|d\. ?h|u\. ?a|bzw|ca|vgl|Nr|etc|e\.g|i\.e|vs|approx|Dr|St)\.", re.I)
_TODO = re.compile(r"\[TODO:[^\]]*\]")
_SPLIT = re.compile(r"(?<=[.!?…])[\"”“»«']?\s+(?=[\"„“»«'(\[]?[A-ZÄÖÜ0-9\[])")


def paragraphs(text: str) -> list[str]:
    """Blank-line separated blocks, each joined to one line."""
    blocks = re.split(r"\n\s*\n", (text or "").strip())
    return [" ".join(b.split()) for b in blocks if b.strip()]


def sentences(paragraph: str) -> list[str]:
    """Split one paragraph into sentences. Abbreviations and decimals stay
    inside their sentence; a [TODO: …] marker is a unit of its own."""
    out: list[str] = []
    for part in re.split(r"(\[TODO:[^\]]*\])", paragraph):
        part = part.strip()
        if not part:
            continue
        if _TODO.fullmatch(part):
            out.append(part)
            continue
        protected: list[str] = []

        def keep(m: re.Match) -> str:
            protected.append(m.group(0))
            return f"\x00{len(protected) - 1}\x00"

        text = _ABBREV.sub(keep, part)
        for piece in _SPLIT.split(text):
            if piece.strip():
                out.append(re.sub(r"\x00(\d+)\x00", lambda m: protected[int(m.group(1))], piece.strip()))
    return out


@dataclass
class Doc:
    """An article body as paragraphs of sentences."""

    paras: list[list[str]]

    @classmethod
    def parse(cls, text: str) -> "Doc":
        return cls([sentences(p) for p in paragraphs(text)])

    def flat(self) -> list[str]:
        return [s for p in self.paras for s in p]

    def text(self) -> str:
        return "\n\n".join(" ".join(p) for p in self.paras if p)

    def numbered(self) -> str:
        """Paragraphs with [n] before every sentence, n counted over the text."""
        out, n = [], 0
        for para in self.paras:
            row = []
            for s in para:
                n += 1
                row.append(f"[{n}] {s}")
            out.append(" ".join(row))
        return "\n\n".join(out)

    def replace(self, fixes: dict[int, str]) -> "Doc":
        """New Doc with sentence n (1-based) replaced; an empty string deletes it."""
        paras, n = [], 0
        for para in self.paras:
            row = []
            for s in para:
                n += 1
                new = fixes.get(n, s)
                new = " ".join((new or "").split())
                if new:
                    row.extend(sentences(new) if new != s else [s])
            if row:
                paras.append(row)
        return Doc(paras)

    def words(self) -> int:
        return len(_words(" ".join(self.flat())))


def _words(text: str) -> list[str]:
    return [w for w in _TODO.sub(" ", text).split() if re.search(r"[\wÄÖÜäöüß]", w)]


# ── rules ───────────────────────────────────────────────────────────────────

RULES: dict[str, dict[str, re.Pattern]] = {
    "en": {
        "connector": re.compile(
            r"^(?:Consequently|Furthermore|Moreover|Additionally|Therefore|Nevertheless|Meanwhile|Notably|Thus|Hence|"
            r"Ultimately|In addition|As a result|In conclusion|Overall|Indeed|Firstly|Secondly|Importantly|In essence|"
            r"It is worth noting)\b"
        ),
        "not_but": re.compile(
            r"\b(?:not|n't)\b[^.;:!?]{1,70}?(?:,\s*but\b|;\s*it\b|—\s*it\b|\bbut rather\b|\bbut also\b)"
            r"|\bless about\b[^.;:!?]{1,70}?\bthan\b|\bmore about\b[^.;:!?]{1,70}?\bthan\b",
            re.I,
        ),
        "meaning": re.compile(
            r"\b(?:symboli[sz]\w*|represents?|representing|embod(?:y|ies|ying)|evok\w*|speaks to|invites? (?:the )?viewers?|"
            r"metaphor for|underscor\w*|stands? for|captures? the essence|mirror(?:s|ing)|serves? as a (?:reminder|symbol)|"
            r"a reminder of|a sign of|the core of|inherent|reflects? (?:on |the )?)",
            re.I,
        ),
        "press": re.compile(
            r"\b(?:explor\w*|examin(?:es|ing)|interrogat\w+|delv\w*|conveys?|a meditation on|a reflection on|"
            r"a dialogue between|the interplay (?:of|between)|the tension between|invites us|challenges? (?:the|our) )",
            re.I,
        ),
        "hype": re.compile(
            r"\b(?:stunning|breathtaking|mesmeri[sz]ing|captivating|astonish\w*|awe-inspir\w*|extraordinary|unparalleled|"
            r"groundbreaking|game-chang\w*|revolutionary|incredibl[ey]|amazing|magical|truly|profound(?:ly)?|tapestry|"
            r"testament|realm|seamless(?:ly)?|unleash\w*|elevat\w*|embark\w*|journey|vibrant|striking|powerful|unique|"
            r"indelible|harmonious|ethereal|haunting(?:ly)?|evocative|enigmatic|poignant)\b",
            re.I,
        ),
        "third_person": re.compile(r"\b(?:Stefan Eisele|the artist|the creator)\b", re.I),
        "address": re.compile(r"\b(?:you|your|yours)\b", re.I),
    },
    "de": {
        "connector": re.compile(
            r"^(?:Folglich|Darüber hinaus|Zudem|Außerdem|Daher|Somit|Des Weiteren|Ferner|Letztlich|Letztendlich|Insgesamt|"
            r"Zusätzlich|Infolgedessen|Im Wesentlichen|Bemerkenswerterweise|Es ist wichtig)\b"
        ),
        "not_but": re.compile(
            r"\b(?:nicht|kein\w*)\b[^.;:!?]{1,70}?,\s*sondern\b|\bweniger um\b[^.;:!?]{1,70}?\bals um\b",
            re.I,
        ),
        "meaning": re.compile(
            r"\b(?:symbolisier\w*|steht für|stehen für|verkörper\w*|evozier\w*|lädt (?:den |die )?Betrachter\w*|"
            r"unterstreich\w*|spiegel\w* (?:wider|die|das|den)|Sinnbild|Metapher für|fängt die Essenz|ein Zeichen für)",
            re.I,
        ),
        "press": re.compile(
            r"\b(?:erforsch\w*|untersuch\w*|beleuchte\w*|hinterfrag\w*|thematisier\w*|Zusammenspiel|Spannungsfeld|"
            r"die Spannung zwischen|ein Dialog zwischen|setzt sich mit|auseinandersetz\w*)",
            re.I,
        ),
        "hype": re.compile(
            r"\b(?:beeindruckend\w*|atemberaubend\w*|faszinierend\w*|fesselnd\w*|einzigartig\w*|unglaublich\w*|"
            r"bahnbrechend\w*|revolutionär\w*|magisch\w*|wahrhaft\w*|tiefgründig\w*|eintauchen|Reise|nahtlos\w*|"
            r"kraftvoll\w*|lebendig\w*|unvergesslich\w*|harmonisch\w*|meisterhaft\w*|ätherisch\w*|eindringlich\w*)\b",
            re.I,
        ),
        "third_person": re.compile(r"\b(?:Stefan Eisele|der Künstler|dem Künstler|des Künstlers|den Künstler)\b"),
        # "Sie" only counts mid-sentence; at the start it is usually "they".
        "address": re.compile(r"(?<=[a-zäöüß,;:] )(?:Sie|Ihnen|Ihr|Ihre[nmrs]?)\b|\b(?:du|dich|dir|dein\w*)\b"),
        "anglicism": re.compile(
            r"\b(?:denois\w*|Layering|Re-?Sampling|Dimblau|dim blue|rust orange|Agency|Artworks?|Feature|seamless|Filmgrain|Grain)\b"
        ),
    },
}

# Tools the model likes to invent. Only flagged when the facts don't name them.
_TOOLS = {
    "Stable Diffusion": r"stable diffusion", "SDXL": r"\bsdxl\b", "SD 1.5": r"\bsd ?1\.5\b",
    "Midjourney": r"midjourney", "DALL-E": r"dall[-·]?e", "Flux": r"\bflux\b", "ControlNet": r"control ?net",
    "IP-Adapter": r"ip-?adapter", "Photoshop": r"photoshop", "Lightroom": r"lightroom", "Blender": r"\bblender\b",
    "Runway": r"\brunway\b", "Kling": r"\bkling\b", "Sora": r"\bsora\b", "Firefly": r"firefly",
    "inpainting": r"inpaint\w*", "outpainting": r"outpaint\w*", "img2img": r"img2img|image-to-image",
    "LoRA": r"\blora", "upscale": r"upscal\w*|hochskalier\w*", "Detail Daemon": r"detail daemon",
    "SeedVR2": r"seedvr", "ComfyUI": r"comfyui", "Z-Image": r"z-image", "GAN": r"\bgans?\b",
}

WEIGHTS = {
    "tool": 6, "number": 4, "leak": 6, "third_person": 5, "address": 3, "meaning": 3, "press": 2,
    "not_but": 2, "connector": 2, "hype": 2, "anglicism": 2, "exclaim": 2, "long": 1, "staccato": 1,
    "opener_run": 1, "length": 2, "keyphrase": 1, "todo": 0.5, "slogan": 2, "label": 3,
}
_LABEL_START = re.compile(r"^(?:This|These|Diese[rsmn]?)\b", re.I)
# Findings a sentence rewrite can fix. The rest is reported, not repaired.
SENTENCE_RULES = {
    "tool", "number", "leak", "third_person", "address", "meaning", "press", "not_but",
    "connector", "hype", "anglicism", "exclaim", "long", "opener_run", "staccato", "slogan", "label",
}


@dataclass
class Finding:
    rule: str
    message: str
    sentence: int | None = None   # 1-based over the whole text; None = text-level

    def __str__(self) -> str:
        where = f"[{self.sentence}] " if self.sentence else ""
        return f"{where}{self.rule}: {self.message}"


def keyphrase_pattern(keyphrase: str) -> re.Pattern | None:
    """The keyphrase with inflected endings allowed: "surreale ki-kunst" also
    finds "surrealer KI-Kunst", "ai photograph" also "AI photographs"."""
    words = re.findall(r"[\wäöüß]+(?:-[\wäöüß]+)*", (keyphrase or "").lower())
    if not words:
        return None
    parts = []
    for word in words:
        stem = re.sub(r"(?:en|er|es|em|e|n|s)$", "", word) if len(word) > 4 else word
        parts.append(re.escape(stem) + r"[\wäöüß]*")
    return re.compile(r"\b" + r"[\s-]+".join(parts) + r"\b", re.I)


def has_keyphrase(text: str, keyphrase: str) -> bool:
    pattern = keyphrase_pattern(keyphrase)
    return bool(pattern and pattern.search(text or ""))


_STOP = set("""a an the and or but of in on at to for with from by as is are was were be been it its this that these
those other another each every one two three four five six some all my i me we our you your he his she her they them their
there here than then so very just only not no also more most der die das den dem des ein eine einer eines einem einen und
oder aber in im an am auf aus mit von zu zum zur bei für ist sind war waren wird werden es sie er ich mein meine wir uns
dieser diese dieses diesem diesen andere anderen anderer übrigen alle jede jeder nicht kein keine auch nur so wie als""".split())


def _shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    """Runs of n words with at least three content words. Function-word runs
    like "the other images in this" are everyday English, not a copy."""
    tokens = re.findall(r"[a-zäöüß0-9]+", text.lower())
    runs = (tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return {run for run in runs if sum(1 for t in run if t not in _STOP) >= 3}


def _numbers_in(text: str) -> list[str]:
    text = _TODO.sub(" ", text)
    return [m.replace(",", ".") for m in re.findall(r"(?<![\w#])\d+(?:[.,]\d+)?(?![\w])", text)]


def _same_number(value: str, known: set[float]) -> bool:
    try:
        v = float(value)
    except ValueError:
        return True
    return any(abs(v - k) < 1e-6 for k in known)


_NEGATION = {
    "en": re.compile(r"\b(?:not|n't|never|no longer)\b", re.I),
    "de": re.compile(r"\b(?:nicht|kein\w*|nie)\b", re.I),
}
_RESTART = {
    "en": re.compile(r"^(?:It is|It's|This is|That is|They are|It was|This was)\b"),
    "de": re.compile(r"^(?:Es ist|Das ist|Sie ist|Sie sind|Er ist|Es war|Das war)\b"),
}


def _in_notes(hit: str, stems: set[str]) -> bool:
    words = re.findall(r"[a-zäöüß]{6,}", hit)
    return bool(words) and all(w[:6] in stems for w in words)


def check(
    doc: Doc,
    *,
    lang: str,
    mode: str,
    facts_text: str = "",
    notes: str = "",
    looks_text: str = "",
    example_text: str = "",
    keyphrase: str = "",
    min_words: int = 0,
    max_words: int = 0,
) -> list[Finding]:
    rules = RULES[lang]
    found: list[Finding] = []
    sents = doc.flat()
    source = f"{facts_text}\n{notes}\n{looks_text}".lower()
    known_numbers = {float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", source)}
    # Stefan's own words are never a style fault, also across languages ("harmonious" ↔ "harmonisch").
    notes_stems = {w[:6] for w in re.findall(r"[a-zäöüß]{6,}", (notes or "").lower())}
    # Phrases the facts share with the example (the palette name, a tool) are fair to reuse.
    example = (_shingles(example_text) - _shingles(source)) if example_text else set()

    not_but_seen = 0
    for n, s in enumerate(sents, 1):
        bare = _TODO.sub(" ", s)
        if rules["connector"].search(bare):
            found.append(Finding("connector", "starts with a connector adverb", n))
        # The tick also comes split in two: "This is not a flaw. It is a feature."
        split_contrast = n > 1 and _NEGATION[lang].search(sents[n - 2]) and _RESTART[lang].match(bare)
        if rules["not_but"].search(bare) or split_contrast:
            not_but_seen += 1
            if not_but_seen > 1:
                found.append(Finding("not_but", "second 'not X, but Y' contrast (max one per text)", n))
        for rule in ("meaning", "press", "hype", "third_person", "anglicism"):
            pattern = rules.get(rule)
            if pattern is None:
                continue
            hits = sorted({h.strip().lower() for h in pattern.findall(bare)})
            if rule in ("meaning", "press", "hype"):
                hits = [h for h in hits if not _in_notes(h, notes_stems)]
            if hits:
                found.append(Finding(rule, ", ".join(hits), n))
        if mode != "lab" and rules["address"].search(bare):
            found.append(Finding("address", "speaks to the reader", n))
        if mode == "lab" and lang == "de" and re.search(r"(?<=[a-zäöüß,;:] )(?:Sie|Ihnen)\b", bare):
            found.append(Finding("address", "'Sie' in a lab text (use du)", n))
        if "!" in bare:
            found.append(Finding("exclaim", "exclamation mark", n))
        if len(_words(bare)) > 25:
            found.append(Finding("long", f"{len(_words(bare))} words (max 25)", n))
        for tool, pattern in _TOOLS.items():
            if re.search(pattern, bare, re.I) and not re.search(pattern, source, re.I):
                found.append(Finding("tool", f"{tool} is not in the facts", n))
        invented = [x for x in _numbers_in(bare) if not _same_number(x, known_numbers)]
        if invented:
            found.append(Finding("number", f"{', '.join(invented)} not in the facts", n))
        if example and _shingles(bare) & example:
            found.append(Finding("leak", "copies a phrase from the example text", n))

    # runs: four very short sentences, or three with the same opening word
    short_run, opener_run, last_opener = 0, 1, ""
    for n, s in enumerate(sents, 1):
        words = _words(s)
        short_run = short_run + 1 if 0 < len(words) <= 5 else 0
        if short_run == 4:
            found.append(Finding("staccato", "four very short sentences in a row", n))
        opener = words[0].lower().strip("„\"'(") if words else ""
        opener_run = opener_run + 1 if opener and opener == last_opener else 1
        last_opener = opener
        if opener_run == 3:
            found.append(Finding("opener_run", f"three sentences in a row start with '{opener}'", n))

    # a paragraph of clipped sentences, and a slogan at the very end
    n = 0
    for para in doc.paras:
        counts = [len(_words(s)) for s in para if not _TODO.fullmatch(s.strip())]
        n += len(para)
        if len(counts) >= 5 and sum(counts) / len(counts) < 9:
            found.append(Finding("staccato", f"paragraph averages {sum(counts) / len(counts):.0f} words per sentence", n))
    tail = [len(_words(s)) for s in sents[-3:] if not _TODO.fullmatch(s.strip())]
    if mode != "lab" and len(tail) == 3 and max(tail) <= 6:
        found.append(Finding("slogan", "ends on a row of slogan-short sentences", len(sents)))

    words = doc.words()
    if min_words and words < min_words:
        found.append(Finding("length", f"{words} words (min {min_words})"))
    if max_words and words > max_words:
        found.append(Finding("length", f"{words} words (max {max_words})"))
    if keyphrase:
        first = " ".join(doc.paras[0]) if doc.paras else ""
        if not has_keyphrase(first, keyphrase):
            found.append(Finding("keyphrase", f"'{keyphrase}' not in the first paragraph"))
        # The phrase as a label on the work: "This surreal AI art series holds …".
        for n, s in enumerate(sents, 1):
            if _LABEL_START.match(s) and has_keyphrase(s, keyphrase):
                found.append(Finding("label", f"sentence only carries the keyphrase as a label ('{s.split()[0]} {keyphrase} …')", n))
    todos = len(_TODO.findall(doc.text()))
    if todos:
        found.append(Finding("todo", f"{todos} open question(s) for Stefan"))
    return found


def score(findings: list[Finding]) -> float:
    return sum(WEIGHTS.get(f.rule, 1) for f in findings)


_NOTABLE_WORDS = {
    "digit": r"digit|ziffer|zahlenfolge|no subject|kein(?:e|en)? (?:motiv|thema)",
    "one and the same prompt subject": r"same prompt|one prompt|selben prompt|demselben|gleichen prompt",
}


def coverage(doc: Doc, facts_text: str) -> int:
    """How many concrete facts a draft uses: named models and LoRAs, numbers
    from the facts, and the NOTABLE fact. Breaks ties towards the concrete."""
    text = " ".join(doc.flat()).lower()
    points = 0
    names = set(re.findall(r"^- ([^:]+):", facts_text, re.M)) | set(re.findall(r"MODEL: ([^,(\n]+)", facts_text))
    points += sum(1 for name in names if name.strip().lower() in text)
    numbers = {x for x in re.findall(r"\d+(?:\.\d+)?", facts_text) if len(x) < 6}
    for x in numbers:
        pattern = r"(?<![\d.,])" + re.escape(x).replace(r"\.", "[.,]") + r"(?![\d])"
        if re.search(pattern, text):
            points += 1
    for line in re.findall(r"^NOTABLE: (.*)$", facts_text, re.M):
        for key, pattern in _NOTABLE_WORDS.items():
            if key in line.lower() and re.search(pattern, text):
                points += 3
    return points


# Rules a one-sentence fix can settle without hurting the flow.
HARD_RULES = {
    "tool", "number", "leak", "third_person", "address", "meaning", "press", "not_but",
    "connector", "hype", "anglicism", "exclaim", "label",
}


def by_sentence(findings: list[Finding], rules: set[str] = SENTENCE_RULES) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for f in findings:
        if f.sentence and f.rule in rules:
            out.setdefault(f.sentence, []).append(f"{f.rule}: {f.message}")
    return out


def meta_findings(text: str, *, lang: str, keyphrase: str, lo: int, hi: int) -> list[str]:
    """Problems of a meta description or excerpt (short, single-sentence fields)."""
    problems: list[str] = []
    if not lo <= len(text) <= hi:
        problems.append(f"has {len(text)} characters, needs {lo}–{hi}")
    if keyphrase and not has_keyphrase(text, keyphrase):
        problems.append(f"must contain the exact phrase '{keyphrase}'")
    rules = RULES[lang]
    for rule in ("meaning", "press", "hype", "third_person"):
        hits = sorted({h.strip().lower() for h in rules[rule].findall(text)})
        if hits:
            problems.append(f"avoid: {', '.join(hits)}")
    if "!" in text:
        problems.append("no exclamation mark")
    if re.search(r"\b(?:Entdecken Sie|Erleben Sie|Discover|Explore)\b", text):
        problems.append("no call to action")
    return problems
