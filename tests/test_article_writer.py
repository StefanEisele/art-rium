"""
Tests for the article writer's deterministic parts: facts from the database,
house-style checks, parsing of the model's prose. No LLM, no DB, no network.
"""
from datetime import datetime
from types import SimpleNamespace

from services.article_writer import checks, pipeline
from services.article_writer import facts as F
from services.article_writer.checks import Doc

TAIL = "in the style of contemplative absurdities and neo-ultra panavision 70, surrealism, weirdcore/oddcore, Rust orange and dim blue, VHS filter"


def _image(prompt, loras, **extra):
    base = dict(prompt=prompt, loras=loras, workflow_name="z-image_turbo", width=1080, height=1920,
                created_at=datetime(2026, 10, 23, 12, 0), enhance_strength=100, grain_strength=None,
                detail_amount=0.15, upscale_scale=None, upscale_model=None, crop_box=None, rating=None,
                title=None, notes=None, crop_width=None, crop_height=None, upscale_width=None, upscale_height=None)
    return SimpleNamespace(**{**base, **extra})


ALTERATION = [
    _image(f"zidiusArt, art_vision, artvis3, Psychologically charged conceptual photograph of merging of a door and a human , a long detail shot of a wave of foaming plastic film, {TAIL}",
           [{"name": "zImageT_zidiusArt_melancholy.safetensors", "strength": 0.1},
            {"name": "artvision_v3_epoch7.safetensors", "strength": 0.15}], grain_strength=50),
    _image(f"zidiusArt, art_vision, rustorangeanddimblue, artvis3, Psychologically charged conceptual photograph, #28383827272837272636372 , {TAIL}",
           [{"name": "zImageT_zidiusArt_melancholy.safetensors", "strength": 0.4},
            {"name": "artvision_v3_epoch7.safetensors", "strength": 0.3}], rating=5,
           created_at=datetime(2026, 9, 22, 18, 0)),
]


def test_split_prompt_keeps_only_the_subject():
    subject, tail = F.split_prompt(ALTERATION[0].prompt)
    assert subject == "merging of a door and a human, a long detail shot of a wave of foaming plastic film"
    assert tail.startswith("in the style of contemplative absurdities")
    assert F.split_prompt(ALTERATION[1].prompt)[0] == "#28383827272837272636372"
    assert F.split_prompt("a red chair in fog") == ("a red chair in fog", "")


def test_render_facts_summarises_the_series():
    facts = F.collect(ALTERATION, mode="work", series_name="Alteration", notes="Ein subtiles Ungleichgewicht.")
    text = F.render(facts)
    assert "IMAGES: 2" in text and "portrait 1080 × 1920 px" in text and "September–October 2026" in text
    assert "MODEL: Z-Image Turbo, run in ComfyUI." in text
    assert "- Melancholy: 0.10–0.40, in 2 of 2 images." in text
    assert "Art Vision v3: 0.15–0.30" in text and "My own LoRA: trained on 46 curated" in text
    assert "image 2: no words, only the digit string" in text
    assert "POST-PROCESSING" not in text          # a work text names no post-processing
    lab = F.render(F.collect(ALTERATION, mode="lab", series_name="Alteration", notes=""))
    assert "film grain 50 on 1 of 2" in lab and "automatic tone correction on 2 of 2" in lab
    assert "MY RATING: image 2 = 5/5." in text
    assert facts.year == "2026"


def test_unknown_lora_origin_is_not_claimed():
    facts = F.collect([_image("x", [{"name": "zImageT_zidiusArt_melancholy.safetensors", "strength": 0.4}])],
                      mode="work", series_name="S", notes="")
    assert "own" not in F.render(facts).lower()


def test_sentences_keep_abbreviations_decimals_and_todo_units():
    doc = Doc.parse("Ich setze z. B. 0,15. [TODO: Warum? Wieso?] Dann rechne ich.\n\nZweiter Absatz.")
    assert doc.flat() == ["Ich setze z. B. 0,15.", "[TODO: Warum? Wieso?]", "Dann rechne ich.", "Zweiter Absatz."]
    assert doc.replace({2: "", 3: "Danach rechne ich."}).text() == "Ich setze z. B. 0,15. Danach rechne ich.\n\nZweiter Absatz."


def _rules(text, lang="en", **kw):
    return {(f.rule, f.sentence) for f in checks.check(Doc.parse(text), lang=lang, mode="work", **kw)}


def test_checks_flag_the_house_style_ticks():
    found = _rules(
        "The series explores the tension between rust and blue. Furthermore, it is stunning. "
        "It is not a copy, but a translation. It is not loud, but quiet. You can see it!"
    )
    assert {("press", 1), ("connector", 2), ("hype", 2), ("not_but", 4), ("address", 5), ("exclaim", 5)} <= found
    assert ("not_but", 3) not in found     # the first contrast is allowed


def test_checks_catch_invented_tools_numbers_and_copied_example_phrases():
    facts = "MODEL: Z-Image Turbo. LORAS: Melancholy 0.10–0.40."
    found = _rules(
        "I used Stable Diffusion and ControlNet. Melancholy ran at 0.4, the rest at 0.8. "
        "Normally, a model producing three heads counts as a failure.",
        facts_text=facts, example_text="Normally, a model producing three heads counts as a failure.",
    )
    assert ("tool", 1) in found and ("number", 2) in found and ("leak", 3) in found
    assert ("number", 1) not in found


def test_german_checks_know_decimal_commas_and_anglicisms():
    found = _rules("Melancholy lief mit 0,40. Rostorange gegen Dimblau. Zudem erforscht die Serie das.",
                   lang="de", facts_text="Melancholy 0.10–0.40")
    assert ("number", 1) not in found
    assert ("anglicism", 2) in found and ("connector", 3) in found and ("press", 3) in found


def test_keyphrase_and_length_are_text_level_findings():
    found = checks.check(Doc.parse("A man in film. Foam rises."), lang="en", mode="work",
                         keyphrase="surreal ai art", min_words=150)
    assert {f.rule for f in found} == {"keyphrase", "length"}


def test_keyphrase_may_be_inflected():
    assert checks.has_keyphrase("Bilder dieser surrealen KI-Kunst stehen still.", "surreale ki-kunst")
    assert checks.has_keyphrase("Six surreal AI photographs.", "surreal ai photograph")
    assert not checks.has_keyphrase("Surreal pictures made with AI.", "surreal ai art")


def test_meta_findings_count_characters_and_keyphrase():
    assert checks.meta_findings("Too short.", lang="en", keyphrase="ai art", lo=120, hi=156)[:2] == [
        "has 10 characters, needs 120–156", "must contain the exact phrase 'ai art'"]
    good = "Six images of surreal ai art made with Z-Image Turbo: a man wrapped in plastic film, a rose in rust gravel, a shirt with a bowl."
    assert checks.meta_findings(good, lang="en", keyphrase="surreal ai art", lo=120, hi=156) == []


def test_clean_prose_drops_preamble_and_markup_for_works():
    raw = "Here is the text:\n\n## Alteration\n\n**A man** stands *barefoot*.\n\n- Foam rises."
    assert pipeline.clean_prose(raw, "work") == "A man stands barefoot.\n\nFoam rises."


def test_essay_and_lab_slots_parse_markdown():
    ctx = pipeline.Context(mode="essay", facts=F.collect([], mode="essay", series_name="", notes=""), looks=[])
    essay = pipeline.essay_slots(ctx, "en", {"body_text": "Intro one.\n\nIntro two.\n\n## Finite Keys\n\nBody A.\n\n## Open Ends\n\nBody B.",
                                             "excerpt": "", "meta_description": "", "tags": [], "alts": [], "review": []})
    assert essay["intro"] == ["Intro one.", "Intro two."]
    assert [m["heading"] for m in essay["movements"]] == ["Finite Keys", "Open Ends"]
    lab = pipeline.lab_slots(ctx, "de", {"body_text": "## Problem\n\nZu langsam.\n\n## Ansatz\n\nZ-Image Turbo.\n\n## Schritte\n\n1. Lade den Workflow.\n2. Setz die Steps\n   auf 9.\n\n```json\n{\"steps\": 9}\n```\n\n## Ergebnis\n\nSchneller.\n\n## Warum das zählt\n\nZeit.",
                                         "excerpt": "", "meta_description": "", "tags": [], "alts": [], "review": []})
    assert lab["problem"] == "Zu langsam." and lab["steps"] == ["Lade den Workflow.", "Setz die Steps auf 9."]
    assert lab["code_blocks"] == [{"language": "json", "code": '{"steps": 9}', "caption": ""}]
    assert lab["why_it_matters"] == "Zeit." and lab["hardware_context"].startswith("Stand: ")


def test_cut_off_critic_json_keeps_the_complete_items():
    import json
    broken = '{"issues": [{"n": 1, "type": "x", "why": "a"}, {"n": 2, "type": "y", "why": "b"}, {"n": 3, "why": "cut'
    assert [i["n"] for i in json.loads(pipeline._close_json(broken))["issues"]] == [1, 2]


def test_alt_texts_are_shortened_at_a_clause_not_mid_phrase():
    alt = "A person meditates on a bed under an exploding light, and the same person meditates on a blanket in a forest"
    assert pipeline._clip(alt, 90) == "A person meditates on a bed under an exploding light"


def test_the_example_texts_pass_their_own_checks():
    """An example that breaks the rules teaches the model to break them."""
    import glob
    for path in glob.glob(str(pipeline._PROMPTS / "examples" / "work.*.md")):
        lang = path.split(".")[-2]
        text = open(path, encoding="utf-8").read()
        notes = text.split("NOTES:")[1].split("</")[0]
        found = checks.check(Doc.parse(pipeline._example_output(text)), lang=lang, mode="work",
                             facts_text=text, notes=notes, min_words=150, max_words=300)
        assert [str(f) for f in found if f.rule != "todo"] == [], path


def test_example_is_never_the_series_being_written():
    assert "Paradigm Shift" in pipeline.pick_example("work", "en", "Alteration")
    assert "Alteration" in pipeline.pick_example("work", "de", "Paradigm Shift")
    assert pipeline.pick_example("work", "en", "Calm in Chaos")


# ── Working an answer into an open question ─────────────────────────────────

import pytest as _pytest


@_pytest.fixture
def weave_llm(monkeypatch):
    calls = {}

    async def fake_json(**kwargs):
        calls.update(kwargs)
        return calls.pop("_reply", {"text": "I took the digit strings from my seed list."})

    async def no_models():
        return []

    async def free(keep=None):
        calls["freed"] = True

    monkeypatch.setattr(pipeline, "llm_json", fake_json)
    monkeypatch.setattr(pipeline, "_resident_models", no_models)
    monkeypatch.setattr(pipeline, "_free_gpu", free)
    return calls


async def test_weave_answer_writes_only_the_spot_from_the_notes(weave_llm):
    out = await pipeline.weave_answer(
        lang="en", mode="work", question="Why these digit strings?",
        before="Four prompts name no subject.", after="", notes="seed list,  empty room",
    )
    assert out == {"text": "I took the digit strings from my seed list.", "findings": []}
    assert "NOTES\nseed list, empty room" in weave_llm["user_text"]
    assert "AFTER\n(end of the paragraph)" in weave_llm["user_text"]
    assert weave_llm["system"].startswith("You write one or two sentences")
    assert weave_llm["freed"] is True


async def test_weave_answer_strips_todos_quotes_and_reports_style_findings(weave_llm):
    weave_llm["_reply"] = {"text": '"Furthermore, this stunning choice symbolises chance. [TODO: more?]"'}
    out = await pipeline.weave_answer(lang="en", mode="work", question="Why?", before="", after="", notes="chance")
    assert out["text"] == "Furthermore, this stunning choice symbolises chance."
    rules = {f.split(":")[0] for f in out["findings"]}
    assert {"connector", "hype", "meaning"} <= rules


async def test_weave_answer_keeps_the_gpu_alone_while_a_job_runs(weave_llm):
    await pipeline.weave_answer(lang="de", mode="work", question="Warum?", before="", after="", notes="Zufall", job_running=True)
    assert "freed" not in weave_llm
    assert weave_llm["system"].startswith("Du schreibst einen oder zwei Sätze")


async def test_weave_answer_needs_notes_and_text(weave_llm):
    with _pytest.raises(ValueError):
        await pipeline.weave_answer(lang="en", mode="work", question="Why?", before="", after="", notes="  ")
    weave_llm["_reply"] = {"text": "[TODO: no idea]"}
    with _pytest.raises(RuntimeError):
        await pipeline.weave_answer(lang="en", mode="work", question="Why?", before="", after="", notes="x")


# ── Facts the 2026-11-15 revision added, the interview, the label check ─────

def _img(prompt, seed, loras=(("melancholy.safetensors", 0.2),)):
    return SimpleNamespace(prompt=prompt, seed=seed, workflow_name="z-image_turbo",
                           loras=[{"name": n, "strength": s} for n, s in loras], created_at=None)


def test_notable_names_the_same_prompt_and_the_seed_only_twins():
    empty = "Psychologically charged conceptual photograph, #2838, in the style of contemplative absurdities"
    images = [
        _img("Psychologically charged conceptual photograph, a door, in the style of contemplative absurdities", 1),
        _img(empty, 2), _img(empty, 3),
        _img(empty, 4, (("melancholy.safetensors", 0.4),)), _img(empty, 5, (("melancholy.safetensors", 0.4),)),
    ]
    facts = F.collect(images, mode="work", series_name="X", notes=None, siblings={2: 1, 3: 1, 4: 1, 5: 1})
    lines = F.notable(facts)
    assert any("Images 2, 3, 4 and 5 come from the exact same prompt" in l and "seed and the LoRA weights" in l for l in lines)
    assert any("Images 2 and 3 share every setting except the seed; images 4 and 5" in l for l in lines)
    assert any("gave 5 saved images in my archive; 4 are in this set, 1 is not" in l for l in lines)


def test_notes_with_answers_keeps_only_answered_questions():
    notes = pipeline.notes_with_answers("Meine Notiz.", [
        {"question": "Warum Ziffern?", "answer": " zufällig getippt "},
        {"question": "Was fehlt?", "answer": ""},
    ])
    assert notes == "Meine Notiz.\n\nMY ANSWERS TO QUESTIONS ABOUT THIS SERIES:\nQ: Warum Ziffern?\nA: zufällig getippt"
    assert pipeline.notes_with_answers(None, None) == ""


async def test_interview_returns_at_most_three_distinct_questions(monkeypatch):
    async def fake_json(**kwargs):
        assert "NOTABLE" in kwargs["user_text"] or "FACTS" in kwargs["user_text"]
        return {"questions": [{"question": f"Frage {i}?", "about": "x"} for i in (1, 1, 2, 3, 4)]}

    async def none():
        return []

    async def free(keep=None):
        return None

    monkeypatch.setattr(pipeline, "llm_json", fake_json)
    monkeypatch.setattr(pipeline, "_resident_models", none)
    monkeypatch.setattr(pipeline, "_free_gpu", free)
    facts = F.collect([_img("a door", 1)], mode="work", series_name="X", notes=None)
    questions = await pipeline.interview(facts)
    assert [q["question"] for q in questions] == ["Frage 1?", "Frage 2?", "Frage 3?"]


def test_keyphrase_as_a_label_is_flagged():
    doc = Doc.parse("A man stands at a door. This surreal AI art series holds these figures together.")
    found = checks.check(doc, lang="en", mode="work", keyphrase="surreal AI art")
    assert any(f.rule == "label" and f.sentence == 2 for f in found)
    doc = Doc.parse("Four of the six images come from one prompt with no subject.")
    assert not any(f.rule == "label" for f in checks.check(doc, lang="en", mode="work", keyphrase="prompt with no subject"))


def test_particular_fixes_a_grammatical_keyphrase_for_notable_series():
    empty = F.collect([_img("a door", 1), _img("#2838", 2)], mode="work", series_name="X", notes=None)
    assert F.particular(empty, "en") == ("prompt with no subject", "a prompt with no subject")
    same = F.collect([_img("a door", 1), _img("a door", 2), _img("a wall", 3)], mode="work", series_name="X", notes=None)
    assert F.particular(same, "de") == ("ein Prompt mit verschiedenen Seeds", "ein Prompt, viele Seeds")
    plain = F.collect([_img("a door", 1), _img("a wall", 2)], mode="work", series_name="X", notes=None)
    assert F.particular(plain, "en") is None
