"""
Tests for the static-site article publisher: pure Markdown rendering, writing
a post folder, and the draft/publish cycle. No LLM, DB server or network.
"""
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.config import settings
from services.site_publisher import markdown as md
from services.site_publisher import publisher
from services.site_publisher.markdown import Picture

PICS = [Picture(f"p-{i}.jpg", f"alt {i}") for i in range(1, 5)]


def _video(url):
    return SimpleNamespace(id="v", youtube_url=url)


@pytest.fixture(autouse=True)
def artist_links(monkeypatch):
    monkeypatch.setattr(settings, "artist_website_url", "https://www.stefaneisele.com")
    monkeypatch.setattr(settings, "artist_instagram_url", "https://www.instagram.com/x/")


def _essay_slots():
    return {
        "title": "On Rust & Light",
        "excerpt": "A short excerpt.",
        "tags": ["rust", "light"],
        "meta_description": "Meta text.",
        "focus_keyphrase": "rust light",
        "intro": ["First paragraph with *stars* and <tags>."],
        "movements": [
            {"heading": "One", "body": ["Body one.", "[VIDEO_1]"]},
            {"heading": "Two", "body": ["Body two."]},
        ],
        "closing": "The end.",
    }


def _work_slots():
    return {
        "opening_line": "A quiet line.",
        "body": ["Body."],
        "metadata": {"year": "2026", "medium": "AI image"},
        "available_works_intro": "Prints exist.",
        "larger_practice": ["Part of [PARENT_SERIES] since 2024."],
    }


def _lab_slots():
    return {
        "problem": "Too slow.",
        "solution_intro": "Para one.\n\nPara two.",
        "tool_stack": ["ComfyUI", "Blender"],
        "hardware_context": "On one GPU.",
        "steps": ["Load it", "Run it"],
        "code_blocks": [{"language": "python", "code": "a = '```'\nprint(a)", "caption": "The script"}],
        "result": "Faster.",
        "why_it_matters": "Time.",
    }


def test_escape_keeps_markup_out_and_flattens_lines():
    assert md.escape_md("a *b*\n  c") == r"a \*b\* c"
    assert md.escape_md("# not a heading") == r"\# not a heading"
    assert md.escape_md("- not a list") == r"\- not a list"
    assert md.escape_md("1. not a list") == r"1\. not a list"
    assert md.escape_md("<script>") == r"\<script\>"


def test_parent_token_becomes_a_link_and_keeps_the_spaces():
    parent = {"name": "Rust [One]", "url": "https://x.de/a b/"}
    assert md.prose("In [PARENT_SERIES] now", parent) == r"In [Rust \[One\]](<https://x.de/a b/>) now"


def test_gallery_is_one_paragraph_without_brackets_in_alt():
    text = md.gallery([Picture("a.jpg", "one [two]"), Picture("b.jpg", "three")])
    assert text == "![one two](./images/a.jpg)\n![three](./images/b.jpg)"


def test_essay_places_video_splits_galleries_and_has_no_footer():
    out = md.render_essay(_essay_slots(), "en", PICS, [_video("https://youtu.be/abcdefghijk")])
    assert r"\*stars\*" in out and r"\<tags\>" in out
    assert "\n\nhttps://youtu.be/abcdefghijk\n\n" in out
    assert "[VIDEO_1]" not in out
    assert out.index("p-1.jpg") < out.index("## One") < out.index("p-3.jpg")
    # The site footer links Instagram; the old "Folgen Sie …" line addressed the reader.
    assert "Instagram" not in out and out.rstrip().endswith("The end.")


def test_video_token_without_video_is_dropped():
    out = md.render_essay(_essay_slots(), "en", PICS)
    assert "VIDEO" not in out


def test_unused_video_is_appended():
    slots = _essay_slots()
    slots["movements"][0]["body"] = ["Body one."]
    out = md.render_essay(slots, "en", PICS, [_video("https://youtu.be/abcdefghijk")])
    assert "https://youtu.be/abcdefghijk" in out


def test_work_single_image_goes_into_the_text():
    out = md.render_work(_work_slots(), "de", PICS[:1], None, None)
    assert "![alt 1](./images/p-1.jpg)" in out
    assert out.startswith("*A quiet line.*")
    assert "- **Jahr:** 2026" in out


def test_work_singulart_is_a_text_link_without_remote_image():
    links = [{"title": "Print", "url": "https://singulart.com/x", "thumbnail_url": "https://cdn/x.jpg"}]
    parent = {"name": "Rust", "url": "https://x.de/rust/"}
    out = md.render_work(_work_slots(), "en", PICS[:2], links, parent)
    assert "https://cdn/x.jpg" not in out
    assert "[Available on Singulart](<https://singulart.com/x>)" in out
    assert "[Available on Singulart →](<https://singulart.com/x>)" in out
    assert "Part of [Rust](<https://x.de/rust/>) since 2024." in out


def test_lab_code_fence_outgrows_backticks_in_the_code():
    out = md.render_lab(_lab_slots(), "en", PICS[:2])
    assert "````python\na = '```'\nprint(a)\n````" in out
    assert "1. Load it\n2. Run it" in out
    assert "**Tool stack:** ComfyUI, Blender" in out
    assert "Para one.\n\nPara two." in out


def test_frontmatter_quotes_text_and_skips_empty_values():
    out = md.frontmatter({"title": 'A "quoted": title', "draft": True, "tags": ["ä"], "cover": None, "excerpt": ""})
    assert 'title: "A \\"quoted\\": title"' in out
    assert "draft: true" in out
    assert '  - "ä"' in out
    assert "cover" not in out and "excerpt" not in out


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "site_repo_dir", tmp_path)
    (tmp_path / "src/content/posts/essays").mkdir(parents=True)
    source = tmp_path / "source.PNG"
    source.write_bytes(b"png")
    monkeypatch.setattr(publisher, "resolve_image_path", lambda image: source)
    return tmp_path


def _write(mode="essay", slots=None, languages=("en", "de")):
    slots = slots or _essay_slots()
    return publisher.write_post(
        mode=mode,
        bodies={"en": slots, "de": {**slots, "title": "Über Rost & Licht"}},
        languages=languages,
        images=[SimpleNamespace(wp_alt_text="An alt")],
        group_id=uuid.uuid4(),
    )


def test_write_post_creates_a_draft_folder(site):
    post = _write()
    assert post["category"] == "essays" and post["key"] == "on-rust-light"
    folder = site / "src/content/posts/essays/on-rust-light"
    assert (folder / "images/on-rust-light-01.png").read_bytes() == b"png"
    text = (folder / "de.md").read_text(encoding="utf-8")
    assert 'slug: "ueber-rost-licht"' in text
    assert "draft: true" in text
    assert 'cover: "./images/on-rust-light-01.png"' in text
    assert post["urls"]["en"] == "https://www.stefaneisele.com/essays/on-rust-light/"
    assert post["urls"]["de"] == "https://www.stefaneisele.com/de/aufsaetze/ueber-rost-licht/"


def test_a_second_post_with_the_same_title_gets_its_own_folder_and_slug(site):
    first = _write()
    second = _write()
    assert second["key"] == "on-rust-light-2"
    assert first["urls"]["en"] != second["urls"]["en"]
    assert second["urls"]["en"].endswith("/on-rust-light-2/")


def test_work_is_named_after_the_series_and_carries_alt_texts_per_language(site):
    (site / "src/content/posts/works").mkdir(parents=True)
    work = {**_work_slots(), "title": "Alteration: surreal AI art", "display_title": "Alteration",
            "excerpt": "Six images.", "alts": ["A man in plastic film"], "review": ["[2] hype: unique"]}
    post = publisher.write_post(
        mode="work",
        bodies={"en": work, "de": {**work, "title": "Alteration: surreale KI-Kunst", "alts": ["Ein Mann in Folie"]}},
        languages=("en", "de"),
        images=[SimpleNamespace(wp_alt_text="old alt")],
        group_id=uuid.uuid4(),
        series_name="Alteration",
    )
    assert post["urls"]["en"].endswith("/works/alteration/")
    assert post["urls"]["de"].endswith("/de/werke/alteration/")
    folder = site / "src/content/posts/works/alteration"
    de = (folder / "de.md").read_text(encoding="utf-8")
    assert 'coverAlt: "Ein Mann in Folie"' in de and "![Ein Mann in Folie](./images/alteration-01.png)" in de
    assert 'displayTitle: "Alteration"' in de and 'title: "Alteration: surreale KI-Kunst"' in de
    assert '  - "[2] hype: unique"' in (folder / "en.md").read_text(encoding="utf-8")


async def test_publish_refuses_open_todo_questions(site, monkeypatch):
    slots = _essay_slots()
    slots["closing"] = "Why this one? [TODO: reason for the choice]"
    _write(slots=slots)
    deploy = AsyncMock()
    monkeypatch.setattr(publisher, "deploy_site", deploy)
    with pytest.raises(ValueError, match="TODO"):
        await publisher.publish_post(AsyncMock(), "essays", "on-rust-light")
    deploy.assert_not_awaited()
    assert "draft: true" in (site / "src/content/posts/essays/on-rust-light/en.md").read_text(encoding="utf-8")


def test_failed_write_leaves_nothing_behind(site, monkeypatch):
    monkeypatch.setattr(publisher, "_render_body", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _write()
    assert not list((site / "src/content/posts/essays").iterdir())


def test_list_drafts_shows_only_posts_from_this_tool(site):
    _write()
    private = site / "src/content/posts/essays/private-guide"
    private.mkdir()
    (private / "en.md").write_text('---\ntitle: "Guide"\ndraft: true\n---\n', encoding="utf-8")
    drafts = publisher.list_drafts()
    assert [d["key"] for d in drafts] == ["on-rust-light"]
    assert drafts[0]["languages"] == ["en", "de"]


async def test_publish_flips_the_flag_and_deploys(site, monkeypatch):
    _write()
    deploy = AsyncMock()
    monkeypatch.setattr(publisher, "deploy_site", deploy)
    db = AsyncMock()
    await publisher.publish_post(db, "essays", "on-rust-light")
    deploy.assert_awaited_once()
    db.commit.assert_awaited_once()
    assert "draft: false" in (site / "src/content/posts/essays/on-rust-light/en.md").read_text(encoding="utf-8")
    assert publisher.list_drafts() == []


async def test_failed_deploy_puts_the_post_back_to_draft(site, monkeypatch):
    _write()
    monkeypatch.setattr(publisher, "deploy_site", AsyncMock(side_effect=RuntimeError("build failed")))
    db = AsyncMock()
    with pytest.raises(RuntimeError):
        await publisher.publish_post(db, "essays", "on-rust-light")
    db.commit.assert_not_awaited()
    assert "draft: true" in (site / "src/content/posts/essays/on-rust-light/de.md").read_text(encoding="utf-8")


async def test_publish_refuses_posts_this_tool_did_not_write(site):
    private = site / "src/content/posts/essays/private-guide"
    private.mkdir()
    (private / "en.md").write_text('---\ntitle: "Guide"\ndraft: true\n---\n', encoding="utf-8")
    with pytest.raises(ValueError):
        await publisher.publish_post(AsyncMock(), "essays", "private-guide")


async def test_delete_draft_moves_the_folder_away_and_drops_the_rows(site, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "storage")
    _write()
    db = AsyncMock()
    moved = await publisher.delete_draft(db, "essays", "on-rust-light")
    assert not (site / "src/content/posts/essays/on-rust-light").exists()
    assert (moved / "en.md").is_file() and (moved / "images").is_dir()
    assert moved.parent == tmp_path / "storage" / "deleted_drafts"
    db.execute.assert_awaited_once()
    db.commit.assert_awaited_once()
    assert publisher.list_drafts() == []


async def test_delete_draft_refuses_live_posts(site, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "storage")
    _write()
    publisher._set_draft(publisher._post_files("essays", "on-rust-light"), False)
    with pytest.raises(ValueError, match="live"):
        await publisher.delete_draft(AsyncMock(), "essays", "on-rust-light")
    assert (site / "src/content/posts/essays/on-rust-light/en.md").is_file()


async def test_delete_draft_refuses_posts_this_tool_did_not_write(site, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "storage")
    private = site / "src/content/posts/essays/private-guide"
    private.mkdir()
    (private / "en.md").write_text('---\ntitle: "Guide"\ndraft: true\n---\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not written"):
        await publisher.delete_draft(AsyncMock(), "essays", "private-guide")
    assert (private / "en.md").is_file()
    with pytest.raises(FileNotFoundError):
        await publisher.delete_draft(AsyncMock(), "essays", "nothing-here")


# ── Editing a draft ──────────────────────────────────────────────────────────

def _todo_post(site):
    slots = _essay_slots()
    slots["closing"] = "Why this one? [TODO: reason for the choice]"
    _write(slots=slots)
    return site / "src/content/posts/essays/on-rust-light"


def test_read_draft_returns_fields_review_and_body(site):
    folder = _todo_post(site)
    draft = publisher.read_draft("essays", "on-rust-light")
    en = draft["languages"]["en"]
    assert en["fields"]["title"] == "On Rust & Light"
    assert en["fields"]["seoDescription"] == "Meta text."
    assert en["review"] == []
    assert r"\[TODO: reason for the choice\]" in en["body"]
    assert not en["body"].startswith("\n")
    assert draft["languages"]["de"]["fields"]["title"] == "Über Rost & Licht"
    assert draft["version"]
    assert publisher.list_drafts()[0]["todos"] == 2   # one per language
    assert (folder / "en.md").exists()


async def test_save_draft_answers_a_todo_and_keeps_the_rest_of_the_frontmatter(site):
    folder = _todo_post(site)
    before = (folder / "en.md").read_text(encoding="utf-8")
    draft = publisher.read_draft("essays", "on-rust-light")
    body = draft["languages"]["en"]["body"].replace(r"\[TODO: reason for the choice\]", "Because rust holds light.")
    saved = await publisher.save_draft("essays", "on-rust-light", draft["version"], {
        "en": {"fields": {"title": "On Rust and Light", "excerpt": "New\nexcerpt "}, "review": ["[2] hype: unique"], "body": body},
    })
    text = (folder / "en.md").read_text(encoding="utf-8")
    assert "[TODO:" not in text and "Because rust holds light." in text
    assert 'title: "On Rust and Light"' in text and 'excerpt: "New excerpt"' in text
    assert 'artRiumReview:\n  - "[2] hype: unique"\n---\n\n' in text
    for line in before.split("\n---\n")[0].split("\n"):      # untouched frontmatter lines survive
        if line.startswith(("slug:", "draft:", "cover:", "artRiumGroup:", "  - \"rust\"")):
            assert line in text
    assert saved["version"] != draft["version"]
    assert "[TODO:" in (folder / "de.md").read_text(encoding="utf-8")   # DE not sent, not touched


async def test_save_draft_can_clear_the_review_and_empty_optional_fields(site):
    folder = _todo_post(site)
    draft = publisher.read_draft("essays", "on-rust-light")
    await publisher.save_draft("essays", "on-rust-light", draft["version"], {"en": {"review": ["a"]}})
    draft = publisher.read_draft("essays", "on-rust-light")
    assert draft["languages"]["en"]["review"] == ["a"]
    await publisher.save_draft("essays", "on-rust-light", draft["version"], {"en": {"review": [], "fields": {"focusKeyword": ""}}})
    text = (folder / "en.md").read_text(encoding="utf-8")
    assert "artRiumReview" not in text and "focusKeyword" not in text
    assert publisher.read_draft("essays", "on-rust-light")["languages"]["en"]["body"] == draft["languages"]["en"]["body"]


async def test_save_draft_refuses_when_the_file_changed_meanwhile(site):
    folder = _todo_post(site)
    draft = publisher.read_draft("essays", "on-rust-light")
    path = folder / "en.md"
    path.write_text(path.read_text(encoding="utf-8") + "\nEdited in VS Code.\n", encoding="utf-8")
    with pytest.raises(publisher.DraftChanged):
        await publisher.save_draft("essays", "on-rust-light", draft["version"], {"en": {"body": "x"}})
    assert "Edited in VS Code." in path.read_text(encoding="utf-8")


async def test_save_draft_refuses_live_posts_empty_titles_and_foreign_posts(site, monkeypatch):
    _todo_post(site)
    draft = publisher.read_draft("essays", "on-rust-light")
    with pytest.raises(ValueError, match="title"):
        await publisher.save_draft("essays", "on-rust-light", draft["version"], {"en": {"fields": {"title": " "}}})
    publisher._set_draft(publisher._post_files("essays", "on-rust-light"), False)
    with pytest.raises(ValueError, match="live"):
        publisher.read_draft("essays", "on-rust-light")
    private = site / "src/content/posts/essays/private-guide"
    private.mkdir()
    (private / "en.md").write_text('---\ntitle: "Guide"\ndraft: true\n---\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not written by this tool"):
        publisher.read_draft("essays", "private-guide")
