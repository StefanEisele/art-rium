from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers import site_preview as preview_router
from services.site_publisher import preview


def test_rewrite_prefixes_root_links_only():
    html = (
        '<a href="/works/x/">x</a> <a href="/">home</a> <a href="https://a.b/c">ext</a> '
        '<a href="//cdn.x/y">cdn</a> <a href="#main">skip</a> '
        '<img src="/preview/site/_astro/a.webp" srcset="/preview/site/_astro/a.webp 360w, /preview/site/_astro/b.webp 560w"> '
        '<video src="/media/w/a.mp4"></video> <a data-peek="/_astro/p.webp" href="/de/werke/x/">de</a>'
    )
    out = preview.rewrite_html(html)
    assert 'href="/preview/site/works/x/"' in out
    assert 'href="/preview/site/"' in out
    assert 'href="https://a.b/c"' in out
    assert 'href="//cdn.x/y"' in out
    assert 'href="#main"' in out
    assert 'src="/preview/site/_astro/a.webp"' in out
    assert "/preview/site/preview/site/" not in out
    assert 'src="/preview/site/media/w/a.mp4"' in out
    assert 'data-peek="/preview/site/_astro/p.webp"' in out
    assert 'href="/preview/site/de/werke/x/"' in out


def test_rewrite_srcset_entries():
    out = preview.rewrite_html('<img srcset="/a.webp 1x, /preview/site/b.webp 2x, https://x/c.webp 3x">')
    assert 'srcset="/preview/site/a.webp 1x, /preview/site/b.webp 2x, https://x/c.webp 3x"' in out


def _client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setattr(preview, "preview_dir", lambda: tmp_path)
    app = FastAPI()
    app.include_router(preview_router.router)
    return TestClient(app)


def test_serves_pages_and_redirects_to_trailing_slash(tmp_path, monkeypatch):
    (tmp_path / "works" / "x").mkdir(parents=True)
    (tmp_path / "works" / "x" / "index.html").write_text("<p>work</p>", encoding="utf-8")
    (tmp_path / "index.html").write_text("<p>home</p>", encoding="utf-8")
    (tmp_path / "404.html").write_text("<p>missing</p>", encoding="utf-8")
    client = _client(tmp_path, monkeypatch)

    assert client.get("/preview/site/").text == "<p>home</p>"
    assert client.get("/preview/site/works/x/").text == "<p>work</p>"
    redirect = client.get("/preview/site/works/x", follow_redirects=False)
    assert redirect.status_code == 307 and redirect.headers["location"] == "/preview/site/works/x/"
    missing = client.get("/preview/site/works/nope/")
    assert missing.status_code == 404 and missing.text == "<p>missing</p>"


def test_does_not_leave_the_preview_folder(tmp_path, monkeypatch):
    root = tmp_path / "site_preview"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("no", encoding="utf-8")
    client = _client(root, monkeypatch)
    assert client.get("/preview/site/..%2Fsecret.txt").status_code == 404
