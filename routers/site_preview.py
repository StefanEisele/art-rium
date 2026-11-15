"""
Serves the site preview built by services/site_publisher/preview.py.

GET /preview/site/…  → the built page, behind the same auth as everything else
(the gate in main.py covers every path that is not under /share/).
Built with POST /api/articles/preview.
"""
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse, Response

from services.site_publisher import preview

router = APIRouter()

# The preview changes with every build and must never come from a cache.
_NO_CACHE = {"Cache-Control": "no-cache"}


def _resolve(root: Path, path: str) -> Path | None:
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        return None
    if target.is_dir():
        target = target / "index.html"
    return target if target.is_file() else None


@router.get("/preview/site", include_in_schema=False)
async def preview_root() -> Response:
    return RedirectResponse(preview.PREFIX, status_code=307)


@router.get("/preview/site/{path:path}", include_in_schema=False)
async def preview_file(path: str) -> Response:
    root = preview.preview_dir().resolve()
    if not root.is_dir():
        return PlainTextResponse(
            "No preview built yet. Use the Preview button in the article tool.", status_code=404
        )
    target = _resolve(root, path)
    if target is None:
        not_found = root / "404.html"
        if not_found.is_file():
            return FileResponse(not_found, status_code=404, media_type="text/html", headers=_NO_CACHE)
        return PlainTextResponse("Not in the preview", status_code=404)
    # The site uses trailing slashes; a folder asked for without one gets them,
    # so relative links inside the page resolve the same as on the live site.
    if target.name == "index.html" and path and not path.endswith("/") and not path.endswith("index.html"):
        return RedirectResponse(f"{preview.PREFIX}{path}/", status_code=307)
    return FileResponse(target, headers=_NO_CACHE)
