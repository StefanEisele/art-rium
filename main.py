import asyncio
import logging
import mimetypes
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from core.auth import (
    AUTH_COOKIE_NAME,
    AUTH_COOKIE_MAX_AGE,
    auth_ok,
    create_session_token,
    verify_api_key,
    verify_session_token,
)
from core.config import settings
from core.startup_sweep import backfill_review_clips, sweep_stuck_jobs
from core.tasks import safe_create_task
from services.ollama.analysis import warm_titler_model
from services.video_api.queue import CloudVideoQueue
from workers.comfy_listener import ComfyListener

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _quiet_exception_handler(loop, context):
    exc = context.get("exception")
    if isinstance(exc, (ConnectionResetError, BrokenPipeError)):
        return
    loop.default_exception_handler(context)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if sys.platform == "win32":
        asyncio.get_running_loop().set_exception_handler(_quiet_exception_handler)

    # Ensure storage dirs exist
    settings.images_dir.mkdir(parents=True, exist_ok=True)
    settings.shop_prep_dir.mkdir(parents=True, exist_ok=True)
    settings.videos_dir.mkdir(parents=True, exist_ok=True)
    settings.improv_dir.mkdir(parents=True, exist_ok=True)
    settings.songs_dir.mkdir(parents=True, exist_ok=True)

    # Mark jobs orphaned by the previous process's death as failed before
    # anything else starts polling/dispatching.
    await sweep_stuck_jobs()

    # Adopt legacy status='review' video jobs into the clip library (one-time
    # per row; no-op once none are left).
    await backfill_review_clips()

    # Start ComfyUI WebSocket listener
    listener = ComfyListener(app.state)
    comfy_task = safe_create_task(listener.run(), name="comfy_listener")
    app.state.comfy_listener = listener

    # No Instagram auto-poster since 2026-11-21: posts are prepared here and
    # published from the phone (routers/instagram.py, handover path).

    # Start the paid cloud-render queue. Its first act is to reconcile: MiniMax
    # tasks outlive this process, so anything still in flight is adopted and
    # any reservation whose submit never landed is released. Skipping that
    # would leak budget on every restart.
    cloud_queue = CloudVideoQueue()
    cloud_task = safe_create_task(cloud_queue.run(), name="cloud_video_queue")
    app.state.cloud_queue = cloud_queue

    # Warm the titler VLM in the background — cold load is ~2.5 min, which
    # exceeds the Cloudflare tunnel's ~100s upstream timeout for the first
    # frontend request. Fire-and-forget; never blocks server startup.
    warm_task = safe_create_task(warm_titler_model(), name="titler_warmup")
    logger.info("Titler warm-up scheduled in background")

    yield

    cloud_queue.stop()
    comfy_task.cancel()
    warm_task.cancel()
    cloud_task.cancel()
    for t in (comfy_task, warm_task, cloud_task):
        try:
            await t
        except asyncio.CancelledError:
            pass


# Windows' registry does not know .woff2, so the fonts in /shared/fonts would go out as text/plain.
mimetypes.add_type("font/woff2", ".woff2")

app = FastAPI(title="art-rium", lifespan=lifespan)


@app.middleware("http")
async def no_cache_html(request, call_next):
    response = await call_next(request)
    # HTML is always dynamic-ish (per-tool markup changes with every deploy).
    # /shared/* (shared.css/shared.js) is the cross-cutting contract every
    # page's markup now depends on — without an explicit header here, both
    # the browser's heuristic cache AND Cloudflare's default edge cache for
    # static extensions serve a stale copy for hours after a deploy, causing
    # new HTML to pair with old CSS/JS and silently breaking layout.
    is_html = response.headers.get("content-type", "").startswith("text/html")
    is_fonts = request.url.path.startswith("/shared/fonts/")
    is_shared = request.url.path.startswith("/shared/") and not is_fonts
    if is_fonts and response.status_code == 200:
        # Font files never change under the same name: cache them for good.
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    if is_html or is_shared:
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# Always-public path prefixes — Meta needs /share/* to fetch media, and the
# login stub is itself public so users can submit their API key.
_PUBLIC_PREFIXES = ("/share/",)

_LOGIN_HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>art-rium</title>
<style>
  html,body{height:100%;margin:0}
  body{font-family:'Iowan Old Style',Georgia,serif;background:#111518;color:#ebe6dd;display:flex;align-items:center;justify-content:center;padding:24px;box-sizing:border-box;-webkit-font-smoothing:antialiased}
  .card{max-width:340px;width:100%;background:#161b1f;border:1px solid #262e34;border-radius:8px;padding:28px 24px}
  h1{margin:0 0 4px;font-size:34px;font-weight:300;font-style:italic;line-height:1}
  p{margin:0 0 20px;color:#929ba0;font-size:15px}
  label,input,button,.err{font-family:ui-monospace,'SF Mono',Menlo,Consolas,monospace}
  label{display:block;font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:#929ba0;margin-bottom:6px}
  input{width:100%;box-sizing:border-box;padding:10px 12px;border-radius:6px;border:1px solid #34414b;background:#1c2227;color:#ebe6dd;font-size:14px}
  input:focus{outline:none;border-color:#d07447}
  button{width:100%;margin-top:14px;padding:11px;border:none;border-radius:999px;background:#d07447;color:#111518;font-size:14px;font-weight:500;cursor:pointer}
  .err{color:#d0614a;font-size:13px;margin-top:12px;text-align:center}
  button{background:rgba(208,116,71,.05);color:#d07447;border:1px solid #d07447;border-radius:6px}
  @media (prefers-color-scheme:light){
    body{background:#e6e1d8;color:#16191c}
    .card{background:#f1ede6;border-color:#d3ccc0}
    p,label{color:#5d6266}
    input{background:#f7f4ef;border-color:#bdb4a6;color:#16191c}
    input:focus{border-color:#9a4524}
    button{background:rgba(154,69,36,.04);color:#9a4524;border-color:#9a4524}
    .err{color:#b0402b}
  }
</style>
</head><body>
<form class="card" method="get" action="/" onsubmit="try{localStorage.setItem('z_apikey',document.getElementById('k').value)}catch(e){}">
  <h1>art-rium</h1>
  <p>Enter your API key to continue.</p>
  <label>API Key</label>
  <input id="k" name="api_key" type="password" autofocus required autocomplete="off" autocorrect="off" spellcheck="false">
  <button type="submit">Unlock</button>
  __ERROR__
</form>
</body></html>"""


def _login_response(error: bool) -> HTMLResponse:
    body = _LOGIN_HTML.replace(
        "__ERROR__",
        '<div class="err">Invalid key — try again.</div>' if error else "",
    )
    return HTMLResponse(body, status_code=401 if error else 200)


@app.middleware("http")
async def gate_frontend(request: Request, call_next):
    """
    Block every static frontend / API request until the user has supplied the
    API key (via header, ?api_key=, or persisted cookie). /share/* stays open
    so Meta can fetch image/reel URLs.
    """
    path = request.url.path
    if any(path.startswith(p) for p in _PUBLIC_PREFIXES):
        return await call_next(request)

    if auth_ok(request):
        # Fresh GET with ?api_key= on a page load → set cookie + bounce to a
        # clean URL so the key doesn't linger in browser history. Skips the
        # wasted static-file lookup for the dirty URL.
        if (
            request.method == "GET"
            and request.query_params.get("api_key")
            and "text/html" in request.headers.get("accept", "")
        ):
            clean_qs = "&".join(
                f"{k}={v}" for k, v in request.query_params.multi_items() if k != "api_key"
            )
            target = path + (f"?{clean_qs}" if clean_qs else "")
            redirect = RedirectResponse(target, status_code=303)
            redirect.set_cookie(
                AUTH_COOKIE_NAME,
                create_session_token(),
                max_age=AUTH_COOKIE_MAX_AGE,
                httponly=True,
                secure=request.url.scheme == "https",
                samesite="lax",
            )
            return redirect

        response = await call_next(request)
        # Promote a freshly-supplied header key to a session cookie too (handy
        # when an external tool calls the API with X-API-Key from a browser
        # context). Skip if a valid session already exists, so we don't churn
        # a fresh token (and reset its max-age) on every single request.
        header_key = request.headers.get("X-API-Key")
        if verify_api_key(header_key) and not verify_session_token(
            request.cookies.get(AUTH_COOKIE_NAME)
        ):
            response.set_cookie(
                AUTH_COOKIE_NAME,
                create_session_token(),
                max_age=AUTH_COOKIE_MAX_AGE,
                httponly=True,
                secure=request.url.scheme == "https",
                samesite="lax",
            )
        return response

    accepts_html = "text/html" in request.headers.get("accept", "")
    if request.method == "GET" and accepts_html:
        # A query-param key was supplied but didn't match → show "invalid" hint.
        return _login_response(error=request.query_params.get("api_key") is not None)
    return JSONResponse({"detail": "Auth required"}, status_code=401)


# ── Routers ──────────────────────────────────────────────────────────────────
from routers import cut, embeddings, forms, generate, images, iterate, series, titler, instagram, vace, video, video_api, articles, site_preview, system, improv, music, kachel  # noqa: E402  (after app is created)

app.include_router(generate.router)
app.include_router(images.router)
app.include_router(series.router)
app.include_router(iterate.router)
app.include_router(titler.router)
app.include_router(instagram.router)
app.include_router(video.router)
app.include_router(video_api.router)
app.include_router(cut.router)
app.include_router(vace.router)
app.include_router(forms.router)
app.include_router(embeddings.router)
app.include_router(articles.router)
app.include_router(site_preview.router)  # before the "/" static mount below
app.include_router(system.router)
app.include_router(improv.router)
app.include_router(music.router)
app.include_router(kachel.router)

# ── Static frontends ──────────────────────────────────────────────────────────
# Mount order matters: /shared and /tools/* must precede the / catch-all.
_frontends_dir = Path(__file__).parent / "frontends"

_shared = _frontends_dir / "shared"
if _shared.exists():
    app.mount("/shared", StaticFiles(directory=str(_shared)), name="shared")

_TOOL_NAMES = ("z-image", "iterate", "gallery", "instagram", "video", "video-api", "vace", "forms", "embeddings", "articles", "improv", "music")
for _tool in _TOOL_NAMES:
    _dir = _frontends_dir / "tools" / _tool
    if _dir.exists():
        app.mount(f"/tools/{_tool}", StaticFiles(directory=str(_dir), html=True), name=_tool)

_dashboard = _frontends_dir / "dashboard"
if _dashboard.exists():
    app.mount("/", StaticFiles(directory=str(_dashboard), html=True), name="dashboard")

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cert_dir = Path(__file__).parent / "certs"
    ssl_key = cert_dir / "key.pem"
    ssl_cert = cert_dir / "cert.pem"
    use_ssl = ssl_key.exists() and ssl_cert.exists() and "--http" not in sys.argv

    logger.info(f"Starting {'HTTPS' if use_ssl else 'HTTP'} on port {settings.port}")

    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        # Keep request.client the real TCP peer. With proxy headers on, uvicorn
        # swaps a loopback peer for X-Forwarded-For (tailscale serve sends the
        # tailnet IP there), and core/auth.py could no longer tell that the
        # Tailscale identity header came from the local serve proxy.
        proxy_headers=False,
        ssl_keyfile=str(ssl_key) if use_ssl else None,
        ssl_certfile=str(ssl_cert) if use_ssl else None,
        log_level="info",
    )
