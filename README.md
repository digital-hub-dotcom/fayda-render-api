# Fayda Render API (`fayda-render-api` v2.2.4)

Docker-ready FastAPI service for **FaydaPass** portrait cutout (`/api/remove`) and Telegram Bot PDF-to-ID-Card PNG rendering (`/api/render-card-png`), optimized for fast sub-10s warm responses on Render Free Tier (512 MB RAM).

## Endpoints
- `GET /health` (and `GET /`) — Health check (`"version": "2.2.4"`, `"cached_templates": ["1","2"]`, `"scipy_fast_cutout": true`)
- `POST /api/remove` — Multipart `file` -> transparent PNG portrait cutout (`X-Cutout-Mode`)
- `POST /api/render-card-png` — Multipart `file` (Fayda PDF), optional `template` (`1` or `2`), `mode` (`color` or `bw`), `target_mb` (`4.0`) -> exact 4 MB HD side-by-side PNG (`X-Render-Ms`, `X-Cutout-Ms`, `X-Cutout-Mode`)

## What's New in v2.2.4
- Pre-baked Template #1 and #2 static canvases at startup (front RGBA + back RGB) so requests just call `.copy()` instead of disk loads, Lanczos resizes, and logo tinting
- Vectorized studio/white cutout using `scipy.ndimage.binary_propagation` (~7 ms desktop vs ~385 ms pure-Python stack floodfill), with an in-place NumPy fallback (~40 ms)
- Pre-imported `pypdf.PdfReader`, `BackgroundTasks` post-response `gc.collect()`, `_render_lock.acquire(timeout=4)`, and `--timeout-keep-alive 15`
- Keeps `u2netp` build pre-cache, `S = 1.35` (`2850x869`), `compress_level=1`, exact 4,194,304-byte PNG padding, Template #2 tinting (`#8E9F6E` / `#8A8649` / `#0F5F6B` / brighter white star), and `27.5`-scale back-card address text

## Deploy on Render.com
1. Upload all 12 files directly to the root of your `fayda-render-api` GitHub repo.
2. Confirm `https://fayda-render-api.onrender.com/health` returns `"ok": true` and `"version": "2.2.4"`.
3. Ping `/health` every 5-10 minutes (e.g. UptimeRobot) so the container stays warm inside the bot's 10s render ceiling.
