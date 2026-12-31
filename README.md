# Fayda Render API (`fayda-render-api`)

Docker-ready FastAPI service for **FaydaPass** portrait cutout (`/api/remove`) and Telegram Bot PDF-to-ID-Card PNG rendering (`/api/render-card-png`), tuned for Render's Free Tier (512 MB RAM).

## Endpoints
- `GET /health` — Health check (`{"ok": true, ...}`)
- `POST /api/remove` — Multipart `file` -> transparent PNG portrait cutout
- `POST /api/render-card-png` — Multipart `file` (Fayda PDF), optional `template` (`1` or `2`), `mode` (`color` or `bw`), `target_mb` (`4.0`) -> 4 MB HD side-by-side PNG ID card

## Deploy Free on Render.com
1. Upload all files from this ZIP directly to the root of your GitHub repository (`fayda-render-api`).
2. In Render Dashboard -> **New -> Web Service**, connect your GitHub repo.
3. Set **Language** = `Docker`, leave **Root Directory** blank, select **Free ($0/month)**.
4. Add Environment Variables (also defaulted in `Dockerfile`):
   - `REMBG_MODEL` = `u2netp`
   - `ALPHA_MATTING` = `0`
5. Click **Deploy Web Service**. Once **Live**, test `https://your-service.onrender.com/health`.
6. Paste your base URL (`https://your-service.onrender.com`, without `/health` or trailing `/`) into **Fayda Admin Console -> Settings -> Bot Card PNG Render API URL** and save.
