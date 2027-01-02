# Fayda Render API (`fayda-render-api` v2.4.8)

Docker-ready FastAPI service for **FaydaPass** portrait cutout (`/api/remove`), JSON-first card extraction (`/api/extract-card-json`), single PNG rendering (`/api/render-card-png`), and single-pass **4-Output Pack rendering with direct Telegram delivery** (`/api/render-card-pack`).

## Endpoints
- `GET /health` -> `"version": "2.3.0"`, `"render_card_pack": true`, `"pdfplumber_enabled": true`, `"tesseract_enabled": true`, `"pack_outputs": ["color_normal", "normal_grayscale", "a4_mirror_color", "a4_mirror_grayscale"]`
- `POST /api/render-card-pack` -> Single-pass extraction + cutout generating all **4 print-ready PNGs**:
  1. **Color Normal** (`color_normal_<Name>.png`, side-by-side `2850x869`)
  2. **Normal Grayscale** (`normal_grayscale_<Name>.png`, side-by-side `2850x869`, portrait grayscale)
  3. **A4 Mirrored Color** (`a4_mirrored_color_<Name>.png`, 300 DPI `2480x3508` PVC heat-transfer sheet)
  4. **Grayscale A4 Mirrored** (`grayscale_a4_mirrored_<Name>.png`, 300 DPI `2480x3508` PVC sheet)
  - Pass `tg_bot_token` + `tg_chat_id` for direct Render-to-Telegram delivery (avoids Edge Function RAM/timeout bottlenecks); omit them to receive a `ZIP_STORED` archive of all 4 PNGs.
- `POST /api/render-card-png` -> Single PNG with `mode=color|grayscale|bw` and `layout=normal|a4_mirrored`
- `POST /api/extract-card-json` -> Validated `fayda-card-json-v1` JSON
- `POST /api/render-card-json` -> Render directly from JSON + optional portrait/QR
- `POST /api/remove` -> Transparent PNG portrait cutout
