# Fayda Render API (`fayda-render-api` v2.2.9)

Docker-ready FastAPI service for **FaydaPass** portrait cutout (`/api/remove`), JSON-first card extraction (`/api/extract-card-json`), and ID card PNG rendering (`/api/render-card-png` & `/api/render-card-json`), tuned for sub-10s warm renders on Render Free Tier (512 MB RAM).

## What's New in v2.2.9
- Official eFayda A4 PDF extractor (`pdfplumber` with character filter `size >= 3.0 pt`) that strips all `FAYDA_LOCK_V1` 1 pt anti-scraping decoy characters (`Abebe Kebede Tesfaye`, `0000111122223333`, `0911223344`, `Addis Ababa`, `Bole`) and reads exact A4 demographic boxes without `pypdf` CMap crashes
- Direct `/Resources /XObject` image decoding (`/Im1` portrait, `/Im2` QR, `/fzImg0` front mini-card, `/fzImg1` back mini-card) avoiding `SMask` errors and never pasting composite mini-cards as portraits
- Targeted Tesseract OCR (`tesseract-ocr` + `tesseract-ocr-eng` installed in `Dockerfile`) on 3 isolated white-padded crops:
  - `fzImg0` Expiry `(0.115, 0.768, 0.560, 0.804)`
  - `fzImg0` Issue Date `(0.875, 0.175, 0.938, 0.505)` rotated `-90 deg` (CW)
  - `fzImg1` FIN `(0.580, 0.648, 0.925, 0.688)`
- Zero tofu-box ASCII-in-Ethiopic leaks, pre-baked Template #1 & #2 canvases, exact `1024x644` coordinate contract, full `fayda-card-json-v1` schema, and exact 4 MB PNG output

## Endpoints
- `GET /health` -> `"version": "2.2.9"`, `"pdfplumber_enabled": true`, `"tesseract_enabled": true`, `"cached_templates": ["1", "2"]`
- `POST /api/extract-card-json` -> validated `fayda-card-json-v1` JSON
- `POST /api/render-card-png` -> 4 MB HD side-by-side PNG (`X-Render-Ms`, `X-Cutout-Mode`, `X-Card-Json-Missing`)
- `POST /api/render-card-json` -> render PNG directly from validated JSON + optional portrait/QR
- `POST /api/remove` -> transparent PNG portrait cutout
