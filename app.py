"""
Fayda Render API — FastAPI backend for:
  1) Portrait background removal:  POST /api/remove           (multipart field: "file")
  2) Bot & Web PDF -> ID Card PNG: POST /api/render-card-png  (multipart field: "file", template, mode, target_mb)
  3) Health check:                 GET  /health  &  GET /

Optimized for Render Free Tier (512 MB RAM) using u2netp by default with automatic memory cleanup
and graceful near-white portrait cutout fallback.
"""
import datetime
import gc
import hashlib
import hmac
import io
import json
import os
import re
import shutil
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

try:
    from scipy.ndimage import binary_propagation as _scipy_bin_prop
except Exception:
    _scipy_bin_prop = None

try:
    from pypdf import PdfReader as _PdfReader
except Exception:
    _PdfReader = None

try:
    import pdfplumber as _pdfplumber
except Exception:
    _pdfplumber = None

MODEL_NAME = os.getenv("REMBG_MODEL", "u2netp").strip() or "u2netp"
ALPHA_MATTING = os.getenv("ALPHA_MATTING", "0").strip() == "1"
POST_PROCESS_MASK = os.getenv("POST_PROCESS_MASK", "0").strip() == "1"
FORCE_REMBG = os.getenv("FORCE_REMBG", "0").strip() == "1"
HERE = Path(__file__).resolve().parent

app = FastAPI(title="Fayda Render API", version="2.4.9")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_session = None
_render_lock = threading.Lock()
_base_canvas_cache: Dict[str, Tuple[Image.Image, Image.Image]] = {}
CARD_SCALE = 1.44  # Exact 1.600 Mini App ratio (1440x900, gap 101 -> matches 2400x1500, gap 168)
_font_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
_discovered_fonts: Optional[Dict[str, Optional[str]]] = None

# ---------------------------------------------------------------------------
# Code 128B pure-Python encoder (ISO/IEC 15417) — zero external dependencies
# ---------------------------------------------------------------------------
_CODE128_PATTERNS = [
    "212222","222122","222221","121223","121322","131222","122213","122312","132212","221213",
    "221312","231212","112232","122132","122231","113222","123122","123221","223211","221132",
    "221231","213212","223112","312131","311222","321122","321221","312212","322112","322211",
    "212123","212321","232121","111323","131123","131321","112313","132113","132311","211313",
    "231113","231311","112133","112331","132131","113123","113321","133121","313121","211331",
    "231131","213113","213311","213131","311123","311321","331121","312113","312311","332111",
    "314111","221411","431111","111224","111422","121124","121421","141122","141221","112214",
    "112412","122114","122411","142112","142211","241211","221114","413111","241112","134111",
    "111242","121142","121241","114212","124112","124211","411212","421112","421211","212141",
    "214121","412121","111143","111341","131141","114113","114311","411113","411311","113141",
    "114131","311141","411131","211412","211214","211232","2331112",
]


def draw_code128b(draw: ImageDraw.ImageDraw, text: str, x: int, y: int, w: int, h: int, fill=(11, 15, 20, 255)) -> None:
    clean = "".join(ch for ch in str(text or "") if 32 <= ord(ch) <= 126)
    if not clean:
        return
    codes = [104]  # Start B
    checksum = 104
    for idx, ch in enumerate(clean, start=1):
        val = ord(ch) - 32
        codes.append(val)
        checksum += idx * val
    codes.append(checksum % 103)
    codes.append(106)  # Stop

    modules: List[int] = []
    for c in codes:
        pat = _CODE128_PATTERNS[c]
        for i, dch in enumerate(pat):
            modules.extend([1 if i % 2 == 0 else 0] * int(dch))

    total = len(modules)
    if total <= 0:
        return
    scale = w / float(total)
    i = 0
    while i < total:
        if modules[i] == 1:
            j = i
            while j < total and modules[j] == 1:
                j += 1
            x0 = int(round(x + i * scale))
            x1 = max(x0 + 1, int(round(x + j * scale)))
            draw.rectangle([x0, y, x1 - 1, y + h], fill=fill)
            i = j
        else:
            i += 1


# ---------------------------------------------------------------------------
# Font discovery (Ethiopic + Latin Bold/Regular)
# ---------------------------------------------------------------------------
def _discover_fonts() -> Dict[str, Optional[str]]:
    global _discovered_fonts
    if _discovered_fonts is not None:
        return _discovered_fonts

    found: Dict[str, Optional[str]] = {
        "am_bold": None,
        "am_reg": None,
        "lat_bold": None,
        "lat_reg": None,
    }
    search_dirs = [HERE / "fonts", Path("/usr/share/fonts"), Path("/usr/local/share/fonts")]
    all_ttfs: List[Path] = []
    for d in search_dirs:
        if d.exists():
            all_ttfs.extend(d.rglob("*.ttf"))
            all_ttfs.extend(d.rglob("*.otf"))

    def pick(patterns: List[str]) -> Optional[str]:
        for pat in patterns:
            for p in all_ttfs:
                if pat in p.name.lower():
                    return str(p)
        return None

    found["am_bold"] = pick(["notosansethiopic-bold", "abyssinica", "notosansethiopic-semibold", "notosansethiopic-regular", "notoserifethiopic-bold", "ethiopic"])
    found["am_reg"] = pick(["notosansethiopic-regular", "notosansethiopic-medium", "notosansethiopic-bold", "abyssinica", "ethiopic"])
    found["lat_bold"] = pick(["notosans-bold", "dejavusans-bold", "liberationsans-bold", "arialbd", "freesansbold"])
    found["lat_reg"] = pick(["notosans-regular", "dejavusans.ttf", "liberationsans-regular", "arial.ttf", "freesans.ttf"])
    _discovered_fonts = found
    return found


def _get_font(size: int, bold: bool = False, ethiopic: bool = False) -> ImageFont.FreeTypeFont:
    sz = max(8, int(round(size)))
    fonts = _discover_fonts()
    if ethiopic:
        path = fonts["am_bold"] if bold else fonts["am_reg"]
        if not path:
            path = fonts["lat_bold"] if bold else fonts["lat_reg"]
    else:
        path = fonts["lat_bold"] if bold else fonts["lat_reg"]
        if not path:
            path = fonts["am_bold"] if bold else fonts["am_reg"]

    if path and os.path.exists(path):
        key = (path, sz)
        if key not in _font_cache:
            try:
                _font_cache[key] = ImageFont.truetype(path, sz)
            except Exception:
                return ImageFont.load_default()
        return _font_cache[key]
    return ImageFont.load_default()


def _has_ethiopic(text: str) -> bool:
    return any("\u1200" <= ch <= "\u137f" or "\u1380" <= ch <= "\u139f" or "\u2d80" <= ch <= "\u2ddf" for ch in text)


def _is_ethiopic_char(ch: str) -> bool:
    return (
        ("\u1200" <= ch <= "\u137f")
        or ("\u1380" <= ch <= "\u139f")
        or ("\u2d80" <= ch <= "\u2ddf")
        or ("\uab00" <= ch <= "\uab2f")
    )


def _split_script_runs(text: str) -> List[Tuple[str, bool]]:
    """Split mixed Amharic | English strings so ONLY Ethiopic characters use NotoSansEthiopic;
    all ASCII letters, digits, and punctuation (| : / ( ) - . ,) ALWAYS use the Latin font (prevents tofu boxes)."""
    runs: List[Tuple[str, bool]] = []
    cur = ""
    cur_eth: Optional[bool] = None
    for ch in text:
        if _is_ethiopic_char(ch):
            is_eth = True
        elif ch == " " and cur_eth is not None:
            is_eth = cur_eth
        else:
            is_eth = False
        if cur_eth is None:
            cur_eth = is_eth
            cur = ch
        elif is_eth == cur_eth:
            cur += ch
        else:
            runs.append((cur, cur_eth))
            cur = ch
            cur_eth = is_eth
    if cur:
        runs.append((cur, bool(cur_eth)))
    return runs


def _measure_mixed(draw: ImageDraw.ImageDraw, text: str, size: int, bold: bool = True) -> float:
    total = 0.0
    for seg, is_eth in _split_script_runs(text):
        fnt = _get_font(size, bold=bold, ethiopic=is_eth)
        total += draw.textlength(seg, font=fnt)
    return total


def draw_text_fit(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: float,
    y: float,
    size: float,
    fill: Tuple[int, int, int, int],
    bold: bool = True,
    align: str = "left",
    max_w: Optional[float] = None,
) -> None:
    s = str(text or "").strip()
    if not s:
        return
    sz = int(round(size))
    if max_w and max_w > 0:
        cur_w = _measure_mixed(draw, s, sz, bold=bold)
        while cur_w > max_w and sz > 10:
            sz -= 1
            cur_w = _measure_mixed(draw, s, sz, bold=bold)
    else:
        cur_w = _measure_mixed(draw, s, sz, bold=bold)

    cx = x
    if align == "center":
        cx = x - cur_w / 2.0
    elif align == "right":
        cx = x - cur_w

    for seg, is_eth in _split_script_runs(s):
        fnt = _get_font(sz, bold=bold, ethiopic=is_eth)
        draw.text((cx, y), seg, fill=fill, font=fnt, anchor="ls")
        cx += draw.textlength(seg, font=fnt)


def _card_geom():
    """Exact Mini App app.js coordinate & font scaling on 1000x624 logical space (aspect 1.600):
    CW = 1000 * S, CH = 625 * S, GAP = 70 * S (scales 2400x1500, GAP=168 cleanly).
    sx(x) = (x / 1000) * CW, sy(y) = (y / 624) * CH, fs(sz) = (sz * 1.12) * (CW / 1000)."""
    cw = int(round(1000 * CARD_SCALE))
    ch = int(round(625 * CARD_SCALE))
    gap = int(round(70 * CARD_SCALE))
    sx = lambda v: (float(v) / 1000.0) * cw
    sy = lambda v: (float(v) / 624.0) * ch
    fs = lambda sz: (float(sz) * 1.12) * (cw / 1000.0)
    return cw, ch, gap, sx, sy, fs


def _parse_hex_rgb(hex_str: str, fallback: Tuple[int, int, int]) -> Tuple[int, int, int]:
    s = str(hex_str or "").strip().lstrip("#").lower()
    if s == "8e9f6e":
        s = "787b2e"
    elif s == "b45e2a":
        s = "b87044"
    if len(s) == 6 and re.match(r"^[0-9a-f]{6}$", s):
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    return fallback


_fayda_wordmark_cache: Dict[Tuple[int, int, int, int, int], Image.Image] = {}


def _get_tinted_fayda_wordmark(rgb: Tuple[int, int, int], w: int, h: int) -> Optional[Image.Image]:
    """Recolor the Fayda Amharic wordmark ("ፋይዳ") to the exact selected Field Label Color (#b87044 / #787b2e),
    preserving its crisp anti-aliased alpha channel."""
    key = (int(rgb[0]), int(rgb[1]), int(rgb[2]), int(w), int(h))
    hit = _fayda_wordmark_cache.get(key)
    if hit is not None:
        return hit
    raw_im = _load_asset("fayda_wordmark.png")
    if raw_im is None:
        return None
    resized = raw_im.convert("RGBA").resize((max(1, int(w)), max(1, int(h))), Image.Resampling.LANCZOS)
    _, _, _, alpha_ch = resized.split()
    solid = Image.new("RGBA", resized.size, (key[0], key[1], key[2], 255))
    solid.putalpha(alpha_ch)
    if len(_fayda_wordmark_cache) > 12:
        _fayda_wordmark_cache.clear()
    _fayda_wordmark_cache[key] = solid
    return solid


def _draw_justified_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    x_left: float,
    y_base: float,
    target_w: float,
    size: float,
    fill: Tuple[int, int, int, int],
    bold: bool = True,
) -> None:
    """Exact parity with app.js FAN digit justification across barW at sy(493)."""
    s = str(text or "").strip()
    if not s:
        return
    sz = max(10, int(round(size)))
    fnt = _get_font(sz, bold=bold, ethiopic=False)
    chars = list(s)
    widths = [draw.textlength(ch, font=fnt) for ch in chars]
    total_w = sum(widths)
    if len(chars) > 1 and total_w < target_w:
        gap_sp = (target_w - total_w) / float(len(chars) - 1)
        cur_x = x_left
        for ch, cw_ch in zip(chars, widths):
            draw.text((cur_x, y_base), ch, fill=fill, font=fnt, anchor="ls")
            cur_x += cw_ch + gap_sp
    else:
        draw_text_fit(draw, s, x_left + target_w / 2.0, y_base, size, fill, bold=bold, align="center", max_w=target_w)


def _draw_vertical_issue_strip(
    front: Image.Image,
    iss_am_lbl: str,
    iss_eth_val: str,
    iss_en_lbl: str,
    iss_gc_val: str,
    lc_rgba: Tuple[int, int, int, int],
    ink_rgba: Tuple[int, int, int, int],
    sx,
    sy,
    fs,
) -> None:
    """Exact parity with Mini App app.js:
    cf.translate(sx(39), sy(582)); cf.rotate(-Math.PI/2); cf.font = F(18, '800');
    'የተሰጠበት ቀን:' at 0, eth at sx(126), 'Date of issue:' at sx(280), gc at sx(426).
    Uses strip_w = sy(560) so paste_y >= 0 always and text sits cleanly at x_norm=24..39, y_norm=42..582."""
    if not iss_eth_val and not iss_gc_val:
        return
    strip_w = max(10, int(round(sy(560))))
    strip_h = max(10, int(round(sx(56))))
    base_y = int(round(sx(39)))
    v_strip = Image.new("RGBA", (strip_w, strip_h), (0, 0, 0, 0))
    dv = ImageDraw.Draw(v_strip)
    f_sz = fs(18)
    draw_text_fit(dv, iss_am_lbl, 0.0, base_y, f_sz, lc_rgba, bold=True)
    draw_text_fit(dv, iss_eth_val, sx(126), base_y, f_sz, ink_rgba, bold=True)
    draw_text_fit(dv, iss_en_lbl, sx(280), base_y, f_sz, lc_rgba, bold=True)
    draw_text_fit(dv, iss_gc_val, sx(426), base_y, f_sz, ink_rgba, bold=True)
    v_rot = v_strip.rotate(90, expand=True)
    # Local (lx, base_y) maps to rotated (base_y, strip_w - 1 - lx).
    # paste_x = 0 -> baseline lands at exact sx(39); paste_y = sy(582) - (strip_w - 1) > 0 always!
    paste_x = max(0, int(round(sx(39))) - base_y)
    paste_y = max(0, int(round(sy(582))) - (strip_w - 1))
    front.alpha_composite(v_rot, (paste_x, paste_y))


def _draw_text_canvas_maxw(
    dst_img: Image.Image,
    text: str,
    x: float,
    y: float,
    size: float,
    fill: Tuple[int, int, int],
    max_w: float,
    bold: bool = True,
) -> None:
    """Exact HTML5 Canvas ctx.fillText(text, x, y, maxW) behavior:
    keeps full vertical font height (`size`) and horizontally compresses ONLY width when natural width > max_w."""
    s = str(text or "").strip()
    if not s:
        return
    sz = max(10, int(round(size)))
    tmp_d = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    nat_w = _measure_mixed(tmp_d, s, sz, bold=bold)
    if nat_w <= 1.0:
        return
    pad_x = 4
    base_y = int(round(sz * 1.15))
    strip_h = max(sz + 8, int(round(sz * 1.65)))
    strip_w = max(8, int(round(nat_w)) + pad_x * 2)
    rgba_fill = (fill[0], fill[1], fill[2], 255)
    strip = Image.new("RGBA", (strip_w, strip_h), (0, 0, 0, 0))
    ds = ImageDraw.Draw(strip)
    cx = float(pad_x)
    for seg, is_eth in _split_script_runs(s):
        fnt = _get_font(sz, bold=bold, ethiopic=is_eth)
        ds.text((cx, base_y), seg, fill=rgba_fill, font=fnt, anchor="ls")
        cx += ds.textlength(seg, font=fnt)

    # Crop exact drawn horizontal ink span then scale width to max_w only if wider
    if nat_w > max_w and max_w > 10:
        target_w = max(8, int(round(max_w)))
        inner = strip.crop((pad_x, 0, min(strip_w, pad_x + int(round(nat_w)) + 2), strip_h))
        inner = inner.resize((target_w, strip_h), Image.Resampling.LANCZOS)
        paste_x = int(round(x))
    else:
        inner = strip
        paste_x = int(round(x)) - pad_x

    paste_y = int(round(y)) - base_y
    if dst_img.mode == "RGBA":
        dst_img.alpha_composite(inner, (max(0, paste_x), max(0, paste_y)))
    else:
        dst_img.paste(inner, (max(0, paste_x), max(0, paste_y)), inner)


def _wrap_addr_word_or_char(draw: ImageDraw.ImageDraw, text: str, sz_px: int, max_w: float) -> List[str]:
    t = str(text or "").strip()
    if not t:
        return []
    if _measure_mixed(draw, t, sz_px, bold=True) <= max_w:
        return [t]
    words = t.split()
    out: List[str] = []
    cur = ""
    for wd in words:
        cand = f"{cur} {wd}" if cur else wd
        if _measure_mixed(draw, cand, sz_px, bold=True) <= max_w:
            cur = cand
        else:
            if cur:
                out.append(cur)
            if _measure_mixed(draw, wd, sz_px, bold=True) <= max_w:
                cur = wd
            else:
                part = ""
                for ch in wd:
                    p_cand = part + ch
                    if part and _measure_mixed(draw, p_cand, sz_px, bold=True) > max_w:
                        out.append(part)
                        part = ch
                    else:
                        part = p_cand
                cur = part
    if cur:
        out.append(cur)
    return out


def _wrap_addr_hyphen_or_word(draw: ImageDraw.ImageDraw, raw_text: str, sz_px: int, max_w: float) -> List[str]:
    """Exact parity with app.js wrapAfterHyphenOrWord()."""
    t = re.sub(r"[!:;~^*]+$", "", str(raw_text or "")).strip()
    t = re.sub(r"\s+", " ", t)
    if not t:
        return []
    if _measure_mixed(draw, t, sz_px, bold=True) <= max_w:
        return [t]
    if not re.search(r"[-–—]", t):
        return _wrap_addr_word_or_char(draw, t, sz_px, max_w)
    segs: List[Tuple[str, str]] = []
    buf = ""
    i = 0
    n = len(t)
    while i < n:
        ch = t[i]
        buf += ch
        if ch in ("-", "–", "—"):
            trail = ""
            while i + 1 < n and t[i + 1].isspace():
                i += 1
                trail += t[i]
            segs.append((buf.strip(), trail))
            buf = ""
        i += 1
    if buf.strip():
        segs.append((buf.strip(), ""))
    if len(segs) <= 1:
        return _wrap_addr_word_or_char(draw, t, sz_px, max_w)
    lines: List[str] = []
    cur = ""
    prev_join = ""
    for seg_txt, seg_join in segs:
        cand = f"{cur}{prev_join}{seg_txt}" if cur else seg_txt
        if cur and _measure_mixed(draw, cand, sz_px, bold=True) <= max_w:
            cur = cand
            prev_join = seg_join
        else:
            if cur:
                lines.extend(_wrap_addr_word_or_char(draw, cur, sz_px, max_w))
            cur = seg_txt
            prev_join = seg_join
    if cur:
        lines.extend(_wrap_addr_word_or_char(draw, cur, sz_px, max_w))
    return lines


def _draw_back_address_block(
    db: ImageDraw.ImageDraw,
    fields: Dict[str, str],
    ink_rgb: Tuple[int, int, int],
    sx,
    sy,
) -> None:
    """Exact parity with app.js buildAddrLayout(): starts at y=256, sy(fontSz),
    maxAddrW=sx(384), MAX_ADDR_Y=492, Tier 1 (27.5/27.5/29/44) -> Tier 2 (27.5/24.5/26/36) -> shrink."""
    addr_pairs = [
        (fields.get("region_am", ""), fields.get("region", "")),
        (fields.get("zone_am", ""), fields.get("zone", "")),
        (fields.get("woreda_am", ""), fields.get("woreda", "")),
    ]
    max_addr_w = sx(384)

    def _build_layout(font_sz: float, wrap_step: float, am_en_step: float, pair_gap: float):
        sz_px = max(10, int(round(sy(font_sz))))
        items: List[Tuple[str, float]] = []
        cur_y = 256.0
        last_y = 256.0
        for idx, (am_v, en_v) in enumerate(addr_pairs):
            am_lines = _wrap_addr_hyphen_or_word(db, am_v, sz_px, max_addr_w) if am_v else []
            en_lines = _wrap_addr_hyphen_or_word(db, en_v, sz_px, max_addr_w) if en_v else []
            if am_lines:
                for li, ln in enumerate(am_lines):
                    items.append((ln, cur_y))
                    last_y = cur_y
                    cur_y += wrap_step if li < len(am_lines) - 1 else am_en_step
            if en_lines:
                for li, ln in enumerate(en_lines):
                    items.append((ln, cur_y))
                    last_y = cur_y
                    if li < len(en_lines) - 1:
                        cur_y += wrap_step
                    else:
                        cur_y += pair_gap if idx < 2 else 34.0
            elif am_lines:
                cur_y += (pair_gap - am_en_step) if idx < 2 else 0.0
        return items, last_y, font_sz

    layout_items, last_y, chosen_sz = _build_layout(27.5, 27.5, 29.0, 44.0)
    if last_y > 492.0:
        layout_items, last_y, chosen_sz = _build_layout(27.5, 24.5, 26.0, 36.0)
    if last_y > 492.0:
        for fsz in (25.5, 24.0, 22.5, 21.0, 19.5, 18.5):
            layout_items, last_y, chosen_sz = _build_layout(fsz, fsz * 0.96, fsz * 1.04, fsz * 1.38)
            if last_y <= 492.0:
                break

    for txt_ln, y_u in layout_items:
        draw_text_fit(db, txt_ln, sx(55), sy(y_u), sy(chosen_sz), ink_rgb, bold=True, max_w=max_addr_w)


def _enhance_and_trim_portrait(src: Image.Image, bw: bool = False) -> Image.Image:
    """Exact parity with app.js drawPortrait(): adaptive brightness/contrast/saturation + bottom blank-row trim."""
    im = src.convert("RGBA")
    arr = np.asarray(im, dtype=np.uint8)
    h, w, _ = arr.shape
    if h > 36 and w > 16:
        max_scan = min(40, int(round(h * 0.12)))
        cut_rows = 0
        for r in range(h - 1, h - 1 - max_scan, -1):
            row = arr[r]
            a_mask = row[:, 3] >= 18
            opq = int(a_mask.sum())
            if (opq / float(w)) < 0.04:
                cut_rows += 1
                continue
            rgb_opq = row[a_mask, :3]
            is_white = (rgb_opq[:, 0] > 224) & (rgb_opq[:, 1] > 224) & (rgb_opq[:, 2] > 224) & ((rgb_opq.max(axis=1) - rgb_opq.min(axis=1)) < 22)
            if (float(is_white.sum()) / float(opq)) >= 0.92:
                cut_rows += 1
            else:
                break
        if cut_rows > 0 and (h - cut_rows) > 32:
            im = im.crop((0, 0, w, h - cut_rows))
            arr = np.asarray(im, dtype=np.uint8)

    alpha_ch = im.split()[-1]
    a_mask_all = arr[:, :, 3] >= 20
    if a_mask_all.any():
        rgb_vis = arr[a_mask_all, :3].astype(np.float32)
        avg_lum = float((0.299 * rgb_vis[:, 0] + 0.587 * rgb_vis[:, 1] + 0.114 * rgb_vis[:, 2]).mean())
    else:
        avg_lum = 140.0
    low_boost = 1.28 if avg_lum < 95.0 else (1.19 if avg_lum < 125.0 else 1.14)

    rgb_im = im.convert("RGB")
    if bw:
        rgb_im = rgb_im.convert("L").convert("RGB")
        rgb_im = ImageEnhance.Brightness(rgb_im).enhance(low_boost * 0.98)
        rgb_im = ImageEnhance.Contrast(rgb_im).enhance(1.13)
    else:
        rgb_im = ImageEnhance.Brightness(rgb_im).enhance(low_boost)
        rgb_im = ImageEnhance.Contrast(rgb_im).enhance(1.09)
        rgb_im = ImageEnhance.Color(rgb_im).enhance(1.12)
    out = rgb_im.convert("RGBA")
    out.putalpha(alpha_ch)
    return out


def _paste_portrait_bottom_contain(dst: Image.Image, src: Image.Image, bx: int, by: int, bw: int, bh: int) -> None:
    """Contain fit anchored cleanly to the bottom edge (matches app.js drawPortrait dx/dy)."""
    sw, sh = src.size
    sc = min(bw / max(1, sw), bh / max(1, sh))
    nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
    rs = src.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = bx + (bw - nw) // 2
    oy = by + (bh - nh)
    dst.alpha_composite(rs, (ox, oy))


# ---------------------------------------------------------------------------
# Portrait Cutout (rembg u2netp + low-RAM safe fallback)
# ---------------------------------------------------------------------------
def get_session():
    global _session
    if _session is None:
        from rembg import new_session
        _session = new_session(MODEL_NAME)
    return _session


def _is_clean_uniform_bg(img: Image.Image) -> Tuple[bool, Tuple[float, float, float]]:
    """Robust studio/plain border detector using median + upper-34% border inliers so official
    eFayda studio portraits never trigger 200 MB ONNX OOM on Render Free Tier (0.1 vCPU / 512 MB)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    if w < 16 or h < 16:
        return False, (255.0, 255.0, 255.0)
    top_row = arr[min(2, h - 1), :: max(1, w // 24)]
    y_stop = max(1, int(h * 0.34))
    y_step = max(1, h // 24)
    left_col = arr[:y_stop:y_step, min(2, w - 1)]
    right_col = arr[:y_stop:y_step, max(0, w - 3)]
    samples = np.concatenate([top_row, left_col, right_col], axis=0)
    med_rgb = np.median(samples, axis=0)
    dist = np.sqrt(((samples - med_rgb) ** 2).sum(axis=1))
    inlier_ratio = float((dist <= 48.0).mean())
    mr, mg, mb = float(med_rgb[0]), float(med_rgb[1]), float(med_rgb[2])
    is_light_or_plain = (min(mr, mg, mb) >= 165.0 and inlier_ratio >= 0.72) or (inlier_ratio >= 0.84)
    return is_light_or_plain, (mr, mg, mb)


def _fallback_white_cutout(img: Image.Image, bg_hint: Optional[Tuple[float, float, float]] = None, tol: float = 92.0) -> Image.Image:
    """Ultra-fast vectorized floodfill cutout (scipy binary_propagation ~7ms, NumPy sweep fallback ~40ms)."""
    arr = np.array(img.convert("RGBA"), copy=True)
    h, w, _ = arr.shape
    if bg_hint is not None:
        bg_rgb = np.array(bg_hint, dtype=np.float32)
    else:
        corners = np.stack([
            arr[min(2, h - 1), min(2, w - 1), :3],
            arr[min(2, h - 1), max(0, w - 3), :3],
            arr[min(h - 1, h // 3), min(2, w - 1), :3],
            arr[min(h - 1, h // 3), max(0, w - 3), :3],
        ]).astype(np.float32)
        bg_rgb = corners.mean(axis=0)
        if float(bg_rgb.min()) < 165.0:
            return Image.fromarray(arr, "RGBA")

    cand = np.abs(arr[:, :, :3].astype(np.float32) - bg_rgb).sum(axis=2) < tol
    seed = np.zeros((h, w), dtype=bool)
    seed[0, :] = cand[0, :]
    y_lim = max(1, int(h * 0.6))
    seed[:y_lim, 0] = cand[:y_lim, 0]
    seed[:y_lim, -1] = cand[:y_lim, -1]

    if _scipy_bin_prop is not None:
        bg_mask = _scipy_bin_prop(seed, mask=cand)
    else:
        bg_mask = seed.copy()
        prev = 0
        while True:
            bg_mask[1:, :] |= bg_mask[:-1, :]
            bg_mask[:-1, :] |= bg_mask[1:, :]
            bg_mask[:, 1:] |= bg_mask[:, :-1]
            bg_mask[:, :-1] |= bg_mask[:, 1:]
            bg_mask &= cand
            cur = int(bg_mask.sum())
            if cur == prev:
                break
            prev = cur

    arr[bg_mask, 3] = 0
    return Image.fromarray(arr, "RGBA")


def cutout_portrait_with_mode(img: Image.Image) -> Tuple[Image.Image, str]:
    work = img.convert("RGBA")
    if max(work.size) > 512:
        work.thumbnail((512, 512), Image.Resampling.LANCZOS)

    # Fast path: clean studio/white/uniform backgrounds skip heavy ONNX inference on Render Free (0.1 vCPU)
    if not FORCE_REMBG:
        is_uniform, bg_rgb = _is_clean_uniform_bg(work)
        if is_uniform:
            return _fallback_white_cutout(work, bg_hint=bg_rgb, tol=92.0), "fast-uniform"

    try:
        from rembg import remove
        sess = get_session()
        if ALPHA_MATTING:
            try:
                out = remove(
                    work,
                    session=sess,
                    alpha_matting=True,
                    alpha_matting_foreground_threshold=240,
                    alpha_matting_background_threshold=10,
                    alpha_matting_erode_size=8,
                    post_process_mask=POST_PROCESS_MASK,
                )
                return out, "rembg-matting"
            except Exception:
                pass
        out = remove(work, session=sess, alpha_matting=False, post_process_mask=POST_PROCESS_MASK)
        return out, "rembg"
    except Exception:
        return _fallback_white_cutout(work), "fallback"


def cutout_portrait(img: Image.Image) -> Image.Image:
    out, _ = cutout_portrait_with_mode(img)
    return out


# ---------------------------------------------------------------------------
# PNG File Size Fitting + Padding (exact target MB via valid fAYd chunk)
# ---------------------------------------------------------------------------
def pad_png_bytes(png_bytes: bytes, target_bytes: int) -> bytes:
    """Fast, low-RAM PNG padding to exact target_bytes using a valid ancillary fAYd chunk."""
    if not target_bytes or len(png_bytes) >= target_bytes:
        return png_bytes
    if len(png_bytes) < 33 or png_bytes[:4] != b"\x89PNG" or png_bytes[-8:-4] != b"IEND":
        return png_bytes
    iend_pos = len(png_bytes) - 12
    need = target_bytes - len(png_bytes)
    if need <= 12:
        return png_bytes
    data_len = need - 12
    chunk_type = b"fAYd"
    crc = zlib.crc32(chunk_type) & 0xFFFFFFFF
    z_block = b"\x00" * 65536
    rem = data_len
    while rem >= 65536:
        crc = zlib.crc32(z_block, crc) & 0xFFFFFFFF
        rem -= 65536
    if rem > 0:
        crc = zlib.crc32(b"\x00" * rem, crc) & 0xFFFFFFFF
    out = bytearray(target_bytes)
    out[:iend_pos] = png_bytes[:iend_pos]
    out[iend_pos : iend_pos + 4] = struct.pack(">I", data_len)
    out[iend_pos + 4 : iend_pos + 8] = chunk_type
    # Bytes [iend_pos+8 : iend_pos+8+data_len] are already zero-initialized in bytearray!
    crc_pos = iend_pos + 8 + data_len
    out[crc_pos : crc_pos + 4] = struct.pack(">I", crc)
    out[crc_pos + 4 :] = png_bytes[iend_pos:]
    return bytes(out)


def encode_png_exact_target(im: Image.Image, target_bytes: int) -> bytes:
    """Encode crisp RGB PNG fast (compress_level=1 first) and pad to exact target_bytes."""
    for lvl in (1, 3):
        buf = io.BytesIO()
        im.save(buf, format="PNG", compress_level=lvl)
        raw = buf.getvalue()
        if len(raw) <= target_bytes:
            return pad_png_bytes(raw, target_bytes)
    # Trim gently only if still above target_bytes
    scale = 0.90
    while scale >= 0.65:
        nw = max(1200, int(round(im.size[0] * scale)))
        nh = max(400, int(round(im.size[1] * scale)))
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, format="PNG", compress_level=1)
        raw = buf.getvalue()
        if len(raw) <= target_bytes:
            return pad_png_bytes(raw, target_bytes)
        scale -= 0.08
    return raw


# ---------------------------------------------------------------------------
# Fayda PDF Field Parser
# ---------------------------------------------------------------------------
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _fmt_gc_date(d: str) -> str:
    s = str(d or "").strip()
    m = re.match(r"^(\d{4})[/.\-](\d{1,2})[/.\-](\d{1,2})$", s)
    if m:
        yr, mo, dy = m.group(1), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12:
            return f"{yr}/{_MONTHS[mo - 1]}/{dy:02d}"
    return s


def _js_imul(a: int, b: int) -> int:
    res = (a * b) & 0xFFFFFFFF
    return res - 0x100000000 if (res & 0x80000000) else res


def _make_sn(fan_digits: str, fin_val: str = "") -> str:
    """Exact parity with Mini App app.js makeSN((fan_number || '') + (id_number_spaced || ''))."""
    fan_clean = re.sub(r"\D", "", fan_digits or "")
    fin_digits = re.sub(r"\D", "", fin_val or "")
    fin_spaced = f"{fin_digits[:4]} {fin_digits[4:8]} {fin_digits[8:12]}" if len(fin_digits) == 12 else ""
    seed = (fan_clean + fin_spaced) or "0000000000000000"
    h = 2166136261
    for ch in seed:
        h = (h ^ ord(ch)) & 0xFFFFFFFF
        if h & 0x80000000:
            h -= 0x100000000
        h = _js_imul(h, 16777619)
    return str(10000000 + (abs(h) % 90000000))


def _gc_to_ec(year: int, month: int, day: int) -> str:
    """Exact parity with Mini App app.js toEC() Gregorian -> Ethiopian Calendar (YYYY/MM/DD)."""
    a = (14 - month) // 12
    yy = year + 4800 - a
    mm = month + 12 * a - 3
    j = day + ((153 * mm + 2) // 5) + 365 * yy + (yy // 4) - (yy // 100) + (yy // 400) - 32045
    r = (j - 1723856) % 1461
    n = (r % 365) + 365 * (r // 1460)
    ec_y = 4 * ((j - 1723856) // 1461) + (r // 365) - (r // 1460)
    ec_m = (n // 30) + 1
    ec_d = (n % 30) + 1
    return f"{ec_y}/{ec_m:02d}/{ec_d:02d}"


def _ec_to_gc(ec_y: int, ec_m: int, ec_d: int) -> str:
    """Exact inverse of _gc_to_ec (Ethiopian Calendar -> Gregorian YYYY/Mon/DD)."""
    if ec_y < 1900 or ec_y > 2100 or ec_m < 1 or ec_m > 13 or ec_d < 1 or ec_d > 30:
        return ""
    j = 1723856 + 365 * ec_y + (ec_y // 4) + 30 * (ec_m - 1) + (ec_d - 1)
    f = j + 1401 + (((4 * j + 274277) // 146097) * 3) // 4 - 38
    e = 4 * f + 3
    g = (e % 1461) // 4
    h = 5 * g + 2
    gd = (h % 153) // 5 + 1
    gm = ((h // 153 + 2) % 12) + 1
    gy = (e // 1461) - 4716 + (12 + 2 - gm) // 12
    return f"{gy}/{_MONTHS[gm - 1]}/{gd:02d}"


def _reconcile_ec_gc_pair(ec_raw: str, gc_raw: str, min_gc_year: int) -> Tuple[str, str]:
    """Ensure EC & GC dates are a consistent 7-8 year Ethiopian/Gregorian pair (never e.g. 2019/Apr/16 for GC)."""
    ec = str(ec_raw or "").strip()
    gc = _fmt_gc_date(gc_raw) if gc_raw else ""

    def _parse_ec_ymd(s: str):
        m = re.match(r"^(20\d{2})/(\d{1,2})/(\d{1,2})$", s.strip())
        if m:
            return int(m.group(1)), int(m.group(2)), int(m.group(3))
        m2 = re.match(r"^(\d{1,2})/(\d{1,2})/(20\d{2})$", s.strip())
        if m2:
            return int(m2.group(3)), int(m2.group(2)), int(m2.group(1))
        return None

    def _parse_gc_ymd(s: str):
        m = re.match(r"^(20\d{2})/([A-Za-z]{3}|\d{1,2})/(\d{1,2})$", s.strip())
        if not m:
            return None
        gy = int(m.group(1))
        mo_s = m.group(2)
        if mo_s.isdigit():
            gm = int(mo_s)
        else:
            ml = [x.lower() for x in _MONTHS]
            if mo_s.lower() not in ml:
                return None
            gm = ml.index(mo_s.lower()) + 1
        gd = int(m.group(3))
        if 1 <= gm <= 12 and 1 <= gd <= 31:
            return gy, gm, gd
        return None

    ec_p = _parse_ec_ymd(ec)
    gc_p = _parse_gc_ymd(gc)

    # Reject GC date if its year is impossibly low (actually an EC date misparsed as GC!)
    if gc_p and gc_p[0] < min_gc_year:
        if not ec_p and gc_p[0] >= min_gc_year - 9:
            ec_p = gc_p
            ec = f"{ec_p[0]}/{ec_p[1]:02d}/{ec_p[2]:02d}"
        gc_p = None
        gc = ""

    if ec_p and gc_p:
        diff = gc_p[0] - ec_p[0]
        if diff not in (7, 8):
            # Trust valid GC if >= min_gc_year, otherwise compute GC from EC
            if gc_p[0] >= min_gc_year:
                ec = _gc_to_ec(*gc_p)
            else:
                gc = _ec_to_gc(*ec_p)
    elif ec_p and not gc_p:
        gc = _ec_to_gc(*ec_p)
    elif gc_p and not ec_p:
        ec = _gc_to_ec(*gc_p)

    return ec, gc


_DEMO_FANS = {"0000111122223333", "0000000000000000", "1111222233334444"}
_DEMO_FINS = {"000011112222", "000000000000"}
_DEMO_PHONES = {"0911223344", "0900000000"}
_DEMO_DATES = {"12/05/1988", "1995/Sep/12", "1995/09/12", "1988/05/12"}

_DISCLAIMER_RE = re.compile(
    r"valid\s+forms|legal\s+identity|printed\s+copy|digital\s+copy|fayda\s+digital|"
    r"residents|service\s+providers|fraud|protect\s+themselves|scanning\s+the\s+qr|"
    r"verify\s+by\s+scanning|disclaimer|if\s+lost|police\s+station|call\s+9779|cardprint|"
    r"የማንነት\s*መገለጫ|ነዋሪዎች|አገልግሎቶች|አቅራቢዎች|እራሳቸውን|አጭበርባሪ|ማጭበርበር|ድርጊቶች|"
    r"ለመከላከል|ለመጠበቅ|ከዚህ\s*በታች|ኮድ\s*ስካን|ማረጋገጥ\s*ይችላሉ|ጠፍቶ\s*ካገኛችሁት|"
    r"ፖሊስ\s*ጣቢያ|ይደውሉ|ይጎብኙ|ፋይዳ\s*ዲጂታል|በተገለጸው\s*መሰረት|ዲጂታል\s*መታወቂያ\s*እና",
    re.I,
)

_SKIP_FIELD_RE = re.compile(
    r"Ethiopian|Digital|ID\s*Card|National|Demographic|Full\s*Name|Date\s*of|Sex|Gender|Phone|Nationality|"
    r"Self\s*Declared|Address|Region|Zone|Woreda|Subcity|Sub\s*City|FIN|FAN|FCN|SN\b|Disclaimer|If\s*lost|"
    r"First,\s*Middle|Last\s*Name|Issue\s*Date|Expiry\s*Date|Print\s*Date|QR\s*Code|Sample|"
    r"የኢትዮጵያ|ዲጂታል|መታወቂያ|ብሔራዊ|ሙሉ\s*ስም|የትውልድ|ጾታ|የሚያበቃበት|የተሰጠበት|ስልክ|ዜግነት|አድራሻ|ፋይዳ|ካርድ|ቁጥር|ክልል|ዞን|ወረዳ|ክፍለ\s*ከተማ",
    re.I,
)


def _extract_year(date_str: str) -> int:
    m = re.search(r"\b((?:19|20)\d{2})\b", str(date_str or ""))
    return int(m.group(1)) if m else 0


def _is_valid_name_candidate(ln: str) -> bool:
    s = str(ln or "").strip()
    if not s or len(s) < 3 or len(s) > 60:
        return False
    if s.endswith((".", "።", ":", ";", "!", "?")) or "/" in s or "|" in s:
        return False
    if _DISCLAIMER_RE.search(s) or _SKIP_FIELD_RE.search(s) or re.search(r"\d", s):
        return False
    return True


def _is_valid_addr_candidate(ln: str) -> bool:
    s = str(ln or "").strip()
    if not s or len(s) < 2 or len(s) > 55:
        return False
    if s.endswith((".", "።", ";", "!", "?")) or "|" in s:
        return False
    if _DISCLAIMER_RE.search(s) or _SKIP_FIELD_RE.search(s) or re.match(r"^[\d\s\-/]+$", s):
        return False
    return True


def parse_fayda_pdf_text(full_text: str) -> Dict[str, str]:
    txt = str(full_text or "")
    raw_lines = [re.sub(r"\s+", " ", ln).strip() for ln in txt.splitlines() if ln.strip()]
    # Filter out obvious disclaimer/instruction sentences while keeping a clean copy for scanning
    clean_lines = [ln for ln in raw_lines if not _DISCLAIMER_RE.search(ln)]
    lines = clean_lines if clean_lines else raw_lines
    flat = " ".join(lines)

    out: Dict[str, str] = {
        "full_name_am": "",
        "full_name_en": "",
        "date_of_birth_eth": "",
        "date_of_birth": "",
        "sex_am": "",
        "sex": "",
        "expiry_date_eth": "",
        "expiry_date": "",
        "date_of_issue_eth": "",
        "date_of_issue": "",
        "fan_number": "",
        "phone_number": "",
        "nationality_am": "ኢትዮጵያዊ",
        "nationality": "Ethiopian",
        "region_am": "",
        "region": "",
        "zone_am": "",
        "zone": "",
        "woreda_am": "",
        "woreda": "",
        "id_number": "",
        "serial_number": "",
    }

    # 1. FAN (16 digits): scan ALL matches, skip sample/demo FANs like 0000 1111 2222 3333
    fan_matches = ["".join(m.groups()) for m in re.finditer(r"(?<!\d)(\d{4})[\s\-]?(\d{4})[\s\-]?(\d{4})[\s\-]?(\d{4})(?!\d)", flat)]
    real_fans = [f for f in fan_matches if f not in _DEMO_FANS]
    if real_fans:
        out["fan_number"] = real_fans[-1]
    elif fan_matches:
        out["fan_number"] = fan_matches[-1]

    # 2. FIN (12 digits): prefer labeled FIN, skip sample/demo FINs like 0000-1111-2222
    fin_labeled = [f"{m.group(1)}{m.group(2)}{m.group(3)}" for m in re.finditer(r"\bFIN\s*[:\-]?\s*(\d{4})[\s\-]?(\d{4})[\s\-]?(\d{4})(?!\d)", flat, re.I)]
    fin_unlabeled = [f"{m.group(1)}{m.group(2)}{m.group(3)}" for m in re.finditer(r"(?<!\d)(\d{4})[\s\-](\d{4})[\s\-](\d{4})(?!\d)", flat)]
    real_fins = [f for f in (fin_labeled + fin_unlabeled) if f not in _DEMO_FINS and (not out["fan_number"] or f != out["fan_number"][:12])]
    chosen_fin = real_fins[-1] if real_fins else (fin_labeled[-1] if (fin_labeled and fin_labeled[-1] not in _DEMO_FINS) else "")
    if len(chosen_fin) == 12:
        out["id_number"] = f"{chosen_fin[:4]}-{chosen_fin[4:8]}-{chosen_fin[8:12]}"

    # 3. Serial Number (SN)
    sn_matches = re.findall(r"\bSN\s*[:\-]?\s*(\d{6,12})\b", flat, re.I)
    if sn_matches:
        out["serial_number"] = sn_matches[-1]

    # 4. Phone Number: skip sample phone 0911223344 whenever a real phone is present
    ph_labeled = ["0" + re.sub(r"\D", "", m.group(1))[-9:] for m in re.finditer(r"(?:Phone|ስልክ)[^\d]{0,30}((?:\+?251|0)[79]\d{8})\b", flat, re.I)]
    ph_all = ["0" + m.group(1) for m in re.finditer(r"(?:\+?251|0)([79]\d{8})\b", flat)]
    real_ph = [p for p in (ph_labeled + ph_all) if p not in _DEMO_PHONES]
    if real_ph:
        out["phone_number"] = real_ph[-1]
    elif ph_labeled:
        out["phone_number"] = ph_labeled[-1]
    elif ph_all:
        out["phone_number"] = ph_all[-1]

    # 5. Sex: scan lines near Sex/ጾታ first, then fallback to last match (avoids demo card gender overriding real gender)
    sex_hits: List[Tuple[str, str]] = []
    for ln in lines:
        if re.search(r"\bFemale\b|ሴት", ln, re.I) and not re.search(r"\bMale\b|ወንድ", ln, re.I):
            sex_hits.append(("ሴት", "Female"))
        elif re.search(r"\bMale\b|ወንድ", ln, re.I) and not re.search(r"\bFemale\b|ሴት", ln, re.I):
            sex_hits.append(("ወንድ", "Male"))
    if sex_hits:
        out["sex_am"], out["sex"] = sex_hits[-1]
    elif re.search(r"\bFemale\b|ሴት", flat, re.I):
        out["sex_am"], out["sex"] = "ሴት", "Female"
    elif re.search(r"\bMale\b|ወንድ", flat, re.I):
        out["sex_am"], out["sex"] = "ወንድ", "Male"

    # 6. Paired EC | GC Dates (prevents sample 12/05/1988 | 1995/Sep/12 and numeric YYYY/MM/DD confusion)
    d_tok = r"(?:\d{1,2}/\d{1,2}/(?:19|20)\d{2}|(?:19|20)\d{2}/(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|\d{1,2})/\d{1,2})"
    pair_re = re.compile(rf"({d_tok})\s*(?:\||-|\s+)\s*({d_tok})", re.I)

    def _classify_pair(a: str, b: str) -> Optional[Tuple[str, str, int]]:
        ya, yb = _extract_year(a), _extract_year(b)
        if not ya or not yb:
            return None
        diff = abs(yb - ya)
        if not (6 <= diff <= 9):
            return None
        if ya < yb:
            ec_s, gc_s, gc_y = a, _fmt_gc_date(b), yb
        else:
            ec_s, gc_s, gc_y = b, _fmt_gc_date(a), ya
        return (ec_s, gc_s, gc_y)

    # First check explicitly labeled date pairs
    labeled_patterns = [
        ("dob", r"(?:Date\s*of\s*Birth|የትውልድ\s*ቀን|DOB)[^\d]{0,28}"),
        ("expiry", r"(?:Date\s*of\s*Expiry|የሚያበቃበት\s*ቀን|Expiry)[^\d]{0,28}"),
        ("issue", r"(?:Date\s*of\s*Issue|የተሰጠበት\s*ቀን|Issue)[^\d]{0,28}"),
    ]
    for kind, prefix in labeled_patterns:
        matches = list(re.finditer(prefix + pair_re.pattern, flat, re.I))
        for m in reversed(matches):
            cp = _classify_pair(m.group(1), m.group(2))
            if cp and cp[0] not in _DEMO_DATES and cp[1] not in _DEMO_DATES:
                if kind == "dob" and not out["date_of_birth"]:
                    out["date_of_birth_eth"], out["date_of_birth"] = cp[0], cp[1]
                elif kind == "expiry" and not out["expiry_date"]:
                    out["expiry_date_eth"], out["expiry_date"] = cp[0], cp[1]
                elif kind == "issue" and not out["date_of_issue"]:
                    out["date_of_issue_eth"], out["date_of_issue"] = cp[0], cp[1]
                break

    # Collect all real EC/GC pairs across the text and assign by chronological order (DOB <= Issue < Expiry)
    all_pairs: List[Tuple[str, str, int]] = []
    seen_p = set()
    for m in pair_re.finditer(flat):
        cp = _classify_pair(m.group(1), m.group(2))
        if not cp:
            continue
        if cp[0] in _DEMO_DATES or cp[1] in _DEMO_DATES:
            continue
        key_p = (cp[0], cp[1])
        if key_p not in seen_p:
            seen_p.add(key_p)
            all_pairs.append(cp)

    all_pairs.sort(key=lambda item: item[2])
    if all_pairs:
        if not out["date_of_birth"]:
            out["date_of_birth_eth"], out["date_of_birth"] = all_pairs[0][0], all_pairs[0][1]
        if len(all_pairs) >= 2 and not out["expiry_date"]:
            # Largest GC year is Expiry (if > DOB year)
            if all_pairs[-1][1] != out["date_of_birth"]:
                out["expiry_date_eth"], out["expiry_date"] = all_pairs[-1][0], all_pairs[-1][1]
        if len(all_pairs) >= 3 and not out["date_of_issue"]:
            for cp in all_pairs[1:-1]:
                if cp[1] not in (out["date_of_birth"], out["expiry_date"]):
                    out["date_of_issue_eth"], out["date_of_issue"] = cp[0], cp[1]
                    break
        elif len(all_pairs) == 2 and not out["date_of_issue"]:
            # If only 2 pairs exist and the larger one is <= 2027, it may be issue date
            pass

    # Single-date fallback if no pairs were matched (e.g. text-only minimal PDF)
    if not out["date_of_birth"] or not out["expiry_date"]:
        all_single = re.findall(d_tok, flat, re.I)
        gc_only = []
        ec_only = []
        for ds in all_single:
            fds = _fmt_gc_date(ds)
            if ds in _DEMO_DATES or fds in _DEMO_DATES:
                continue
            if re.match(r"^(?:19|20)\d{2}/(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)/\d{1,2}$", fds, re.I):
                if fds not in gc_only:
                    gc_only.append(fds)
            elif re.match(r"^\d{1,2}/\d{1,2}/(?:19|20)\d{2}$", ds):
                if ds not in ec_only:
                    ec_only.append(ds)
        gc_only.sort(key=_extract_year)
        ec_only.sort(key=_extract_year)
        if not out["date_of_birth"] and gc_only:
            out["date_of_birth"] = gc_only[0]
        if not out["date_of_birth_eth"] and ec_only:
            out["date_of_birth_eth"] = ec_only[0]
        if not out["expiry_date"] and len(gc_only) >= 2 and _extract_year(gc_only[-1]) >= 2028:
            out["expiry_date"] = gc_only[-1]
        if not out["date_of_issue"] and len(gc_only) >= 3:
            out["date_of_issue"] = gc_only[1]

    # 7. Full Name: check ALL occurrences of Full Name / ሙሉ ስም (prefer the LAST/real citizen occurrence!)
    name_label_indices = [i for i, ln in enumerate(lines) if re.search(r"ሙሉ\s*ስም|Full\s*Name|First,\s*Middle", ln, re.I)]
    for idx in reversed(name_label_indices):
        cand_am = ""
        cand_en = ""
        for nxt in lines[idx + 1 : idx + 7]:
            if not _is_valid_name_candidate(nxt):
                continue
            if _has_ethiopic(nxt) and not cand_am:
                cand_am = nxt
            elif not _has_ethiopic(nxt) and re.match(r"^[A-Za-z][A-Za-z\s'\-]{3,55}$", nxt) and not cand_en:
                if nxt.lower() not in ("addis ababa", "ethiopia", "ethiopian", "oromia", "amhara", "tigray"):
                    cand_en = nxt
        if cand_am or cand_en:
            if cand_am:
                out["full_name_am"] = cand_am
            if cand_en:
                out["full_name_en"] = cand_en
            if out["full_name_am"] and out["full_name_en"]:
                break

    if not out["full_name_am"] or not out["full_name_en"]:
        for ln in reversed(lines):
            if not _is_valid_name_candidate(ln):
                continue
            words = ln.split()
            if _has_ethiopic(ln) and 2 <= len(words) <= 4 and not out["full_name_am"]:
                out["full_name_am"] = ln
            elif (
                not _has_ethiopic(ln)
                and 2 <= len(words) <= 4
                and all(re.match(r"^[A-Za-z'\-]+$", w) for w in words)
                and ln.lower() not in ("addis ababa", "dire dawa", "east shewa", "west shewa")
                and not out["full_name_en"]
            ):
                out["full_name_en"] = ln

    # 8. Address: check ALL occurrences of Address / አድራሻ (prefer the LAST/real citizen occurrence!)
    addr_label_indices = [i for i, ln in enumerate(lines) if re.search(r"(?:^|\|\s*)(?:አድራሻ|Address|Region|ክልል)\b", ln, re.I)]
    for idx in reversed(addr_label_indices):
        addr_am: List[str] = []
        addr_en: List[str] = []
        for ln in lines[idx + 1 : idx + 14]:
            if re.search(r"^FIN\b|^SN\b|If\s*lost|ይህ\s*መታወቂያ|Disclaimer|legal\s*Identity|ሙሉ\s*ስም|Full\s*Name", ln, re.I):
                break
            if not _is_valid_addr_candidate(ln):
                continue
            # Do not accidentally pull the citizen's Full Name into Address
            if ln in (out["full_name_am"], out["full_name_en"]):
                continue
            if _has_ethiopic(ln):
                if ln not in addr_am:
                    addr_am.append(ln)
            elif re.match(r"^[A-Za-z0-9\s\-–—',]+$", ln):
                if ln not in addr_en:
                    addr_en.append(ln)
        if addr_am or addr_en:
            # Skip demo-only "Addis Ababa" if another address block exists earlier/later
            if len(addr_label_indices) > 1 and not addr_am and addr_en == ["Addis Ababa"]:
                continue
            if len(addr_am) >= 1: out["region_am"] = addr_am[0]
            if len(addr_am) >= 2: out["zone_am"] = addr_am[1]
            if len(addr_am) >= 3: out["woreda_am"] = addr_am[2]
            if len(addr_en) >= 1: out["region"] = addr_en[0]
            if len(addr_en) >= 2: out["zone"] = addr_en[1]
            if len(addr_en) >= 3: out["woreda"] = addr_en[2]
            break

    return out


# ---------------------------------------------------------------------------
# Card Renderer (Exact 1024x644 reference grid scaled 1.65x -> 1690x1063 = 500 DPI)
# ---------------------------------------------------------------------------
def _load_asset(filename: str) -> Optional[Image.Image]:
    p = HERE / filename
    if p.exists():
        try:
            return Image.open(p).convert("RGBA")
        except Exception:
            return None
    return None


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, size: int, max_w: float, bold: bool = True) -> List[str]:
    t = str(text or "").strip()
    if not t:
        return []
    if _measure_mixed(draw, t, size, bold=bold) <= max_w:
        return [t]
    words = t.split()
    out: List[str] = []
    cur = ""
    for wd in words:
        cand = f"{cur} {wd}".strip()
        if _measure_mixed(draw, cand, size, bold=bold) <= max_w:
            cur = cand
        else:
            if cur:
                out.append(cur)
            cur = wd
    if cur:
        out.append(cur)
    return out


def _tint_rgba(im_src: Image.Image, target_rgb: Tuple[int, int, int], strength: float = 0.85) -> Image.Image:
    rgba = im_src.convert("RGBA")
    _, _, _, a_c = rgba.split()
    lum = rgba.convert("L")
    tr, tg, tb = target_rgb
    nr = lum.point(lambda p: int(min(255, max(0, p * (1.0 - strength) + (tr * (0.65 + 0.35 * p / 255.0)) * strength))))
    ng = lum.point(lambda p: int(min(255, max(0, p * (1.0 - strength) + (tg * (0.65 + 0.35 * p / 255.0)) * strength))))
    nb = lum.point(lambda p: int(min(255, max(0, p * (1.0 - strength) + (tb * (0.65 + 0.35 * p / 255.0)) * strength))))
    return Image.merge("RGBA", (nr, ng, nb, a_c))


# Exact 1024x644 reference coordinates aligned to Raji Sori Gurmesa.png (1).jpg
LAYOUT_BOXES_NORM1000: Dict[str, Dict[str, List[int]]] = {
    "front": {
        "flag": [60, 28, 200, 145],
        "date_of_issue": [5, 160, 48, 860],
        "title": [220, 45, 730, 155],
        "national_id_logo": [720, 25, 965, 155],
        "portrait_main": [55, 185, 365, 895],
        "full_name": [388, 230, 895, 385],
        "date_of_birth": [388, 395, 800, 495],
        "sex": [388, 500, 700, 595],
        "date_of_expiry": [388, 610, 800, 705],
        "star_watermark": [625, 245, 930, 725],
        "fayda_wordmark": [770, 585, 930, 690],
        "portrait_mini": [800, 700, 900, 895],
        "fan_box": [388, 725, 710, 900],
    },
    "back": {
        "phone_number": [52, 95, 435, 200],
        "nationality": [52, 205, 435, 330],
        "address": [52, 340, 435, 775],
        "qr_box": [438, 42, 945, 855],
        "fin_box": [52, 790, 340, 855],
        "legal_notice": [52, 885, 740, 955],
        "sn_box": [745, 870, 945, 945],
    },
}


_ALL_12_TEMPLATE_PALS: Dict[str, Tuple[str, str, str, str]] = {
    "1":  ("#b5ede0", "#c4f1e4", "#d2f2df", "#aee6d9"),
    "2":  ("#d6f4ec", "#f5f9dc", "#faf5cf", "#d2f0e6"),
    "3":  ("#d5ebe8", "#e8f3f0", "#eef3e6", "#d2e8e4"),
    "4":  ("#d2f2ea", "#eaf8f2", "#eef7e1", "#ceeee5"),
    "5":  ("#9ee8cc", "#d8f5d2", "#eef5b8", "#a8e6cc"),
    "6":  ("#8ec3ba", "#c7d4b3", "#d4c89a", "#8dbdb4"),
    "7":  ("#ccebe5", "#e7f3eb", "#f2f2dc", "#cbe8e1"),
    "8":  ("#c5e9d9", "#dff3e4", "#e3f2d5", "#c2e6d6"),
    "9":  ("#b8e6f0", "#dcf5ee", "#e6f5d4", "#a9dce8"),
    "10": ("#d8f0d8", "#f7f3c6", "#fae4a8", "#bfe5d5"),
    "11": ("#a8e4c8", "#dff5d8", "#f3eab4", "#9ad9c2"),
    "12": ("#baede2", "#c4eedf", "#d6eeda", "#c4ecd1"),
}


def _norm_template_id(template_id: object) -> str:
    s = str(template_id or "1").strip()
    m = re.search(r"(\d+)", s)
    if m:
        n = int(m.group(1))
        if 1 <= n <= 12:
            return str(n)
    return "1"


def _parse_bool_flag(val: object) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in ("1", "true", "yes", "on")


def _build_tinted_master_bg(
    master_im: Image.Image,
    pal: Tuple[str, str, str, str],
    cw: int,
    ch: int,
    is_back: bool = False,
) -> Image.Image:
    """Exact HTML5 Canvas drawGuillocheBg() parity for Templates 2..11:
    multiply(0.72) + screen(0.28) diagonal linear gradient over master security art."""
    base = master_im.convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
    arr = np.asarray(base, dtype=np.float32) / 255.0

    xs = np.linspace(0.0, float(cw), cw, dtype=np.float32)
    ys = np.linspace(0.0, float(ch), ch, dtype=np.float32)
    denom = float(cw * cw + ch * ch)
    t = np.clip((xs[None, :] * float(cw) + ys[:, None] * float(ch)) / denom, 0.0, 1.0)

    c0 = np.array(_parse_hex_rgb(pal[0], (205, 236, 225)), dtype=np.float32) / 255.0
    c1 = np.array(_parse_hex_rgb(pal[1], (227, 245, 236)), dtype=np.float32) / 255.0
    c2 = np.array(_parse_hex_rgb(pal[2], (230, 243, 216)), dtype=np.float32) / 255.0
    c3 = np.array(_parse_hex_rgb(pal[3], (202, 232, 223)), dtype=np.float32) / 255.0

    if not is_back:
        m1 = t <= 0.45
        m2 = (t > 0.45) & (t <= 0.75)
        w1 = np.clip(t / 0.45, 0.0, 1.0)[..., None]
        w2 = np.clip((t - 0.45) / 0.30, 0.0, 1.0)[..., None]
        w3 = np.clip((t - 0.75) / 0.25, 0.0, 1.0)[..., None]
        grad = np.where(m1[..., None], c0 + (c1 - c0) * w1,
               np.where(m2[..., None], c1 + (c2 - c1) * w2,
                                       c2 + (c3 - c2) * w3))
    else:
        m1 = t <= 0.5
        w1 = np.clip(t / 0.5, 0.0, 1.0)[..., None]
        w2 = np.clip((t - 0.5) / 0.5, 0.0, 1.0)[..., None]
        grad = np.where(m1[..., None], c0 + (c1 - c0) * w1, c1 + (c3 - c1) * w2)

    after_mul = arr * (1.0 - 0.72) + (arr * grad) * 0.72
    scr = 1.0 - (1.0 - after_mul) * (1.0 - grad)
    out = after_mul * (1.0 - 0.28) + scr * 0.28
    out_u8 = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB").convert("RGBA")


_white_halo_cache: Dict[Tuple[int, int], Image.Image] = {}


def _draw_white_photo_halo(front_rgba: Image.Image, sx, sy) -> None:
    """Exact HTML5 Canvas White Photo Halo radial gradient behind left portrait:
    center=(sx(216), sy(358)), r0=sx(30), r1=sx(215), alpha 0.96 -> 0.82 (@0.58) -> 0.0 (@1.0)."""
    cw, ch = front_rgba.size
    key = (cw, ch)
    halo_im = _white_halo_cache.get(key)
    if halo_im is None:
        cx, cy = float(sx(216)), float(sy(358))
        r0, r1 = float(sx(30)), float(sx(215))
        x0 = max(0, int(np.floor(cx - r1)))
        y0 = max(0, int(np.floor(cy - r1)))
        x1 = min(cw, int(np.ceil(cx + r1)))
        y1 = min(ch, int(np.ceil(cy + r1)))
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        xs = np.arange(x0, x1, dtype=np.float32) - cx
        ys = np.arange(y0, y1, dtype=np.float32) - cy
        dist = np.sqrt(xs[None, :] ** 2 + ys[:, None] ** 2)
        t = np.clip((dist - r0) / max(1.0, r1 - r0), 0.0, 1.0)
        alpha_f = np.where(
            t <= 0.58,
            0.96 + (0.82 - 0.96) * (t / 0.58),
            0.82 * (1.0 - (t - 0.58) / 0.42),
        )
        alpha_f = np.where(dist > r1, 0.0, np.clip(alpha_f, 0.0, 1.0))
        rgba = np.zeros((bh, bw, 4), dtype=np.uint8)
        rgba[:, :, 0:3] = 255
        rgba[:, :, 3] = np.clip(np.rint(alpha_f * 255.0), 0, 255).astype(np.uint8)
        full = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        full.paste(Image.fromarray(rgba, mode="RGBA"), (x0, y0))
        if len(_white_halo_cache) > 2:
            _white_halo_cache.clear()
        _white_halo_cache[key] = full
        halo_im = full
    front_rgba.alpha_composite(halo_im)


def _get_baked_base_canvases(template_id: str) -> Tuple[Image.Image, Image.Image]:
    """Build & cache static front (RGBA) and back (RGB) graphics, emblems, boxes, and headers
    for ALL 12 Mini App templates (1..12) using exact 1000x624 coordinates & fs() sizing."""
    key = _norm_template_id(template_id)
    cached = _base_canvas_cache.get(key)
    if cached is not None:
        return cached

    CW, CH, _GAP, sx, sy, fs = _card_geom()
    is_tpl2 = False
    INK = (11, 15, 20, 255)
    TEAL = (11, 79, 100, 255)

    if key == "1":
        front_bg = _load_asset("template_1_front_clean.jpg")
        back_bg = _load_asset("template_1_back_clean.jpg")
        front = front_bg.resize((CW, CH), Image.Resampling.LANCZOS) if front_bg else Image.new("RGBA", (CW, CH), (188, 238, 214, 255))
        back = back_bg.resize((CW, CH), Image.Resampling.LANCZOS) if back_bg else Image.new("RGBA", (CW, CH), (179, 224, 206, 255))
    elif key == "12":
        front_bg = _load_asset("template_12_front_clean.jpg") or _load_asset("template_1_front_clean.jpg")
        back_bg = _load_asset("template_12_back_clean.jpg") or _load_asset("template_1_back_clean.jpg")
        front = front_bg.resize((CW, CH), Image.Resampling.LANCZOS) if front_bg else Image.new("RGBA", (CW, CH), (186, 237, 226, 255))
        back = back_bg.resize((CW, CH), Image.Resampling.LANCZOS) if back_bg else Image.new("RGBA", (CW, CH), (196, 238, 223, 255))
    else:
        pal = _ALL_12_TEMPLATE_PALS.get(key, _ALL_12_TEMPLATE_PALS["1"])
        mf = _load_asset("master_front_art.jpg") or _load_asset("template_1_front_clean.jpg")
        mb = _load_asset("master_back_art.jpg") or _load_asset("template_1_back_clean.jpg")
        front = _build_tinted_master_bg(mf, pal, CW, CH, is_back=False) if mf else Image.new("RGBA", (CW, CH), (188, 238, 214, 255))
        back = _build_tinted_master_bg(mb, pal, CW, CH, is_back=True) if mb else Image.new("RGBA", (CW, CH), (179, 224, 206, 255))

    star_im = _load_asset("star_watermark_v411.png")
    if star_im is not None:
        sw_px = int(round(sx(336)))
        sh_px = int(round(sy(336)))
        st_r = star_im.resize((sw_px, sh_px), Image.Resampling.LANCZOS)
        r_ch, g_ch, b_ch, a_ch = st_r.split()
        if is_tpl2:
            r_ch = r_ch.point(lambda p: int(min(255, 195 + p * 0.24)))
            g_ch = g_ch.point(lambda p: int(min(255, 222 + p * 0.13)))
            b_ch = b_ch.point(lambda p: int(min(255, 212 + p * 0.17)))
        a_ch = a_ch.point(lambda p: int(p * (0.34 if is_tpl2 else 0.20)))
        st_r = Image.merge("RGBA", (r_ch, g_ch, b_ch, a_ch))
        st_x = int(round(sx(811) - sw_px * 0.5))
        st_y = int(round(sy(315) - sh_px * 0.5))
        front.alpha_composite(st_r, (st_x, st_y))

    flag_im = _load_asset("flag_et.png")
    if flag_im is not None:
        front.alpha_composite(
            flag_im.resize((int(round(sx(142))), int(round(sy(74.5)))), Image.Resampling.LANCZOS),
            (int(round(sx(62))), int(round(sy(19.5)))),
        )

    nid_im = _load_asset("nid_logo.png")
    if nid_im is not None:
        r_nid = sx(38)
        nr = int(round(r_nid * 1.92))
        nid_draw = _tint_rgba(nid_im, (15, 95, 107), strength=0.72) if is_tpl2 else nid_im
        front.alpha_composite(
            nid_draw.resize((nr, nr), Image.Resampling.LANCZOS),
            (int(round(sx(774) - r_nid * 0.96)), int(round(sy(58) - r_nid * 0.96))),
        )

    # Fayda Amharic wordmark ("ፋይዳ") is composited dynamically in the active Field Label Color (#b87044 / #787b2e)

    df = ImageDraw.Draw(front)
    draw_text_fit(df, "ብሔራዊ መታወቂያ", sx(884), sy(50), fs(17.5), TEAL, bold=True, align="center", max_w=sx(166))
    draw_text_fit(df, "National ID", sx(884), sy(76), fs(21.5), TEAL, bold=True, align="center", max_w=sx(166))
    draw_text_fit(df, "የኢትዮጵያ ዲጂታል መታወቂያ ካርድ", sx(476), sy(54), fs(24), INK, bold=True, align="center", max_w=sx(520))
    draw_text_fit(df, "Ethiopian Digital ID Card", sx(476), sy(87), fs(26), INK, bold=True, align="center", max_w=sx(520))
    df.rounded_rectangle(
        [int(round(sx(450))), int(round(sy(469))), int(round(sx(450 + 269))), int(round(sy(469 + 107)))],
        radius=max(3, int(round(10.0 * (CW / 2400.0)))),
        fill=(255, 255, 255, 255),
    )

    back_rgb = back.convert("RGB")
    db = ImageDraw.Draw(back_rgb)
    db.rounded_rectangle(
        [int(round(sx(448))), int(round(sy(29))), int(round(sx(448 + 513))), int(round(sy(29 + 514)))],
        radius=max(4, int(round(12.0 * (CW / 2400.0)))),
        fill=(255, 255, 255),
    )
    db.rounded_rectangle(
        [int(round(sx(55))), int(round(sy(510))), int(round(sx(55 + 289))), int(round(sy(510 + 37)))],
        radius=max(3, int(round(7.0 * (CW / 2400.0)))),
        fill=(255, 255, 255),
    )
    db.line(
        [int(round(sx(110))), int(round(sy(515))), int(round(sx(110))), int(round(sy(542)))],
        fill=(136, 136, 136),
        width=max(1, int(round(1.5 * (CW / 2400.0)))),
    )
    _draw_text_canvas_maxw(
        back_rgb,
        "ይህ መታወቂያ ጠፍቶ ካገኛችሁት በአቅራቢያዎ ላለ ፖሊስ ጣቢያ ወይም ለተቋሙ ያስረክቡ። ለተጨማሪ 9779 ላይ ይደውሉ ወይም id.et/cardprint ይጎብኙ።",
        sx(55), sy(577), fs(12.2), (17, 24, 39), max_w=sx(692), bold=True,
    )
    _draw_text_canvas_maxw(
        back_rgb,
        "If lost and found, please return to nearby police station or to the institution. Call 9779 or visit id.et/cardprint for more.",
        sx(55), sy(597), fs(12.2), (17, 24, 39), max_w=sx(692), bold=True,
    )
    db.rounded_rectangle(
        [int(round(sx(764))), int(round(sy(564))), int(round(sx(764 + 200))), int(round(sy(564 + 36)))],
        radius=max(3, int(round(7.0 * (CW / 2400.0)))),
        fill=(255, 255, 255),
    )

    if len(_base_canvas_cache) >= 6:
        _base_canvas_cache.clear()
    _base_canvas_cache[key] = (front, back_rgb)
    return front, back_rgb


def _fmt_lbl(labels: Dict[str, Dict[str, str]], key: str, default_am: str, default_en: str) -> str:
    entry = labels.get(key) if isinstance(labels, dict) else None
    am = str((entry or {}).get("am") or default_am).strip()
    en = str((entry or {}).get("en") or default_en).strip()
    if am and en:
        return f"{am} | {en}"
    return am or en


def render_id_card_pair(
    fields: Dict[str, str],
    portrait: Optional[Image.Image],
    qr_img: Optional[Image.Image],
    template_id: str = "1",
    mode: str = "color",
    return_meta: bool = False,
    labels: Optional[Dict[str, Dict[str, str]]] = None,
    label_color: str = "",
    white_halo: bool = False,
):
    CW, CH, GAP, sx, sy, fs = _card_geom()

    is_tpl2 = str(template_id).strip() == "2"
    INK = (11, 15, 20, 255)
    INK_RGB = (11, 15, 20)
    default_lc_rgb = (184, 112, 68)
    OLIVE_RGB = _parse_hex_rgb(label_color, default_lc_rgb)
    OLIVE = (OLIVE_RGB[0], OLIVE_RGB[1], OLIVE_RGB[2], 255)
    lbls = labels or {}

    front_base, back_base = _get_baked_base_canvases(template_id)
    front = front_base.copy()
    back = back_base.copy()
    df = ImageDraw.Draw(front)
    db = ImageDraw.Draw(back)

    iss_entry = lbls.get("date_of_issue") if isinstance(lbls, dict) else None
    iss_am_lbl = str((iss_entry or {}).get("am") or "የተሰጠበት ቀን").rstrip(":") + ":"
    iss_en_lbl = str((iss_entry or {}).get("en") or "Date of issue").rstrip(":") + ":"
    _draw_vertical_issue_strip(
        front,
        iss_am_lbl,
        fields.get("date_of_issue_eth", ""),
        iss_en_lbl,
        fields.get("date_of_issue", ""),
        OLIVE,
        INK,
        sx,
        sy,
        fs,
    )

    if white_halo:
        _draw_white_photo_halo(front, sx, sy)

    cutout_mode = "none"
    t_cut0 = time.perf_counter()
    if portrait is not None:
        p_cut, cutout_mode = cutout_portrait_with_mode(portrait)
        p_ready = _enhance_and_trim_portrait(p_cut, bw=(mode.lower() == "bw"))
        _paste_portrait_bottom_contain(front, p_ready, int(round(sx(58))), int(round(sy(120))), int(round(sx(316))), int(round(sy(456))))
        _paste_portrait_bottom_contain(front, p_ready, int(round(sx(822))), int(round(sy(454))), int(round(sx(98))), int(round(sy(122))))
    cutout_ms = int((time.perf_counter() - t_cut0) * 1000)

    # Fayda Amharic logo ("ፋይዳ") tinted to exact Field Label Color (#b87044 / #787b2e)
    fw_tinted = _get_tinted_fayda_wordmark(OLIVE_RGB, int(round(sx(156))), int(round(sy(62))))
    if fw_tinted is not None:
        front.alpha_composite(fw_tinted, (int(round(sx(791))), int(round(sy(382)))))

    # FRONT: Labels + Values at EXACT Mini App app.js 1000x624 coordinates & fs() sizes
    draw_text_fit(df, _fmt_lbl(lbls, "full_name", "ሙሉ ስም", "Full Name"), sx(398), sy(152), fs(20), OLIVE, bold=True, max_w=sx(520))
    draw_text_fit(df, fields.get("full_name_am", ""), sx(398), sy(187), fs(25), INK, bold=True, max_w=sx(520))
    draw_text_fit(df, fields.get("full_name_en", ""), sx(398), sy(222), fs(26), INK, bold=True, max_w=sx(520))

    draw_text_fit(df, _fmt_lbl(lbls, "date_of_birth", "የትውልድ ቀን", "Date of Birth"), sx(398), sy(258), fs(20), OLIVE, bold=True, max_w=sx(420))
    dob_txt = " | ".join([x for x in [fields.get("date_of_birth_eth", ""), fields.get("date_of_birth", "")] if x])
    draw_text_fit(df, dob_txt, sx(398), sy(293), fs(25.5), INK, bold=True, max_w=sx(420))

    draw_text_fit(df, _fmt_lbl(lbls, "sex", "ጾታ", "Sex"), sx(398), sy(326), fs(20), OLIVE, bold=True, max_w=sx(320))
    sex_txt = " | ".join([x for x in [fields.get("sex_am", ""), fields.get("sex", "")] if x])
    draw_text_fit(df, sex_txt, sx(398), sy(359), fs(26), INK, bold=True, max_w=sx(320))

    draw_text_fit(df, _fmt_lbl(lbls, "date_of_expiry", "የሚያበቃበት ቀን", "Date of Expiry"), sx(398), sy(397), fs(20), OLIVE, bold=True, max_w=sx(420))
    exp_txt = " | ".join([x for x in [fields.get("expiry_date_eth", ""), fields.get("expiry_date", "")] if x])
    draw_text_fit(df, exp_txt, sx(398), sy(430), fs(25.5), INK, bold=True, max_w=sx(420))

    fan_lbl_entry = lbls.get("fan_number") if isinstance(lbls, dict) else None
    fan_am_parts = str((fan_lbl_entry or {}).get("am") or "ካርድ ቁጥር").split()
    draw_text_fit(df, fan_am_parts[0] if len(fan_am_parts) >= 1 else "ካርድ", sx(397), sy(501), fs(22), OLIVE, bold=True, max_w=sx(46))
    draw_text_fit(df, fan_am_parts[1] if len(fan_am_parts) >= 2 else "ቁጥር", sx(397), sy(529), fs(22), OLIVE, bold=True, max_w=sx(46))
    draw_text_fit(df, str((fan_lbl_entry or {}).get("en") or "FAN"), sx(397), sy(557), fs(22), OLIVE, bold=True, max_w=sx(46))

    fan_raw = re.sub(r"\D", "", fields.get("fan_number", "")) or "0000000000000000"
    fan_disp = " ".join(fan_raw[i : i + 4] for i in range(0, len(fan_raw), 4))
    _draw_justified_text(df, fan_disp, sx(462), sy(493), sx(246), fs(20.5), INK, bold=True)
    draw_code128b(df, fan_raw, int(round(sx(462))), int(round(sy(504))), int(round(sx(246))), int(round(sy(64))), fill=INK)

    # BACK: Labels + Values at EXACT Mini App app.js 1000x624 coordinates & fs() sizes
    draw_text_fit(db, _fmt_lbl(lbls, "phone_number", "ስልክ", "Phone Number"), sx(55), sy(66), fs(21), OLIVE_RGB, bold=True, max_w=sx(384))
    draw_text_fit(db, fields.get("phone_number", ""), sx(55), sy(100), fs(29), INK_RGB, bold=True, max_w=sx(384))

    nat_entry = lbls.get("nationality") if isinstance(lbls, dict) else None
    nat_sub_am = str((nat_entry or {}).get("sub_am") or "በተገለጸው መሰረት").strip()
    nat_sub_en = str((nat_entry or {}).get("sub_en") or "Self Declared").strip()
    draw_text_fit(db, _fmt_lbl(lbls, "nationality", "ዜግነት", "Nationality"), sx(55), sy(134), fs(21), OLIVE_RGB, bold=True, max_w=sx(384))
    draw_text_fit(db, f"({nat_sub_am} | {nat_sub_en})", sx(55), sy(155), fs(15.5), OLIVE_RGB, bold=True, max_w=sx(384))
    nat_txt = f"{fields.get('nationality_am', 'ኢትዮጵያዊ')} | {fields.get('nationality', 'Ethiopian')}"
    draw_text_fit(db, nat_txt, sx(55), sy(187), fs(27), INK_RGB, bold=True, max_w=sx(384))

    qx, qy, qw, qh = int(round(sx(467))), int(round(sy(48))), int(round(sx(477))), int(round(sy(476)))
    if qr_img is not None:
        back.paste(qr_img.convert("RGB").resize((qw, qh), Image.Resampling.NEAREST), (qx, qy))
    else:
        try:
            import qrcode
            qr = qrcode.QRCode(border=1)
            qr.add_data(fields.get("id_number") or fan_raw)
            qr.make(fit=True)
            qim = qr.make_image(fill_color="black", back_color="white").convert("RGB").resize((qw, qh), Image.Resampling.NEAREST)
            back.paste(qim, (qx, qy))
        except Exception:
            pass

    draw_text_fit(db, _fmt_lbl(lbls, "address", "አድራሻ", "Address"), sx(55), sy(224), fs(21), OLIVE_RGB, bold=True, max_w=sx(384))
    _draw_back_address_block(db, fields, INK_RGB, sx, sy)

    fin_entry = lbls.get("fin_number") if isinstance(lbls, dict) else None
    fin_am_full = str((fin_entry or {}).get("am") or "ፋይዳ ልዩ ቁጥር").strip()
    fin_am_top = fin_am_full.split()[0] if fin_am_full else "ፋይዳ"
    fin_am_bot = " ".join(fin_am_full.split()[1:]) if len(fin_am_full.split()) > 1 else "ልዩ ቁጥር"
    fin_en_lbl = str((fin_entry or {}).get("en") or "FIN").strip()
    draw_text_fit(db, fin_am_top, sx(82), sy(524), fs(10), INK_RGB, bold=True, align="center", max_w=sx(48))
    draw_text_fit(db, fin_am_bot, sx(82), sy(537), fs(10), INK_RGB, bold=True, align="center", max_w=sx(48))
    fin_digits = re.sub(r"\D", "", fields.get("id_number", ""))
    fin_disp = f"{fin_digits[:4]}-{fin_digits[4:8]}-{fin_digits[8:12]}" if len(fin_digits) == 12 else fields.get("id_number", "")
    draw_text_fit(db, f"{fin_en_lbl} {fin_disp}".strip(), sx(118), sy(536), fs(22), INK_RGB, bold=True, max_w=sx(218))

    sn_entry = lbls.get("serial_number") if isinstance(lbls, dict) else None
    sn_en_lbl = str((sn_entry or {}).get("en") or "SN").strip()
    draw_text_fit(db, f"{sn_en_lbl} :", sx(778), sy(588), fs(17), OLIVE_RGB, bold=True, max_w=sx(42))
    sn_val = fields.get("serial_number") or _make_sn(fan_raw, fields.get("id_number", ""))
    draw_text_fit(db, sn_val, sx(816), sy(589), fs(22), INK_RGB, bold=True, max_w=sx(140))

    pair = Image.new("RGB", (CW * 2 + GAP, CH), (255, 255, 255))
    pair.paste(front.convert("RGB"), (0, 0))
    pair.paste(back, (CW + GAP, 0))
    if return_meta:
        return pair, {"cutout_mode": cutout_mode, "cutout_ms": cutout_ms}
    return pair


def _warmup_on_startup():
    """Pre-discover fonts and bake Template #1 & #2 static canvases so the very first request is instant."""
    try:
        _discover_fonts()
        _get_baked_base_canvases("1")
        _get_baked_base_canvases("2")
    except Exception:
        pass


_warmup_on_startup()


# ---------------------------------------------------------------------------
# FastAPI Routes
# ---------------------------------------------------------------------------
@app.get("/")
@app.get("/health")
def health():
    fonts = _discover_fonts()
    return {
        "ok": True,
        "service": "fayda-render-api",
        "version": "2.4.9",
        "model": MODEL_NAME,
        "alpha_matting": ALPHA_MATTING,
        "post_process_mask": POST_PROCESS_MASK,
        "force_rembg": FORCE_REMBG,
        "render_card_png": True,
        "render_card_pack": True,
        "render_card_pack_tg": True,
        "render_card_pack_async": True,
        "render_card_pack_batch_async": True,
        "default_target_mb_per_pdf": 4,
        "exact_miniapp_layout": True,
        "coordinate_space": "1000x624",
        "pack_outputs": ["color_normal", "normal_grayscale", "a4_mirror_color", "a4_mirror_grayscale"],
        "ethiopic_font": bool(fonts.get("am_bold") or fonts.get("am_reg")),
        "cached_templates": sorted(_base_canvas_cache.keys()),
        "all_12_templates": True,
        "white_halo_supported": True,
        "scipy_fast_cutout": _scipy_bin_prop is not None,
        "pdfplumber_enabled": _pdfplumber is not None,
        "tesseract_enabled": bool(shutil.which("tesseract")),
        "tesseract_path": shutil.which("tesseract") or "",
    }


@app.post("/api/remove")
def api_remove(file: UploadFile = File(...), background_tasks: BackgroundTasks = None):
    raw = file.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        if not _render_lock.acquire(timeout=20):
            raise HTTPException(status_code=503, detail="Worker busy, please retry.")
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGBA")
            out, c_mode = cutout_portrait_with_mode(img)
            buf = io.BytesIO()
            out.save(buf, format="PNG", compress_level=1)
            res = buf.getvalue()
            del img, out, buf
            if background_tasks is not None:
                background_tasks.add_task(gc.collect)
            return Response(content=res, media_type="image/png", headers={"X-Cutout-Mode": c_mode})
        finally:
            _render_lock.release()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Strict JSON Extraction Schema & Coordinate-Aware PDF Reader (v2.2.7)
# ---------------------------------------------------------------------------
CARD_FIELD_LABELS: Dict[str, Dict[str, str]] = {
    "full_name": {"am": "ሙሉ ስም", "en": "Full Name"},
    "date_of_birth": {"am": "የትውልድ ቀን", "en": "Date of Birth"},
    "sex": {"am": "ጾታ", "en": "Sex"},
    "date_of_expiry": {"am": "የሚያበቃበት ቀን", "en": "Date of Expiry"},
    "date_of_issue": {"am": "የተሰጠበት ቀን", "en": "Date of issue"},
    "fan_number": {"am": "ካርድ ቁጥር", "en": "FAN"},
    "phone_number": {"am": "ስልክ", "en": "Phone Number"},
    "nationality": {
        "am": "ዜግነት",
        "en": "Nationality",
        "sub_am": "በተገለጸው መሰረት",
        "sub_en": "Self Declared",
    },
    "address": {"am": "አድራሻ", "en": "Address"},
    "fin_number": {"am": "ፋይዳ ልዩ ቁጥር", "en": "FIN"},
    "serial_number": {"am": "SN", "en": "SN"},
}


def build_empty_card_json(template_id: str = "1", mode: str = "color") -> Dict[str, object]:
    return {
        "schema_version": "fayda-card-json-v1",
        "template_id": "2" if str(template_id).strip() == "2" else "1",
        "mode": "bw" if str(mode).strip().lower() == "bw" else "color",
        "coordinate_space": {
            "width": 1000,
            "height": 624,
            "origin": "top-left",
            "scale": CARD_SCALE,
        },
        "layout_boxes_norm1000": LAYOUT_BOXES_NORM1000,
        "page_size_pt": {"width": 0.0, "height": 0.0},
        "labels": {k: dict(v) for k, v in CARD_FIELD_LABELS.items()},
        "values": {
            "full_name_am": "",
            "full_name_en": "",
            "date_of_birth_eth": "",
            "date_of_birth": "",
            "sex_am": "",
            "sex": "",
            "expiry_date_eth": "",
            "expiry_date": "",
            "date_of_issue_eth": "",
            "date_of_issue": "",
            "fan_number": "",
            "phone_number": "",
            "nationality_am": "ኢትዮጵያዊ",
            "nationality": "Ethiopian",
            "region_am": "",
            "region": "",
            "zone_am": "",
            "zone": "",
            "woreda_am": "",
            "woreda": "",
            "id_number": "",
            "serial_number": "",
        },
        "media": {
            "portrait_present": False,
            "qr_present": False,
            "source_type": "text_pdf",
        },
        "validation": {
            "missing_fields": [],
            "warnings": [],
        },
    }


def _collect_pdf_spans_with_coords(page) -> Tuple[str, float, float, List[Dict[str, object]]]:
    med = getattr(page, "mediabox", None)
    pw = float(getattr(med, "width", 595.0) or 595.0)
    ph = float(getattr(med, "height", 842.0) or 842.0)
    spans: List[Dict[str, object]] = []

    def _visitor(text: str, _cm, tm, _font_dict, _font_size):
        t = re.sub(r"\s+", " ", str(text or "")).strip()
        if not t:
            return
        x = float(tm[4]) if tm and len(tm) >= 6 else 0.0
        y = float(tm[5]) if tm and len(tm) >= 6 else 0.0
        spans.append({"text": t, "x": x, "y": y})

    try:
        txt = page.extract_text(visitor_text=_visitor) or ""
    except Exception:
        txt = page.extract_text() or ""

    spans.sort(key=lambda s: (-round(float(s["y"]) / 4.0), float(s["x"])))
    return txt, pw, ph, spans


def _is_efayda_card_image(img: Image.Image) -> bool:
    """Detect an already-rendered wide side-by-side eFayda card sheet (~2.35x to 3.85x aspect ratio)."""
    w, h = img.size
    if w < 900 or h < 280:
        return False
    ratio = w / max(1.0, float(h))
    return 2.35 <= ratio <= 3.85


def _is_qr_code_image(img: Image.Image) -> bool:
    """Detect a crisp black-and-white square QR matrix (prevents misclassifying logos or portraits as QR)."""
    w, h = img.size
    if w < 120 or h < 120:
        return False
    ratio = w / max(1.0, float(h))
    if not (0.88 <= ratio <= 1.14):
        return False
    small = img.convert("RGB").resize((64, 64), Image.Resampling.NEAREST)
    arr = np.asarray(small, dtype=np.int16)
    ch_span = arr.max(axis=2) - arr.min(axis=2)
    lum = arr.mean(axis=2)
    bw_ratio = float(((ch_span < 35) & ((lum < 65) | (lum > 195))).mean())
    dark_ratio = float(((ch_span < 35) & (lum < 65)).mean())
    light_ratio = float(((ch_span < 35) & (lum > 195)).mean())
    return bw_ratio >= 0.72 and 0.15 <= dark_ratio <= 0.78 and light_ratio >= 0.18


def _is_fayda_mini_card_composite(img: Image.Image) -> bool:
    """Detect a vertical 'FAYDA DIGITAL COPY' composite mini-card (blue/teal top banner + bottom barcode)
    so it is NEVER pasted as the citizen's portrait photo."""
    w, h = img.size
    if w < 120 or h < 160:
        return False
    small = img.convert("RGB").resize((96, 144), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.int16)
    # 1. Check for blue/teal header banner in the top 18% (R low, B/G elevated)
    top_band = arr[:26, :, :]
    blue_teal = ((top_band[:, :, 2] > 95) & (top_band[:, :, 0] < 95) & ((top_band[:, :, 2] - top_band[:, :, 0]) > 25)).mean()
    # 2. Check for white barcode box with strong horizontal transitions in the bottom 22%
    bot_band = arr[112:, 8:88, :].mean(axis=2)
    white_bot = float((bot_band > 215).mean())
    dark_bot = float((bot_band < 85).mean())
    horiz_edges = float((np.abs(np.diff(bot_band, axis=1)) > 55).mean())
    if float(blue_teal) >= 0.08 and (white_bot >= 0.35 or horiz_edges >= 0.08):
        return True
    if white_bot >= 0.45 and dark_bot >= 0.08 and horiz_edges >= 0.12:
        return True
    return False


def _crop_portrait_from_mini_card(img: Image.Image) -> Image.Image:
    """Last-resort fallback: if a PDF embeds ONLY the vertical FAYDA DIGITAL COPY card without a raw photo,
    crop the centered face/portrait window cleanly out of it."""
    w, h = img.size
    return img.crop((int(w * 0.22), int(h * 0.17), int(w * 0.78), int(h * 0.52)))


def classify_pdf_images(
    extracted_imgs: List[Image.Image],
) -> Tuple[Optional[Image.Image], Optional[Image.Image], Optional[Image.Image]]:
    """Classify PDF images into (sheet_img, portrait_img, qr_img), rejecting FAYDA DIGITAL COPY mini-cards."""
    sheet_img: Optional[Image.Image] = None
    qr_img: Optional[Image.Image] = None
    raw_portraits: List[Image.Image] = []
    mini_cards: List[Image.Image] = []

    for im in extracted_imgs:
        w, h = im.size
        if w < 60 or h < 60:
            continue
        if _is_efayda_card_image(im):
            if sheet_img is None or w * h > sheet_img.size[0] * sheet_img.size[1]:
                sheet_img = im
            continue
        if _is_qr_code_image(im):
            if qr_img is None or w * h > qr_img.size[0] * qr_img.size[1]:
                qr_img = im
            continue
        ratio = w / max(1.0, float(h))
        if 0.50 <= ratio <= 1.05 and h >= 110:
            if _is_fayda_mini_card_composite(im):
                mini_cards.append(im)
            else:
                raw_portraits.append(im)

    portrait_img: Optional[Image.Image] = None
    if raw_portraits:
        # Prefer genuine passport-ratio photos (~0.70–0.86) with highest resolution
        def _score(im: Image.Image) -> float:
            w, h = im.size
            r = w / max(1.0, float(h))
            aspect_penalty = abs(r - 0.78) * 1.5
            return (w * h) / (1.0 + aspect_penalty)

        portrait_img = max(raw_portraits, key=_score)
    elif mini_cards:
        best_mini = max(mini_cards, key=lambda im: im.size[0] * im.size[1])
        portrait_img = _crop_portrait_from_mini_card(best_mini)

    return sheet_img, portrait_img, qr_img


# ---------------------------------------------------------------------------
# Official eFayda A4 PDF Extractor (v2.2.8):
#   1) Strips FAYDA_LOCK_V1 1pt anti-scraping decoy layer via char size >= 3.0
#   2) Reads exact A4 demographic boxes (595.28 x 841.89 pt, normalized 0..1)
#   3) Extracts top-level XObjects directly (/Im1 portrait, /Im2 QR, /fzImg0, /fzImg1)
#   4) Runs fast targeted Tesseract OCR (~120 ms) on 3 exact clean crops of fzImg0/fzImg1:
#        - fzImg0_expiry: (0.115, 0.768, 0.560, 0.804) -> DD/MM/YYYY | YYYY/MM/DD
#        - fzImg0_issue:  (0.875, 0.175, 0.938, 0.505) rotated -90 deg CW -> YYYY/MM/DD | YYYY/Mon/DD
#        - fzImg1_fin:    (0.580, 0.648, 0.925, 0.688) -> FIN #### #### ####
# ---------------------------------------------------------------------------
EFAYDA_A4_ZONES_NORM: Dict[str, Tuple[float, float, float, float]] = {
    "fcn":         (0.080, 0.264, 0.275, 0.292),
    "full_name":   (0.272, 0.256, 0.610, 0.294),
    "dob":         (0.088, 0.330, 0.332, 0.362),
    "sex":         (0.088, 0.371, 0.332, 0.402),
    "nationality": (0.088, 0.409, 0.332, 0.440),
    "phone":       (0.088, 0.448, 0.332, 0.474),
    "region":      (0.334, 0.330, 0.610, 0.362),
    "zone":        (0.334, 0.371, 0.610, 0.402),
    "woreda":      (0.334, 0.409, 0.610, 0.440),
}

EFAYDA_MINI_CARD_OCR_BOXES: Dict[str, Tuple[float, float, float, float]] = {
    "fzImg0_expiry": (0.115, 0.768, 0.560, 0.804),
    "fzImg0_issue":  (0.875, 0.175, 0.938, 0.505),  # rotated -90 deg (CW)
    "fzImg1_fin":    (0.580, 0.648, 0.925, 0.688),
}


def _decode_pdf_xobject_image(obj) -> Optional[Image.Image]:
    try:
        filt = obj.get("/Filter")
        if isinstance(filt, list) and filt:
            filt_name = str(filt[0])
        else:
            filt_name = str(filt or "")
        w = int(obj.get("/Width") or 0)
        h = int(obj.get("/Height") or 0)
        if w <= 0 or h <= 0:
            return None
        data = obj.get_data()
        if "DCTDecode" in filt_name or "JPXDecode" in filt_name:
            return Image.open(io.BytesIO(data)).convert("RGBA")
        cs = str(obj.get("/ColorSpace") or "")
        if "RGB" in cs and len(data) >= w * h * 3:
            return Image.frombytes("RGB", (w, h), data[: w * h * 3]).convert("RGBA")
        if "Gray" in cs and len(data) >= w * h:
            return Image.frombytes("L", (w, h), data[: w * h]).convert("RGBA")
        if len(data) >= w * h * 3:
            return Image.frombytes("RGB", (w, h), data[: w * h * 3]).convert("RGBA")
    except Exception:
        pass
    return None


def extract_pdf_assets_from_bytes(raw_pdf: bytes) -> Dict[str, object]:
    """Extract clean images directly from PDF XObjects without crashing on mismatched SMasks."""
    out: Dict[str, object] = {
        "extracted_imgs": [],
        "portrait": None,
        "qr": None,
        "fz_front": None,
        "fz_back": None,
        "sheet": None,
    }
    try:
        reader = _PdfReader(io.BytesIO(raw_pdf)) if _PdfReader is not None else __import__("pypdf").PdfReader(io.BytesIO(raw_pdf))
    except Exception:
        return out

    imgs: List[Image.Image] = []
    named: Dict[str, Image.Image] = {}
    for page in reader.pages:
        try:
            res = page.get("/Resources") or {}
            xobjs = res.get("/XObject") or {}
            if hasattr(xobjs, "get_object"):
                xobjs = xobjs.get_object()
            for xk, xref in xobjs.items():
                try:
                    xobj = xref.get_object()
                    if str(xobj.get("/Subtype") or "") != "/Image":
                        continue
                    im = _decode_pdf_xobject_image(xobj)
                    if im is not None:
                        imgs.append(im)
                        named[str(xk)] = im
                except Exception:
                    pass
        except Exception:
            pass

        if not imgs:
            try:
                for imf in getattr(page, "images", []):
                    try:
                        imgs.append(Image.open(io.BytesIO(imf.data)).convert("RGBA"))
                    except Exception:
                        pass
            except Exception:
                pass

    out["extracted_imgs"] = imgs
    if "/fzImg0" in named and "/fzImg1" in named:
        out["fz_front"] = named["/fzImg0"]
        out["fz_back"] = named["/fzImg1"]
    else:
        tall_cards = [im for im in imgs if im.size[0] >= 1000 and im.size[1] >= 1600 and _is_fayda_mini_card_composite(im)]
        if len(tall_cards) >= 2:
            out["fz_front"] = tall_cards[0]
            out["fz_back"] = tall_cards[1]

    sheet_img, portrait, qr_img = classify_pdf_images(imgs)
    if "/Im1" in named and not _is_fayda_mini_card_composite(named["/Im1"]) and not _is_qr_code_image(named["/Im1"]):
        im1 = named["/Im1"]
        r1 = im1.size[0] / max(1.0, float(im1.size[1]))
        if 0.55 <= r1 <= 1.05 and im1.size[1] >= 120:
            portrait = im1
    if "/Im2" in named and _is_qr_code_image(named["/Im2"]):
        qr_img = named["/Im2"]

    out["sheet"] = sheet_img
    out["portrait"] = portrait
    out["qr"] = qr_img
    return out


def _run_tesseract_png(png_bytes: bytes, whitelist: str, psm: str = "7", timeout_s: int = 15) -> str:
    cmd = [
        "tesseract",
        "stdin",
        "stdout",
        "--psm",
        psm,
        "-l",
        "eng",
        "-c",
        f"tessedit_char_whitelist={whitelist}",
    ]
    res = subprocess.run(cmd, input=png_bytes, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout_s)
    if res.returncode == 0:
        return re.sub(r"\s+", " ", res.stdout.decode("utf-8", errors="ignore")).strip()
    return ""


def _ocr_crop_line(
    crop: Image.Image,
    whitelist: str = "0123456789/|ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz:- ",
    validator=None,
) -> str:
    """Robust Tesseract OCR tuned for Render Free (0.1 vCPU): 15s timeout, adaptive threshold + gray fallback, multi-PSM."""
    if not shutil.which("tesseract"):
        return ""
    try:
        g = crop.convert("L")
        arr = np.asarray(g, dtype=np.uint8)
        p5 = float(np.percentile(arr, 5))
        p85 = float(np.percentile(arr, 85))
        dyn_thr = int(max(115, min(195, p5 + (p85 - p5) * 0.56)))

        candidates = [
            (np.where(arr < dyn_thr, 0, 255).astype(np.uint8), "7"),
            (np.where(arr < 165, 0, 255).astype(np.uint8), "6"),
            (arr, "7"),
        ]
        best = ""
        for mat, psm in candidates:
            padded = np.pad(mat, ((18, 18), (18, 18)), mode="constant", constant_values=255)
            prep = Image.fromarray(padded, "L")
            if prep.size[1] < 90:
                prep = prep.resize((prep.size[0] * 2, prep.size[1] * 2), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            prep.save(buf, format="PNG")
            txt = _run_tesseract_png(buf.getvalue(), whitelist, psm=psm, timeout_s=15)
            if txt:
                if not best:
                    best = txt
                if validator is None or validator(txt):
                    return txt
        return best
    except Exception:
        return ""


def _extract_mini_card_ocr_fields(fz_front: Optional[Image.Image], fz_back: Optional[Image.Image]) -> Dict[str, str]:
    """Read Date of Expiry, Date of Issue (from fzImg0), and FIN (from fzImg1) with robust crop + multi-PSM OCR."""
    found: Dict[str, str] = {}
    if not shutil.which("tesseract"):
        return found

    date_pat = re.compile(r"\b(?:20\d{2}/(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|\d{1,2})/\d{1,2}|\d{1,2}/\d{1,2}/20\d{2})\b", re.I)

    def _has_date(s: str) -> bool:
        return bool(date_pat.search(s))

    def _has_12_digits(s: str) -> bool:
        c = s.replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1").replace("|", "1")
        return len(re.sub(r"\D", "", c)) >= 12

    if fz_front is not None:
        w, h = fz_front.size
        wl_dt = "0123456789/|ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz "
        exp_txt = ""
        for bx in (EFAYDA_MINI_CARD_OCR_BOXES["fzImg0_expiry"], (0.100, 0.758, 0.585, 0.815)):
            crop = fz_front.crop((int(w * bx[0]), int(h * bx[1]), int(w * bx[2]), int(h * bx[3])))
            exp_txt = _ocr_crop_line(crop, wl_dt, validator=_has_date)
            del crop
            if _has_date(exp_txt):
                break
        if exp_txt:
            m_ec_dmy = re.search(r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b", exp_txt)
            all_ymd = re.findall(r"\b(20\d{2}/(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|\d{1,2})/\d{1,2})\b", exp_txt, re.I)
            all_ymd.sort(key=_extract_year)
            if m_ec_dmy:
                found["expiry_date_eth"] = f"{m_ec_dmy.group(3)}/{int(m_ec_dmy.group(2)):02d}/{int(m_ec_dmy.group(1)):02d}"
            elif len(all_ymd) >= 2:
                found["expiry_date_eth"] = all_ymd[0]
            if all_ymd:
                found["expiry_date"] = _fmt_gc_date(all_ymd[-1])

        iss_txt = ""
        for bi in (EFAYDA_MINI_CARD_OCR_BOXES["fzImg0_issue"], (0.865, 0.155, 0.948, 0.525)):
            crop = fz_front.crop((int(w * bi[0]), int(h * bi[1]), int(w * bi[2]), int(h * bi[3]))).rotate(-90, expand=True)
            iss_txt = _ocr_crop_line(crop, wl_dt, validator=_has_date)
            del crop
            if _has_date(iss_txt):
                break
        if iss_txt:
            all_d = date_pat.findall(iss_txt)
            if len(all_d) >= 2:
                all_d.sort(key=_extract_year)
                m_dmy = re.match(r"^(\d{1,2})/(\d{1,2})/(20\d{2})$", all_d[0])
                found["date_of_issue_eth"] = (
                    f"{m_dmy.group(3)}/{int(m_dmy.group(2)):02d}/{int(m_dmy.group(1)):02d}" if m_dmy else all_d[0]
                )
                found["date_of_issue"] = _fmt_gc_date(all_d[-1])
            elif len(all_d) == 1:
                found["date_of_issue"] = _fmt_gc_date(all_d[0])

    if fz_back is not None:
        w, h = fz_back.size
        wl_fin = "0123456789FINOolI| -"
        fin_txt = ""
        for bf in (EFAYDA_MINI_CARD_OCR_BOXES["fzImg1_fin"], (0.555, 0.638, 0.945, 0.698)):
            crop = fz_back.crop((int(w * bf[0]), int(h * bf[1]), int(w * bf[2]), int(h * bf[3])))
            fin_txt = _ocr_crop_line(crop, wl_fin, validator=_has_12_digits)
            del crop
            if _has_12_digits(fin_txt):
                break
        if fin_txt:
            cleaned = fin_txt.replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1").replace("|", "1")
            m_fin = re.search(r"(\d{4})\s*[\- ]?\s*(\d{4})\s*[\- ]?\s*(\d{4})", cleaned)
            d12 = "".join(m_fin.groups()) if m_fin else re.sub(r"\D", "", cleaned)[-12:]
            if len(d12) == 12 and d12 not in _DEMO_FINS:
                found["id_number"] = f"{d12[:4]}-{d12[4:8]}-{d12[8:12]}"

    return found


def extract_efayda_a4_pdfplumber(raw_pdf: bytes) -> Tuple[Dict[str, str], str, float, float, int, str]:
    """Extract clean left/middle demographic values from official eFayda A4 PDF using pdfplumber,
    filtering out all FAYDA_LOCK_V1 decoy characters (size < 3.0 pt)."""
    vals: Dict[str, str] = {}
    if _pdfplumber is None:
        return vals, "", 595.28, 841.89, 0, "pdfplumber not installed"

    try:
        with _pdfplumber.open(io.BytesIO(raw_pdf)) as pdf:
            if not pdf.pages:
                return vals, "", 595.28, 841.89, 0, "empty pdf"
            page = pdf.pages[0]
            page_w = float(page.width or 595.28)
            page_h = float(page.height or 841.89)
            decoy_count = sum(1 for c in page.chars if float(c.get("size", 0)) < 3.0)
            clean_page = page.filter(lambda obj: obj.get("object_type") != "char" or float(obj.get("size", 0)) >= 3.0)
            clean_full_text = clean_page.extract_text() or ""

            def _zone_lines(zone_key: str) -> List[str]:
                x0f, y0f, x1f, y1f = EFAYDA_A4_ZONES_NORM[zone_key]
                cropped = clean_page.within_bbox((x0f * page_w, y0f * page_h, x1f * page_w, y1f * page_h))
                txt_z = cropped.extract_text() or ""
                return [re.sub(r"\s+", " ", ln).strip() for ln in txt_z.splitlines() if ln.strip()]

            # 1. FCN / FAN
            fcn_lns = _zone_lines("fcn")
            m_fcn = re.search(r"(\d{16})", re.sub(r"[^\d]", "", " ".join(fcn_lns)))
            if m_fcn and m_fcn.group(1) not in _DEMO_FANS:
                vals["fan_number"] = m_fcn.group(1)

            # 2. Full Name (AM / EN)
            for ln in _zone_lines("full_name"):
                if _SKIP_FIELD_RE.search(ln):
                    continue
                if _has_ethiopic(ln) and not vals.get("full_name_am"):
                    vals["full_name_am"] = ln
                elif not _has_ethiopic(ln) and re.match(r"^[A-Za-z][A-Za-z\s'\-]{2,60}$", ln) and not vals.get("full_name_en"):
                    vals["full_name_en"] = ln

            # 3. Date of Birth (EC / GC)
            for ln in _zone_lines("dob"):
                if re.match(r"^\d{1,2}/\d{1,2}/(?:19|20)\d{2}$", ln) and not vals.get("date_of_birth_eth"):
                    vals["date_of_birth_eth"] = ln
                elif re.match(r"^(?:19|20)\d{2}/(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|\d{1,2})/\d{1,2}$", ln, re.I) and not vals.get("date_of_birth"):
                    vals["date_of_birth"] = _fmt_gc_date(ln)

            # 4. Sex (AM / EN)
            for ln in _zone_lines("sex"):
                if re.search(r"ሴት|Female", ln, re.I):
                    vals["sex_am"] = "ሴት"
                    vals["sex"] = "Female"
                elif re.search(r"ወንድ|Male", ln, re.I):
                    vals["sex_am"] = "ወንድ"
                    vals["sex"] = "Male"

            # 5. Nationality (AM / EN)
            for ln in _zone_lines("nationality"):
                if _SKIP_FIELD_RE.search(ln):
                    continue
                if _has_ethiopic(ln) and not vals.get("nationality_am"):
                    vals["nationality_am"] = ln
                elif not _has_ethiopic(ln) and re.match(r"^[A-Za-z\s\-]{3,35}$", ln) and not vals.get("nationality"):
                    vals["nationality"] = ln

            # 6. Phone Number (never shadow page_h!)
            ph_txt = " ".join(_zone_lines("phone"))
            m_ph = re.search(r"(?:\+?251|0)([79]\d{8})", ph_txt)
            if m_ph:
                phone_val = "0" + m_ph.group(1)
                if phone_val not in _DEMO_PHONES:
                    vals["phone_number"] = phone_val

            # 7. Address: Region, Zone/Subcity, Woreda (AM + EN)
            for zkey, am_k, en_k in [
                ("region", "region_am", "region"),
                ("zone", "zone_am", "zone"),
                ("woreda", "woreda_am", "woreda"),
            ]:
                for ln in _zone_lines(zkey):
                    if _SKIP_FIELD_RE.search(ln):
                        continue
                    if _has_ethiopic(ln) and not vals.get(am_k):
                        vals[am_k] = ln
                    elif not _has_ethiopic(ln) and re.match(r"^[A-Za-z0-9\s\-–—',.]+$", ln) and not vals.get(en_k):
                        vals[en_k] = ln

            return vals, clean_full_text, page_w, page_h, decoy_count, ""
    except Exception as exc:
        return vals, "", 595.28, 841.89, 0, f"{type(exc).__name__}: {exc}"


def extract_fayda_json_from_bytes(
    raw_pdf: bytes,
    template_id: str = "1",
    mode: str = "color",
    assets: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Master Stage 1 extractor: pdfplumber clean A4 zones + fzImg0/fzImg1 crop OCR + pypdf fallback."""
    if assets is None:
        assets = extract_pdf_assets_from_bytes(raw_pdf)

    doc = build_empty_card_json(template_id=template_id, mode=mode)
    values: Dict[str, str] = doc["values"]  # type: ignore[assignment]
    media: Dict[str, object] = doc["media"]  # type: ignore[assignment]
    validation: Dict[str, object] = doc["validation"]  # type: ignore[assignment]
    warnings: List[str] = validation["warnings"]  # type: ignore[assignment]

    z_vals, clean_text, page_w, page_h, decoy_cnt, z_err = extract_efayda_a4_pdfplumber(raw_pdf)
    doc["page_size_pt"] = {"width": round(page_w, 2), "height": round(page_h, 2)}
    if z_err:
        warnings.append(f"pdfplumber warning: {z_err}")
    if decoy_cnt > 0:
        warnings.append(f"Filtered {decoy_cnt} anti-scraping decoy characters (<3pt).")

    for k, v in z_vals.items():
        if v and k in values:
            values[k] = v

    # General parser over clean_text (only fills fields not already found in exact A4 zones)
    if clean_text:
        p_clean = parse_fayda_pdf_text(clean_text)
        for k, v in p_clean.items():
            if v and k in values and not values.get(k):
                values[k] = v

    # Targeted Tesseract OCR on fzImg0 (Expiry + Issue) & fzImg1 (FIN)
    fz_front = assets.get("fz_front")
    fz_back = assets.get("fz_back")
    if fz_front is not None or fz_back is not None:
        ocr_vals = _extract_mini_card_ocr_fields(fz_front, fz_back)  # type: ignore[arg-type]
        for k, v in ocr_vals.items():
            if v and k in values and not values.get(k):
                values[k] = v
        if not shutil.which("tesseract") and (not values.get("id_number") or not values.get("expiry_date")):
            warnings.append("FIN / Issue / Expiry live inside fzImg0/fzImg1 images; install tesseract-ocr to read them.")

    # Fallback to pypdf text extraction only if pdfplumber yielded nothing
    if not clean_text:
        try:
            reader = _PdfReader(io.BytesIO(raw_pdf)) if _PdfReader is not None else __import__("pypdf").PdfReader(io.BytesIO(raw_pdf))
            pypdf_txt = "\n".join((p.extract_text() or "") for p in reader.pages)
            p_fb = parse_fayda_pdf_text(pypdf_txt)
            for k, v in p_fb.items():
                if v and k in values and not values.get(k):
                    values[k] = v
            clean_text = pypdf_txt
        except Exception as exc:
            warnings.append(f"pypdf text fallback skipped ({type(exc).__name__}).")

    media["portrait_present"] = assets.get("portrait") is not None
    media["qr_present"] = assets.get("qr") is not None
    if assets.get("sheet") is not None:
        media["source_type"] = "card_sheet"
    elif fz_front is not None and fz_back is not None:
        media["source_type"] = "efayda_a4_official_pdf"
    elif not clean_text.strip():
        media["source_type"] = "image_only_pdf"
        warnings.append("PDF has no selectable text layer.")
    else:
        media["source_type"] = "text_pdf"

    # Reconcile EC/GC pairs so single-date OCR hits never leak an EC year (e.g. 2019/Apr/16) into GC!
    iss_ec, iss_gc = _reconcile_ec_gc_pair(values.get("date_of_issue_eth", ""), values.get("date_of_issue", ""), min_gc_year=2023)
    exp_ec, exp_gc = _reconcile_ec_gc_pair(values.get("expiry_date_eth", ""), values.get("expiry_date", ""), min_gc_year=2031)
    values["date_of_issue_eth"], values["date_of_issue"] = iss_ec, iss_gc
    values["expiry_date_eth"], values["expiry_date"] = exp_ec, exp_gc

    # Fallback to today / today+8y (matching Mini App app.js) only if Issue or Expiry date was not readable
    now_dt = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=3)))
    if not values.get("date_of_issue"):
        values["date_of_issue"] = f"{now_dt.year}/{_MONTHS[now_dt.month - 1]}/{now_dt.day:02d}"
    if not values.get("date_of_issue_eth"):
        values["date_of_issue_eth"] = _gc_to_ec(now_dt.year, now_dt.month, now_dt.day)
    if not values.get("expiry_date"):
        values["expiry_date"] = f"{now_dt.year + 8}/{_MONTHS[now_dt.month - 1]}/{now_dt.day:02d}"
    if not values.get("expiry_date_eth"):
        values["expiry_date_eth"] = _gc_to_ec(now_dt.year + 8, now_dt.month, now_dt.day)

    return validate_card_json_for_render(doc)


def extract_fayda_json_from_pdf(
    reader,
    full_text: str,
    template_id: str = "1",
    mode: str = "color",
    portrait_present: bool = False,
    qr_present: bool = False,
    has_card_sheet: bool = False,
) -> Dict[str, object]:
    """Stage 1: Extract all labels, values, coordinate metadata, and media status into JSON before rendering."""
    doc = build_empty_card_json(template_id=template_id, mode=mode)
    values: Dict[str, str] = doc["values"]  # type: ignore[assignment]
    media: Dict[str, object] = doc["media"]  # type: ignore[assignment]
    validation: Dict[str, object] = doc["validation"]  # type: ignore[assignment]
    warnings: List[str] = validation["warnings"]  # type: ignore[assignment]

    all_spans: List[Dict[str, object]] = []
    for idx, page in enumerate(getattr(reader, "pages", [])):
        _t, pw, ph, sp = _collect_pdf_spans_with_coords(page)
        if idx == 0:
            doc["page_size_pt"] = {"width": round(pw, 2), "height": round(ph, 2)}
        all_spans.extend(sp)

    coord_lines: List[str] = []
    if all_spans:
        cur_y = None
        row_items: List[Tuple[float, str]] = []
        for sp in all_spans:
            y_bucket = round(float(sp["y"]) / 6.0)
            if cur_y is None or abs(y_bucket - cur_y) <= 1:
                row_items.append((float(sp["x"]), str(sp["text"])))
                cur_y = y_bucket if cur_y is None else cur_y
            else:
                row_items.sort(key=lambda item: item[0])
                coord_lines.append(" ".join(x[1] for x in row_items).strip())
                row_items = [(float(sp["x"]), str(sp["text"]))]
                cur_y = y_bucket
        if row_items:
            row_items.sort(key=lambda item: item[0])
            coord_lines.append(" ".join(x[1] for x in row_items).strip())

    merged_text = "\n".join([ln for ln in coord_lines if ln]) or str(full_text or "")
    parsed = parse_fayda_pdf_text(merged_text)
    if full_text and full_text != merged_text:
        fallback_parsed = parse_fayda_pdf_text(full_text)
        for k, v in fallback_parsed.items():
            if v and not parsed.get(k):
                parsed[k] = v

    for k in values.keys():
        if parsed.get(k):
            values[k] = parsed[k]

    media["portrait_present"] = bool(portrait_present)
    media["qr_present"] = bool(qr_present)
    if has_card_sheet:
        media["source_type"] = "card_sheet"
    elif not any(ln.strip() for ln in merged_text.splitlines()):
        media["source_type"] = "image_only_pdf"
        warnings.append("PDF has no selectable text layer; OCR or sheet passthrough required.")
    else:
        media["source_type"] = "text_pdf"

    return validate_card_json_for_render(doc)


def validate_card_json_for_render(card_json: Dict[str, object]) -> Dict[str, object]:
    """Stage 2: Validate and normalize all JSON labels, values, coordinates, media, and validation flags."""
    base = build_empty_card_json(
        template_id=str(card_json.get("template_id") or "1"),
        mode=str(card_json.get("mode") or "color"),
    )
    incoming = json.loads(json.dumps(card_json or {}))

    if isinstance(incoming.get("page_size_pt"), dict):
        base["page_size_pt"] = incoming["page_size_pt"]
    if isinstance(incoming.get("media"), dict):
        base["media"].update(incoming["media"])  # type: ignore[union-attr]

    # Merge labels ensuring every Amharic & English label pair exists
    inc_labels = incoming.get("labels") if isinstance(incoming.get("labels"), dict) else {}
    labels: Dict[str, Dict[str, str]] = base["labels"]  # type: ignore[assignment]
    for k, defaults in CARD_FIELD_LABELS.items():
        if isinstance(inc_labels.get(k), dict):
            for lk, lv in defaults.items():
                labels[k][lk] = str(inc_labels[k].get(lk) or lv).strip()

    # Merge & normalize values
    inc_vals = incoming.get("values") if isinstance(incoming.get("values"), dict) else {}
    vals: Dict[str, str] = base["values"]  # type: ignore[assignment]
    for k in vals.keys():
        if k in inc_vals and inc_vals[k] is not None:
            vals[k] = str(inc_vals[k]).strip()

    warns: List[str] = []
    if isinstance(incoming.get("validation"), dict) and isinstance(incoming["validation"].get("warnings"), list):
        warns.extend(str(w) for w in incoming["validation"]["warnings"] if str(w).strip())
    elif isinstance(incoming.get("warnings"), list):
        warns.extend(str(w) for w in incoming["warnings"] if str(w).strip())

    fan_digits = re.sub(r"\D", "", vals.get("fan_number", ""))
    if fan_digits and fan_digits not in _DEMO_FANS:
        vals["fan_number"] = fan_digits[:16]
    elif fan_digits in _DEMO_FANS:
        vals["fan_number"] = ""
        warns.append("Ignored demo placeholder FAN number.")
    else:
        warns.append("Missing FAN number in JSON payload.")

    fin_digits = re.sub(r"\D", "", vals.get("id_number", ""))
    if len(fin_digits) == 12 and fin_digits not in _DEMO_FINS:
        vals["id_number"] = f"{fin_digits[:4]}-{fin_digits[4:8]}-{fin_digits[8:12]}"
    elif fin_digits in _DEMO_FINS:
        vals["id_number"] = ""
        warns.append("Ignored demo placeholder FIN number.")

    phone_digits = re.sub(r"\D", "", vals.get("phone_number", ""))
    if len(phone_digits) >= 9 and phone_digits[-9:].startswith(("7", "9")):
        vals["phone_number"] = "0" + phone_digits[-9:]

    if vals.get("date_of_birth"):
        vals["date_of_birth"] = _fmt_gc_date(vals["date_of_birth"])
    if vals.get("expiry_date"):
        vals["expiry_date"] = _fmt_gc_date(vals["expiry_date"])
    if vals.get("date_of_issue"):
        vals["date_of_issue"] = _fmt_gc_date(vals["date_of_issue"])

    if not vals.get("nationality_am"):
        vals["nationality_am"] = "ኢትዮጵያዊ"
    if not vals.get("nationality"):
        vals["nationality"] = "Ethiopian"

    if not vals.get("serial_number"):
        vals["serial_number"] = _make_sn(vals.get("fan_number") or "0000000000000000")

    required_keys = [
        "full_name_am",
        "full_name_en",
        "date_of_birth_eth",
        "date_of_birth",
        "sex",
        "expiry_date",
        "fan_number",
        "phone_number",
        "id_number",
    ]
    missing = [k for k in required_keys if not str(vals.get(k) or "").strip()]
    base["validation"] = {
        "missing_fields": missing,
        "warnings": list(dict.fromkeys(warns)),
    }
    return base


def render_id_card_from_json(
    card_json: Dict[str, object],
    portrait: Optional[Image.Image],
    qr_img: Optional[Image.Image],
    template_id: Optional[str] = None,
    mode: Optional[str] = None,
    return_meta: bool = False,
    label_color: str = "",
    white_halo: bool = False,
):
    """Stage 3: Render ID card strictly from validated JSON (labels + values + 1024x644 coordinates)."""
    validated = validate_card_json_for_render(card_json)
    tpl = str(template_id if template_id is not None else validated.get("template_id") or "1")
    md = str(mode if mode is not None else validated.get("mode") or "color")
    return render_id_card_pair(
        validated["values"],  # type: ignore[arg-type]
        portrait,
        qr_img,
        template_id=tpl,
        mode=md,
        return_meta=return_meta,
        labels=validated["labels"],  # type: ignore[arg-type]
        label_color=label_color,
    )


def _render_from_efayda_card_image(
    card_img: Image.Image,
    template_id: str = "1",
    mode: str = "color",
    target_bytes: int = 4 * 1024 * 1024,
) -> Tuple[bytes, str]:
    """Preserve exact card positions & fields when input PDF is an already-rendered wide eFayda card sheet."""
    rgb = card_img.convert("RGB")
    w, h = rgb.size
    gap_est = int(round(w * 0.018))
    half_w = max(1, (w - gap_est) // 2)
    front_crop = rgb.crop((0, 0, half_w, h))
    back_crop = rgb.crop((min(w - 1, w - half_w), 0, w, h))

    S = CARD_SCALE
    CW, CH, GAP, _sx, _sy, _fs = _card_geom()
    front_out = front_crop.resize((CW, CH), Image.Resampling.LANCZOS)
    back_out = back_crop.resize((CW, CH), Image.Resampling.LANCZOS)

    is_tpl2 = str(template_id).strip() == "2"
    if is_tpl2:
        front_out = ImageEnhance.Brightness(front_out).enhance(1.03)
        back_out = ImageEnhance.Contrast(back_out).enhance(1.04)

    if str(mode).lower() == "bw":
        front_out = front_out.convert("L").convert("RGB")
        back_out = back_out.convert("L").convert("RGB")

    pair = Image.new("RGB", (CW * 2 + GAP, CH), (255, 255, 255))
    pair.paste(front_out, (0, 0))
    pair.paste(back_out, (CW + GAP, 0))
    out_bytes = encode_png_exact_target(pair, target_bytes)
    del front_crop, back_crop, front_out, back_out, pair
    return out_bytes, "card-sheet-passthrough"


@app.post("/api/render-card-png")
def api_render_card_png(
    file: UploadFile = File(...),
    template: str = Form("1"),
    mode: str = Form("color"),
    layout: str = Form("normal"),
    target_mb: float = Form(4.0),
    card_json_override: Optional[str] = Form(None),
    label_color: str = Form(""),
    white_halo: str = Form("0"),
    background_tasks: BackgroundTasks = None,
):
    t_req0 = time.perf_counter()
    raw = file.file.read()
    if not raw or not raw.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Valid Fayda PDF file required")
    try:
        assets = extract_pdf_assets_from_bytes(raw)
        extracted_imgs = assets.get("extracted_imgs") or []
        sheet_img = assets.get("sheet")
        portrait = assets.get("portrait")
        qr_img = assets.get("qr")

        if sheet_img is not None and not card_json_override:
            if not _render_lock.acquire(timeout=20):
                raise HTTPException(status_code=503, detail="Render worker busy, please retry.")
            try:
                target_bytes = int(max(1.0, min(25.0, float(target_mb or 4.0))) * 1024 * 1024)
                out_bytes, c_mode = _render_from_efayda_card_image(sheet_img, template_id=template, mode=mode, target_bytes=target_bytes)  # type: ignore[arg-type]
                total_ms = int((time.perf_counter() - t_req0) * 1000)
                del extracted_imgs, sheet_img
                if background_tasks is not None:
                    background_tasks.add_task(gc.collect)
                return Response(
                    content=out_bytes,
                    media_type="image/png",
                    headers={
                        "X-Render-Ms": str(total_ms),
                        "X-Cutout-Ms": "0",
                        "X-Cutout-Mode": c_mode,
                        "X-Card-Json-Schema": "fayda-card-json-v1",
                    },
                )
            finally:
                _render_lock.release()

        card_json = extract_fayda_json_from_bytes(
            raw,
            template_id=template,
            mode=mode,
            assets=assets,
        )
        if card_json_override:
            try:
                ov = json.loads(card_json_override)
                if isinstance(ov, dict):
                    if isinstance(ov.get("values"), dict):
                        card_json["values"].update(ov["values"])  # type: ignore[union-attr]
                    if isinstance(ov.get("labels"), dict):
                        card_json["labels"].update(ov["labels"])  # type: ignore[union-attr]
                    card_json = validate_card_json_for_render(card_json)
            except Exception:
                pass

        vals = card_json["values"]  # type: ignore[index]
        missing = card_json["validation"]["missing_fields"]  # type: ignore[index]
        populated_count = sum(1 for v in vals.values() if str(v or "").strip())

        if not _render_lock.acquire(timeout=20):
            raise HTTPException(status_code=503, detail="Render worker busy, please retry.")
        try:
            norm_mode = "bw" if str(mode).strip().lower() in ("bw", "grayscale", "gray") else "color"
            if str(layout).strip().lower() in ("a4_mirrored", "a4_mirror", "a4"):
                f_col, f_bw, b_rgb, meta = render_front_variants_and_back_from_json(card_json, portrait, qr_img, template_id=template, label_color=label_color)
                pair = build_a4_mirrored_sheet(f_bw if norm_mode == "bw" else f_col, b_rgb)
            else:
                pair, meta = render_id_card_from_json(card_json, portrait, qr_img, template_id=template, mode=norm_mode, return_meta=True, label_color=label_color)
            out_bytes = _encode_png_fast(pair, target_mb=float(target_mb or 0.0))
            total_ms = int((time.perf_counter() - t_req0) * 1000)
            del pair, extracted_imgs
            if background_tasks is not None:
                background_tasks.add_task(gc.collect)
            return Response(
                content=out_bytes,
                media_type="image/png",
                headers={
                    "X-Render-Ms": str(total_ms),
                    "X-Cutout-Ms": str(meta.get("cutout_ms", 0)),
                    "X-Cutout-Mode": str(meta.get("cutout_mode", "none")),
                    "X-Card-Json-Schema": "fayda-card-json-v1",
                    "X-Card-Json-Fields": str(populated_count),
                    "X-Card-Json-Missing": ",".join(missing)[:160],
                },
            )
        finally:
            _render_lock.release()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/extract-card-json")
def api_extract_card_json(
    file: UploadFile = File(...),
    template: str = Form("1"),
    mode: str = Form("color"),
):
    raw = file.file.read()
    if not raw or not raw.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Valid Fayda PDF file required")
    try:
        return extract_fayda_json_from_bytes(raw, template_id=template, mode=mode)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/render-card-json")
def api_render_card_json(
    card_json: str = Form(...),
    portrait_file: Optional[UploadFile] = File(None),
    qr_file: Optional[UploadFile] = File(None),
    template: Optional[str] = Form(None),
    mode: Optional[str] = Form(None),
    target_mb: float = Form(4.0),
    background_tasks: BackgroundTasks = None,
):
    """Render an ID card PNG directly from a validated fayda-card-json-v1 payload (+ optional portrait/QR)."""
    t_req0 = time.perf_counter()
    try:
        parsed_json = json.loads(card_json)
        if not isinstance(parsed_json, dict):
            raise HTTPException(status_code=400, detail="card_json must be a JSON object")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid card_json: {exc}") from exc

    portrait: Optional[Image.Image] = None
    qr_img: Optional[Image.Image] = None
    if portrait_file is not None:
        pb = portrait_file.file.read()
        if pb:
            portrait = Image.open(io.BytesIO(pb)).convert("RGBA")
    if qr_file is not None:
        qb = qr_file.file.read()
        if qb:
            qr_img = Image.open(io.BytesIO(qb)).convert("RGBA")

    validated = validate_card_json_for_render(parsed_json)
    missing = validated["validation"]["missing_fields"]  # type: ignore[index]
    populated_count = sum(1 for v in validated["values"].values() if str(v or "").strip())  # type: ignore[union-attr]

    if not _render_lock.acquire(timeout=20):
        raise HTTPException(status_code=503, detail="Render worker busy, please retry.")
    try:
        pair, meta = render_id_card_from_json(validated, portrait, qr_img, template_id=template, mode=mode, return_meta=True)
        target_bytes = int(max(1.0, min(25.0, float(target_mb or 4.0))) * 1024 * 1024)
        out_bytes = encode_png_exact_target(pair, target_bytes)
        total_ms = int((time.perf_counter() - t_req0) * 1000)
        del pair
        if background_tasks is not None:
            background_tasks.add_task(gc.collect)
        return Response(
            content=out_bytes,
            media_type="image/png",
            headers={
                "X-Render-Ms": str(total_ms),
                "X-Cutout-Ms": str(meta.get("cutout_ms", 0)),
                "X-Cutout-Mode": str(meta.get("cutout_mode", "none")),
                "X-Card-Json-Schema": "fayda-card-json-v1",
                "X-Card-Json-Fields": str(populated_count),
                "X-Card-Json-Missing": ",".join(missing)[:160],
            },
        )
    finally:
        _render_lock.release()


# ---------------------------------------------------------------------------
# Single-Pass 4-Output Renderer & Direct Telegram Delivery (v2.3.0)
#   1) color_normal         — Color Normal (side-by-side Front + Back)
#   2) normal_grayscale     — Normal Grayscale (side-by-side, portrait grayscale)
#   3) a4_mirror_color      — A4 Mirrored Color (300 DPI 2480x3508 PVC sheet)
#   4) a4_mirror_grayscale  — Grayscale A4 Mirrored (300 DPI 2480x3508 PVC sheet)
# ---------------------------------------------------------------------------
def _safe_file_stem(raw_name: str, fallback: str = "Fayda") -> str:
    s = re.sub(r"\.(?:pdf|png|jpe?g|zip)$", "", str(raw_name or "").strip(), flags=re.I)
    s = re.sub(r"[^A-Za-z0-9_\- ]+", " ", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return (s[:72] or fallback)


def _encode_png_fast(im: Image.Image, target_mb: float = 0.0) -> bytes:
    """Encode crisp lossless RGB PNG fast (compress_level=1); pad only when target_mb > 0."""
    if target_mb and target_mb > 0:
        target_bytes = int(round(max(1.0, min(40.0, float(target_mb))) * 1024 * 1024))
        return encode_png_exact_target(im, target_bytes)
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def build_a4_mirrored_sheet(front_rgb: Image.Image, back_rgb: Image.Image) -> Image.Image:
    """Build 300 DPI A4 Mirrored PVC heat-transfer sheet (2480x3508):
    Row 1 = Mirrored BACK on Left, Mirrored FRONT on Right + subtle PVC corner marks."""
    A4W, A4H = 2480, 3508
    cw, ch = front_rgb.size
    sheet = Image.new("RGB", (A4W, A4H), (255, 255, 255))
    pad_x, pad_top, pad_bot, col_gap = 120, 0, 110, 110
    max_card_w = (A4W - pad_x * 2 - col_gap) // 2
    avail_h = A4H - pad_top - pad_bot
    slot_step = avail_h // 5
    draw_h = min(int(round(max_card_w * (ch / max(1.0, float(cw))))), slot_step - 18)
    draw_w = int(round(draw_h * (cw / max(1.0, float(ch)))))
    total_row_w = draw_w * 2 + col_gap
    start_x = (A4W - total_row_w) // 2
    left_x = start_x
    right_x = start_x + draw_w + col_gap
    ry = 0

    d = ImageDraw.Draw(sheet)
    tick = 7
    mark = (203, 213, 225)
    for bx in (left_x, right_x):
        d.line([(bx - 3, ry + tick), (bx - 3, ry), (bx + tick, ry)], fill=mark, width=1)
        d.line([(bx + draw_w - tick, ry), (bx + draw_w + 3, ry), (bx + draw_w + 3, ry + tick)], fill=mark, width=1)
        d.line([(bx - 3, ry + draw_h - tick), (bx - 3, ry + draw_h + 2), (bx + tick, ry + draw_h + 2)], fill=mark, width=1)
        d.line([(bx + draw_w - tick, ry + draw_h + 2), (bx + draw_w + 3, ry + draw_h + 2), (bx + draw_w + 3, ry + draw_h - tick)], fill=mark, width=1)

    back_m = ImageOps.mirror(back_rgb).resize((draw_w, draw_h), Image.Resampling.BILINEAR)
    front_m = ImageOps.mirror(front_rgb).resize((draw_w, draw_h), Image.Resampling.BILINEAR)
    sheet.paste(back_m, (left_x, ry))
    sheet.paste(front_m, (right_x, ry))
    return sheet


def build_a4_multi_sheet(pairs: List[Tuple[Image.Image, Image.Image]], mirrored: bool = True) -> Image.Image:
    """Build 300 DPI A4 PVC sheet (2480x3508) with 1..5 ID cards stacked in Rows 1..5.
    mirrored=True: Mirrored BACK on Left, Mirrored FRONT on Right (PVC heat-transfer).
    mirrored=False: Normal FRONT on Left, Normal BACK on Right."""
    A4W, A4H = 2480, 3508
    sheet = Image.new("RGB", (A4W, A4H), (255, 255, 255))
    valid = [(f, b) for (f, b) in (pairs or [])[:5] if f is not None and b is not None]
    if not valid:
        return sheet
    cw, ch = valid[0][0].size
    pad_x, pad_top, pad_bot, col_gap = 120, 0, 110, 110
    max_card_w = (A4W - pad_x * 2 - col_gap) // 2
    avail_h = A4H - pad_top - pad_bot
    slot_step = avail_h // 5
    draw_h = min(int(round(max_card_w * (ch / max(1.0, float(cw))))), slot_step - 18)
    draw_w = int(round(draw_h * (cw / max(1.0, float(ch)))))
    total_row_w = draw_w * 2 + col_gap
    start_x = (A4W - total_row_w) // 2
    left_x = start_x
    right_x = start_x + draw_w + col_gap

    d = ImageDraw.Draw(sheet)
    tick = 7
    mark = (203, 213, 225)
    for row_idx, (front_rgb, back_rgb) in enumerate(valid):
        ry = pad_top + row_idx * slot_step
        for bx in (left_x, right_x):
            d.line([(bx - 3, ry + tick), (bx - 3, ry), (bx + tick, ry)], fill=mark, width=1)
            d.line([(bx + draw_w - tick, ry), (bx + draw_w + 3, ry), (bx + draw_w + 3, ry + tick)], fill=mark, width=1)
            d.line([(bx - 3, ry + draw_h - tick), (bx - 3, ry + draw_h + 2), (bx + tick, ry + draw_h + 2)], fill=mark, width=1)
            d.line([(bx + draw_w - tick, ry + draw_h + 2), (bx + draw_w + 3, ry + draw_h + 2), (bx + draw_w + 3, ry + draw_h - tick)], fill=mark, width=1)
        if mirrored:
            left_im = ImageOps.mirror(back_rgb).resize((draw_w, draw_h), Image.Resampling.BILINEAR)
            right_im = ImageOps.mirror(front_rgb).resize((draw_w, draw_h), Image.Resampling.BILINEAR)
        else:
            left_im = front_rgb.resize((draw_w, draw_h), Image.Resampling.BILINEAR)
            right_im = back_rgb.resize((draw_w, draw_h), Image.Resampling.BILINEAR)
        sheet.paste(left_im, (left_x, ry))
        sheet.paste(right_im, (right_x, ry))
    return sheet


def _apply_portrait_grayscale_on_front(front_rgb: Image.Image) -> Image.Image:
    """Apply portrait-zone grayscale fallback on an already-rendered front card (exact 1000x624 coords)."""
    out = front_rgb.copy()
    fw, fh = out.size
    for rx, ry, rw, rh in ((58, 120, 316, 456), (822, 454, 98, 122)):
        x0 = max(0, int(round((rx / 1000.0) * fw)))
        y0 = max(0, int(round((ry / 624.0) * fh)))
        x1 = min(fw, int(round(((rx + rw) / 1000.0) * fw)))
        y1 = min(fh, int(round(((ry + rh) / 624.0) * fh)))
        if x1 > x0 and y1 > y0:
            crop_g = out.crop((x0, y0, x1, y1)).convert("L").convert("RGB")
            out.paste(crop_g, (x0, y0))
    return out


def render_front_variants_and_back_from_json(
    card_json: Dict[str, object],
    portrait: Optional[Image.Image],
    qr_img: Optional[Image.Image],
    template_id: str = "1",
    label_color: str = "",
    white_halo: bool = False,
) -> Tuple[Image.Image, Image.Image, Image.Image, Dict[str, object]]:
    """Single-pass renderer using EXACT Mini App app.js 1000x624 coordinates & fs() sizing."""
    validated = validate_card_json_for_render(card_json)
    fields: Dict[str, str] = validated["values"]  # type: ignore[assignment]
    lbls: Dict[str, Dict[str, str]] = validated["labels"]  # type: ignore[assignment]

    CW, CH, _GAP, sx, sy, fs = _card_geom()

    is_tpl2 = str(template_id).strip() == "2"
    INK = (11, 15, 20, 255)
    INK_RGB = (11, 15, 20)
    default_lc_rgb = (184, 112, 68)
    OLIVE_RGB = _parse_hex_rgb(label_color, default_lc_rgb)
    OLIVE = (OLIVE_RGB[0], OLIVE_RGB[1], OLIVE_RGB[2], 255)

    front_base, back_base = _get_baked_base_canvases(template_id)
    front_shell = front_base.copy()
    back = back_base.copy()
    df = ImageDraw.Draw(front_shell)
    db = ImageDraw.Draw(back)

    iss_entry = lbls.get("date_of_issue") if isinstance(lbls, dict) else None
    iss_am_lbl = str((iss_entry or {}).get("am") or "የተሰጠበት ቀን").rstrip(":") + ":"
    iss_en_lbl = str((iss_entry or {}).get("en") or "Date of issue").rstrip(":") + ":"
    _draw_vertical_issue_strip(
        front_shell,
        iss_am_lbl,
        fields.get("date_of_issue_eth", ""),
        iss_en_lbl,
        fields.get("date_of_issue", ""),
        OLIVE,
        INK,
        sx,
        sy,
        fs,
    )

    fw_tinted = _get_tinted_fayda_wordmark(OLIVE_RGB, int(round(sx(156))), int(round(sy(62))))
    if fw_tinted is not None:
        front_shell.alpha_composite(fw_tinted, (int(round(sx(791))), int(round(sy(382)))))

        draw_text_fit(df, _fmt_lbl(lbls, "full_name", "ሙሉ ስም", "Full Name"), sx(398), sy(152), fs(20), OLIVE, bold=True, max_w=sx(520))
    draw_text_fit(df, fields.get("full_name_am", ""), sx(398), sy(187), fs(25), INK, bold=True, max_w=sx(520))
    draw_text_fit(df, fields.get("full_name_en", ""), sx(398), sy(222), fs(26), INK, bold=True, max_w=sx(520))

    draw_text_fit(df, _fmt_lbl(lbls, "date_of_birth", "የትውልድ ቀን", "Date of Birth"), sx(398), sy(258), fs(20), OLIVE, bold=True, max_w=sx(420))
    dob_txt = " | ".join([x for x in [fields.get("date_of_birth_eth", ""), fields.get("date_of_birth", "")] if x])
    draw_text_fit(df, dob_txt, sx(398), sy(293), fs(25.5), INK, bold=True, max_w=sx(420))

    draw_text_fit(df, _fmt_lbl(lbls, "sex", "ጾታ", "Sex"), sx(398), sy(326), fs(20), OLIVE, bold=True, max_w=sx(320))
    sex_txt = " | ".join([x for x in [fields.get("sex_am", ""), fields.get("sex", "")] if x])
    draw_text_fit(df, sex_txt, sx(398), sy(359), fs(26), INK, bold=True, max_w=sx(320))

    draw_text_fit(df, _fmt_lbl(lbls, "date_of_expiry", "የሚያበቃበት ቀን", "Date of Expiry"), sx(398), sy(397), fs(20), OLIVE, bold=True, max_w=sx(420))
    exp_txt = " | ".join([x for x in [fields.get("expiry_date_eth", ""), fields.get("expiry_date", "")] if x])
    draw_text_fit(df, exp_txt, sx(398), sy(430), fs(25.5), INK, bold=True, max_w=sx(420))

    fan_lbl_entry = lbls.get("fan_number") if isinstance(lbls, dict) else None
    fan_am_parts = str((fan_lbl_entry or {}).get("am") or "ካርድ ቁጥር").split()
    draw_text_fit(df, fan_am_parts[0] if len(fan_am_parts) >= 1 else "ካርድ", sx(397), sy(501), fs(22), OLIVE, bold=True, max_w=sx(46))
    draw_text_fit(df, fan_am_parts[1] if len(fan_am_parts) >= 2 else "ቁጥር", sx(397), sy(529), fs(22), OLIVE, bold=True, max_w=sx(46))
    draw_text_fit(df, str((fan_lbl_entry or {}).get("en") or "FAN"), sx(397), sy(557), fs(22), OLIVE, bold=True, max_w=sx(46))

    fan_raw = re.sub(r"\D", "", fields.get("fan_number", "")) or "0000000000000000"
    fan_disp = " ".join(fan_raw[i : i + 4] for i in range(0, len(fan_raw), 4))
    _draw_justified_text(df, fan_disp, sx(462), sy(493), sx(246), fs(20.5), INK, bold=True)
    draw_code128b(df, fan_raw, int(round(sx(462))), int(round(sy(504))), int(round(sx(246))), int(round(sy(64))), fill=INK)

    front_col = front_shell.copy()
    front_gray = front_shell
    if white_halo:
        _draw_white_photo_halo(front_col, sx, sy)
        _draw_white_photo_halo(front_gray, sx, sy)

    cutout_mode = "none"
    t_cut0 = time.perf_counter()
    if portrait is not None:
        p_cut, cutout_mode = cutout_portrait_with_mode(portrait)
        p_col = _enhance_and_trim_portrait(p_cut, bw=False)
        p_bw = _enhance_and_trim_portrait(p_cut, bw=True)
        for dst_im, src_p in ((front_col, p_col), (front_gray, p_bw)):
            _paste_portrait_bottom_contain(dst_im, src_p, int(round(sx(58))), int(round(sy(120))), int(round(sx(316))), int(round(sy(456))))
            _paste_portrait_bottom_contain(dst_im, src_p, int(round(sx(822))), int(round(sy(454))), int(round(sx(98))), int(round(sy(122))))
    cutout_ms = int((time.perf_counter() - t_cut0) * 1000)

    draw_text_fit(db, _fmt_lbl(lbls, "phone_number", "ስልክ", "Phone Number"), sx(55), sy(66), fs(21), OLIVE_RGB, bold=True, max_w=sx(384))
    draw_text_fit(db, fields.get("phone_number", ""), sx(55), sy(100), fs(29), INK_RGB, bold=True, max_w=sx(384))

    nat_entry = lbls.get("nationality") if isinstance(lbls, dict) else None
    nat_sub_am = str((nat_entry or {}).get("sub_am") or "በተገለጸው መሰረት").strip()
    nat_sub_en = str((nat_entry or {}).get("sub_en") or "Self Declared").strip()
    draw_text_fit(db, _fmt_lbl(lbls, "nationality", "ዜግነት", "Nationality"), sx(55), sy(134), fs(21), OLIVE_RGB, bold=True, max_w=sx(384))
    draw_text_fit(db, f"({nat_sub_am} | {nat_sub_en})", sx(55), sy(155), fs(15.5), OLIVE_RGB, bold=True, max_w=sx(384))
    nat_txt = f"{fields.get('nationality_am', 'ኢትዮጵያዊ')} | {fields.get('nationality', 'Ethiopian')}"
    draw_text_fit(db, nat_txt, sx(55), sy(187), fs(27), INK_RGB, bold=True, max_w=sx(384))

    qx, qy, qw, qh = int(round(sx(467))), int(round(sy(48))), int(round(sx(477))), int(round(sy(476)))
    if qr_img is not None:
        back.paste(qr_img.convert("RGB").resize((qw, qh), Image.Resampling.NEAREST), (qx, qy))
    else:
        try:
            import qrcode
            qr = qrcode.QRCode(border=1)
            qr.add_data(fields.get("id_number") or fan_raw)
            qr.make(fit=True)
            qim = qr.make_image(fill_color="black", back_color="white").convert("RGB").resize((qw, qh), Image.Resampling.NEAREST)
            back.paste(qim, (qx, qy))
        except Exception:
            pass

    draw_text_fit(db, _fmt_lbl(lbls, "address", "አድራሻ", "Address"), sx(55), sy(224), fs(21), OLIVE_RGB, bold=True, max_w=sx(384))
    _draw_back_address_block(db, fields, INK_RGB, sx, sy)

    fin_entry = lbls.get("fin_number") if isinstance(lbls, dict) else None
    fin_am_full = str((fin_entry or {}).get("am") or "ፋይዳ ልዩ ቁጥር").strip()
    fin_am_top = fin_am_full.split()[0] if fin_am_full else "ፋይዳ"
    fin_am_bot = " ".join(fin_am_full.split()[1:]) if len(fin_am_full.split()) > 1 else "ልዩ ቁጥር"
    fin_en_lbl = str((fin_entry or {}).get("en") or "FIN").strip()
    draw_text_fit(db, fin_am_top, sx(82), sy(524), fs(10), INK_RGB, bold=True, align="center", max_w=sx(48))
    draw_text_fit(db, fin_am_bot, sx(82), sy(537), fs(10), INK_RGB, bold=True, align="center", max_w=sx(48))
    fin_digits = re.sub(r"\D", "", fields.get("id_number", ""))
    fin_disp = f"{fin_digits[:4]}-{fin_digits[4:8]}-{fin_digits[8:12]}" if len(fin_digits) == 12 else fields.get("id_number", "")
    draw_text_fit(db, f"{fin_en_lbl} {fin_disp}".strip(), sx(118), sy(536), fs(22), INK_RGB, bold=True, max_w=sx(218))

    sn_entry = lbls.get("serial_number") if isinstance(lbls, dict) else None
    sn_en_lbl = str((sn_entry or {}).get("en") or "SN").strip()
    draw_text_fit(db, f"{sn_en_lbl} :", sx(778), sy(588), fs(17), OLIVE_RGB, bold=True, max_w=sx(42))
    sn_val = fields.get("serial_number") or _make_sn(fan_raw, fields.get("id_number", ""))
    draw_text_fit(db, sn_val, sx(816), sy(589), fs(22), INK_RGB, bold=True, max_w=sx(140))

    return front_col.convert("RGB"), front_gray.convert("RGB"), back, {
        "cutout_mode": cutout_mode,
        "cutout_ms": cutout_ms,
        "name": fields.get("full_name_en") or fields.get("full_name_am") or "",
        "fcn": fields.get("fan_number") or "",
        "missing_fields": validated["validation"]["missing_fields"],  # type: ignore[index]
    }


def _compose_side_by_side(front_rgb: Image.Image, back_rgb: Image.Image) -> Image.Image:
    cw, ch = front_rgb.size
    gap = int(round(cw * 0.07))  # Exact 168 / 2400 = 0.070 Mini App gutter ratio
    pair = Image.new("RGB", (cw * 2 + gap, ch), (255, 255, 255))
    pair.paste(front_rgb, (0, 0))
    pair.paste(back_rgb, (cw + gap, 0))
    return pair


_TG_PROCESSING_TEXT = "⏳ Processing..."
_TG_LOADING_MARKUP: Dict[str, object] = {
    "inline_keyboard": [[{"text": "⏳ Loading...", "callback_data": "tg_loading"}]]
}


def _tg_send_chat_action(bot_token: str, chat_id: str, action: str = "upload_document") -> None:
    """Silent Telegram typing/uploading indicator (no visible status messages)."""
    if not bot_token or not chat_id:
        return
    try:
        payload = json.dumps({"chat_id": str(chat_id), "action": action}).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{bot_token}/sendChatAction",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as _r:
            _r.read()
    except Exception:
        pass


def _tg_send_processing(bot_token: str, chat_id: str) -> int:
    """Send a single clean '⏳ Processing...' message with an inline loading button."""
    if not bot_token or not chat_id:
        return 0
    try:
        payload = json.dumps({
            "chat_id": str(chat_id),
            "text": _TG_PROCESSING_TEXT,
            "disable_web_page_preview": True,
            "reply_markup": _TG_LOADING_MARKUP,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            j = json.loads(resp.read().decode("utf-8", errors="replace"))
            return int(((j or {}).get("result") or {}).get("message_id") or 0)
    except Exception:
        return 0


def _tg_ensure_processing(bot_token: str, chat_id: str, message_id: int) -> int:
    """Ensure a single clean '⏳ Processing...' + loading button message exists without editing intermediate step details."""
    _tg_send_chat_action(bot_token, chat_id, "upload_document")
    if message_id and message_id > 0:
        return message_id
    return _tg_send_processing(bot_token, chat_id)


def _tg_edit_status(bot_token: str, chat_id: str, message_id: int, text: str) -> None:
    """Best-effort status edit in Telegram (clears any inline loading button)."""
    if not bot_token or not chat_id or not message_id or message_id <= 0:
        return
    try:
        payload = json.dumps({
            "chat_id": str(chat_id),
            "message_id": int(message_id),
            "text": text[:4000],
            "disable_web_page_preview": True,
            "reply_markup": {"inline_keyboard": []},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{bot_token}/editMessageText",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as _r:
            _r.read()
    except Exception:
        pass


def _tg_download_file_bytes(bot_token: str, tg_file_id: str) -> Tuple[Optional[bytes], str]:
    """Download a PDF directly from Telegram Bot API on Render (avoids Edge Function RAM/transfer hop)."""
    try:
        gf_url = f"https://api.telegram.org/bot{bot_token}/getFile?file_id={urllib.request.quote(str(tg_file_id), safe='')}"
        with urllib.request.urlopen(gf_url, timeout=15) as r1:
            j1 = json.loads(r1.read().decode("utf-8", errors="replace"))
        fp = str(((j1 or {}).get("result") or {}).get("file_path") or "")
        if not fp:
            return None, "Could not resolve Telegram file_path via getFile."
        dl_url = f"https://api.telegram.org/file/bot{bot_token}/{fp}"
        with urllib.request.urlopen(dl_url, timeout=30) as r2:
            data = r2.read()
        if not data or not data.startswith(b"%PDF"):
            return None, "Downloaded Telegram file is not a valid PDF."
        return data, ""
    except Exception as exc:
        return None, f"Telegram PDF download failed: {exc}"


def _send_png_to_telegram(bot_token: str, chat_id: str, filename: str, png_bytes: bytes, caption: str) -> Dict[str, object]:
    """Upload one PNG directly to Telegram Bot API sendDocument with 1 automatic retry."""
    boundary = f"----FaydaPack{uuid.uuid4().hex}"
    parts: List[bytes] = []

    def _add_field(k: str, v: str):
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))

    _add_field("chat_id", str(chat_id))
    if caption:
        _add_field("caption", caption[:1024])
    safe_fn = filename.replace('"', "").replace("\r", "").replace("\n", "")
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"document\"; filename=\"{safe_fn}\"\r\n"
        f"Content-Type: image/png\r\n\r\n".encode("utf-8")
    )
    parts.append(png_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    del parts

    url = f"https://api.telegram.org/bot{bot_token}/sendDocument"
    last_err = "Telegram sendDocument failed"
    for attempt in range(2):
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                j = json.loads(resp.read().decode("utf-8", errors="replace"))
                if j and j.get("ok"):
                    fid = str(((j.get("result") or {}).get("document") or {}).get("file_id") or "")
                    del body
                    return {"ok": True, "file_id": fid}
                last_err = str((j or {}).get("description") or "Telegram sendDocument failed")
        except urllib.error.HTTPError as he:
            err_body = he.read().decode("utf-8", errors="replace")[:160]
            last_err = f"Telegram HTTP {he.code}: {err_body}"
            if he.code in (400, 401, 403, 404):
                break
        except Exception as exc:
            last_err = str(exc)
        if attempt == 0:
            time.sleep(0.8)
    del body
    return {"ok": False, "error": last_err}


def _execute_card_pack_pipeline(
    raw: bytes,
    filename_hint: str,
    template: str = "1",
    target_mb: float = 0.0,
    base_name: str = "",
    tg_bot_token: str = "",
    tg_chat_id: str = "",
    caption_prefix: str = "",
    status_msg_id: int = 0,
    t_req0: Optional[float] = None,
    label_color: str = "",
    white_halo: bool = False,
):
    """Memory-safe single-pass 4-output pipeline (frees large PDF/fzImg buffers before building A4 sheets)."""
    t0 = t_req0 if t_req0 is not None else time.perf_counter()
    bot_tok = tg_bot_token.strip()
    chat_id = tg_chat_id.strip()
    direct_tg = bool(bot_tok and chat_id)

    if not raw or not raw.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Valid Fayda PDF file required")

    if direct_tg:
        _tg_send_chat_action(bot_tok, chat_id, "upload_document")

    if not _render_lock.acquire(timeout=25):
        raise HTTPException(status_code=503, detail="Render worker busy, please retry.")
    try:
        assets = extract_pdf_assets_from_bytes(raw)
        sheet_img = assets.get("sheet")
        portrait = assets.get("portrait")
        qr_img = assets.get("qr")

        if sheet_img is not None:
            rgb = sheet_img.convert("RGB")  # type: ignore[union-attr]
            w, h = rgb.size
            gap_est = int(round(w * 0.018))
            half_w = max(1, (w - gap_est) // 2)
            CW, CH, _GAP, _sx, _sy, _fs = _card_geom()
            front_col = rgb.crop((0, 0, half_w, h)).resize((CW, CH), Image.Resampling.LANCZOS)
            back_rgb = rgb.crop((min(w - 1, w - half_w), 0, w, h)).resize((CW, CH), Image.Resampling.LANCZOS)
            if str(template).strip() == "2":
                front_col = ImageEnhance.Brightness(front_col).enhance(1.03)
                back_rgb = ImageEnhance.Contrast(back_rgb).enhance(1.04)
            front_gray = _apply_portrait_grayscale_on_front(front_col)
            meta: Dict[str, object] = {"cutout_mode": "card-sheet-passthrough", "cutout_ms": 0, "name": base_name or "", "fcn": "", "missing_fields": []}
            del rgb, sheet_img
        else:
            card_json = extract_fayda_json_from_bytes(raw, template_id=template, mode="color", assets=assets)
            assets.clear()
            del raw
            gc.collect()
            front_col, front_gray, back_rgb, meta = render_front_variants_and_back_from_json(
                card_json,
                portrait,  # type: ignore[arg-type]
                qr_img,    # type: ignore[arg-type]
                template_id=template,
                label_color=label_color,
                white_halo=white_halo,
            )
            del portrait, qr_img

        disp_name = str(meta.get("name") or base_name or filename_hint or "Fayda").strip()
        disp_name = re.sub(r"\.(?:pdf|png|jpe?g)$", "", disp_name, flags=re.I).strip() or "Fayda"
        stem = _safe_file_stem(disp_name, "Fayda")

        variants = [
            ("color_normal", "🎨 Color Normal", f"color_normal_{stem}.png", lambda: _compose_side_by_side(front_col, back_rgb)),
            ("normal_grayscale", "◑ Normal Grayscale", f"normal_grayscale_{stem}.png", lambda: _compose_side_by_side(front_gray, back_rgb)),
            ("a4_mirror_color", "🖨 A4 Mirrored Color", f"a4_mirrored_color_{stem}.png", lambda: build_a4_mirrored_sheet(front_col, back_rgb)),
            ("a4_mirror_grayscale", "🖨 Grayscale A4 Mirrored", f"grayscale_a4_mirrored_{stem}.png", lambda: build_a4_mirrored_sheet(front_gray, back_rgb)),
        ]

        t_render_done = time.perf_counter()

        if direct_tg:
            _tg_send_chat_action(bot_tok, chat_id, "upload_document")
            sent_files: List[Dict[str, object]] = []
            t_up0 = time.perf_counter()
            pfx = f"{caption_prefix.strip()} · " if caption_prefix.strip() else ""
            for idx, (key, label, fname, builder) in enumerate(variants, start=1):
                _tg_send_chat_action(bot_tok, chat_id, "upload_document")
                im_v = builder()
                png_b = _encode_png_fast(im_v, target_mb=float(target_mb or 0.0))
                del im_v
                cap = f"{label} · {pfx}{disp_name}"
                res_tg = _send_png_to_telegram(bot_tok, chat_id, fname, png_b, cap)
                if not res_tg.get("ok"):
                    raise HTTPException(status_code=502, detail=f"Telegram send failed on {key}: {res_tg.get('error')}")
                sent_files.append({
                    "key": key,
                    "label": label,
                    "filename": fname,
                    "file_id": res_tg.get("file_id", ""),
                    "size_bytes": len(png_b),
                })
                del png_b
                gc.collect()

            upload_ms = int((time.perf_counter() - t_up0) * 1000)
            total_ms = int((time.perf_counter() - t0) * 1000)
            del front_col, front_gray, back_rgb
            gc.collect()
            return {
                "ok": True,
                "version": "2.4.9",
                "name": disp_name,
                "fcn": str(meta.get("fcn") or ""),
                "cutout_mode": str(meta.get("cutout_mode") or "none"),
                "render_ms": int((t_render_done - t0) * 1000),
                "upload_ms": upload_ms,
                "total_ms": total_ms,
                "missing_fields": meta.get("missing_fields") or [],
                "files": sent_files,
            }

        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_STORED) as zf_out:
            for _key, _label, fname, builder in variants:
                im_v = builder()
                png_b = _encode_png_fast(im_v, target_mb=float(target_mb or 0.0))
                del im_v
                zf_out.writestr(fname, png_b)
                del png_b
        del front_col, front_gray, back_rgb
        gc.collect()
        total_ms = int((time.perf_counter() - t0) * 1000)
        return Response(
            content=zbuf.getvalue(),
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{stem}_4pack.zip"',
                "X-Render-Ms": str(total_ms),
                "X-Cutout-Mode": str(meta.get("cutout_mode") or "none"),
                "X-Pack-Outputs": "color_normal,normal_grayscale,a4_mirror_color,a4_mirror_grayscale",
            },
        )
    finally:
        _render_lock.release()


@app.post("/api/render-card-pack")
def api_render_card_pack(
    file: UploadFile = File(...),
    template: str = Form("1"),
    target_mb: float = Form(0.0),
    base_name: str = Form(""),
    tg_bot_token: str = Form(""),
    tg_chat_id: str = Form(""),
    caption_prefix: str = Form(""),
    status_msg_id: int = Form(0),
    label_color: str = Form(""),
    white_halo: str = Form("0"),
    background_tasks: BackgroundTasks = None,
):
    """Sync threadpool route (never blocks /health): accepts PDF file -> generates & sends all 4 PNGs."""
    t_req0 = time.perf_counter()
    raw = file.file.read()
    try:
        res = _execute_card_pack_pipeline(
            raw=raw,
            filename_hint=getattr(file, "filename", "") or "Fayda.pdf",
            template=template,
            target_mb=target_mb,
            base_name=base_name,
            tg_bot_token=tg_bot_token,
            tg_chat_id=tg_chat_id,
            caption_prefix=caption_prefix,
            status_msg_id=int(status_msg_id or 0),
            t_req0=t_req0,
            label_color=label_color,
            white_halo=_parse_bool_flag(white_halo),
        )
        if background_tasks is not None:
            background_tasks.add_task(gc.collect)
        return res
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/render-card-pack-tg")
def api_render_card_pack_tg(
    tg_bot_token: str = Form(...),
    tg_chat_id: str = Form(...),
    tg_file_id: str = Form(...),
    filename: str = Form("Fayda.pdf"),
    template: str = Form("1"),
    target_mb: float = Form(0.0),
    base_name: str = Form(""),
    caption_prefix: str = Form(""),
    status_msg_id: int = Form(0),
    label_color: str = Form(""),
    white_halo: str = Form("0"),
    background_tasks: BackgroundTasks = None,
):
    """Direct Telegram file_id handoff: Render downloads the PDF straight from Telegram,
    generates all 4 PNGs, updates status_msg_id live, and sends all 4 PNGs directly to chat."""
    t_req0 = time.perf_counter()
    bot_tok = tg_bot_token.strip()
    chat_id = tg_chat_id.strip()
    mid = int(status_msg_id or 0)
    if not bot_tok or not chat_id or not tg_file_id.strip():
        raise HTTPException(status_code=400, detail="tg_bot_token, tg_chat_id, and tg_file_id are required")

    _tg_send_chat_action(bot_tok, chat_id, "upload_document")

    raw, dl_err = _tg_download_file_bytes(bot_tok, tg_file_id.strip())
    if not raw:
        raise HTTPException(status_code=502, detail=dl_err or "Could not download PDF from Telegram")

    try:
        res = _execute_card_pack_pipeline(
            raw=raw,
            filename_hint=filename or "Fayda.pdf",
            template=template,
            target_mb=target_mb,
            base_name=base_name,
            tg_bot_token=bot_tok,
            tg_chat_id=chat_id,
            caption_prefix=caption_prefix,
            status_msg_id=mid,
            t_req0=t_req0,
            label_color=label_color,
            white_halo=_parse_bool_flag(white_halo),
        )
        if background_tasks is not None:
            background_tasks.add_task(gc.collect)
        return res
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Non-Blocking Async Bot Pack Worker (v2.4.0 — returns 202 Accepted in <50ms)
# Eliminates Supabase Edge Function 150s wall-clock / EarlyDrop silent kills!
# ---------------------------------------------------------------------------
def _tg_send_text(bot_token: str, chat_id: str, text: str, parse_mode: str = "") -> int:
    if not bot_token or not chat_id or not text:
        return 0
    try:
        obj: Dict[str, object] = {
            "chat_id": str(chat_id),
            "text": text[:4000],
            "disable_web_page_preview": True,
        }
        if parse_mode:
            obj["parse_mode"] = parse_mode
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            data=json.dumps(obj).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            j = json.loads(resp.read().decode("utf-8", errors="replace"))
            return int(((j or {}).get("result") or {}).get("message_id") or 0)
    except Exception:
        return 0


def _tg_delete_msg(bot_token: str, chat_id: str, message_id: int) -> None:
    if not bot_token or not chat_id or not message_id or message_id <= 0:
        return
    try:
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{bot_token}/deleteMessage",
            data=json.dumps({"chat_id": str(chat_id), "message_id": int(message_id)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as _r:
            _r.read()
    except Exception:
        pass


def _tg_update_or_send(bot_token: str, chat_id: str, message_id: int, text: str) -> int:
    if message_id and message_id > 0:
        try:
            payload = json.dumps({
                "chat_id": str(chat_id),
                "message_id": int(message_id),
                "text": text[:4000],
                "disable_web_page_preview": True,
                "reply_markup": {"inline_keyboard": []},
            }).encode("utf-8")
            req = urllib.request.Request(
                f"https://api.telegram.org/bot{bot_token}/editMessageText",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                j = json.loads(resp.read().decode("utf-8", errors="replace"))
                if j and j.get("ok"):
                    return message_id
        except Exception:
            pass
    new_id = _tg_send_text(bot_token, chat_id, text)
    return new_id or message_id


def _sign_callback_payload(bot_token: str, job_id: str, chat_id: str, ok_flag: bool) -> str:
    msg = f"fayda_pack_cb:{job_id}:{chat_id}:{1 if ok_flag else 0}".encode("utf-8")
    return hmac.new(bot_token.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def _post_supabase_callback(callback_url: str, payload: Dict[str, object]) -> bool:
    if not callback_url or not callback_url.startswith("http"):
        return False
    try:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            callback_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return 200 <= int(getattr(resp, "status", 200)) < 300
    except Exception:
        return False


def _run_async_pack_job(job: Dict[str, object]) -> None:
    job_id = str(job["job_id"])
    bot_tok = str(job["tg_bot_token"])
    chat_id = str(job["tg_chat_id"])
    mid = int(job.get("status_msg_id") or 0)
    cb_url = str(job.get("callback_url") or "").strip()
    t0 = time.perf_counter()

    try:
        raw: Optional[bytes] = job.get("pdf_bytes")  # type: ignore[assignment]
        tg_file_id = str(job.get("tg_file_id") or "").strip()
        mid = _tg_ensure_processing(bot_tok, chat_id, mid)
        if not raw and tg_file_id:
            raw, dl_err = _tg_download_file_bytes(bot_tok, tg_file_id)
            if not raw:
                raise RuntimeError(dl_err or "Could not download PDF from Telegram.")

        if not raw or not raw.startswith(b"%PDF"):
            raise RuntimeError("Invalid PDF file received.")

        res = _execute_card_pack_pipeline(
            raw=raw,
            filename_hint=str(job.get("filename") or "Fayda.pdf"),
            template=str(job.get("template") or "1"),
            target_mb=float(job.get("target_mb") or 0.0),
            base_name=str(job.get("base_name") or ""),
            tg_bot_token=bot_tok,
            tg_chat_id=chat_id,
            caption_prefix=str(job.get("caption_prefix") or ""),
            status_msg_id=mid,
            t_req0=t0,
            label_color=str(job.get("label_color") or ""),
            white_halo=_parse_bool_flag(job.get("white_halo")),
        )
        job["pdf_bytes"] = None

        files_list = res.get("files") if isinstance(res, dict) else []
        primary = files_list[0] if isinstance(files_list, list) and files_list else {}
        cb_ok = _post_supabase_callback(cb_url, {
            "action": "botPackComplete",
            "jobId": job_id,
            "chatId": chat_id,
            "botId": bot_tok.split(":", 1)[0] if ":" in bot_tok else "",
            "sig": _sign_callback_payload(bot_tok, job_id, chat_id, True),
            "statusMsgId": mid,
            "name": str(res.get("name") or job.get("base_name") or "Fayda") if isinstance(res, dict) else "Fayda",
            "fcn": str((res.get("fcn") if isinstance(res, dict) else "") or job.get("fcn") or ""),
            "rate": float(job.get("rate") or 10.0),
            "primaryFileId": str(primary.get("file_id") or "") if isinstance(primary, dict) else "",
            "primaryFilename": str(primary.get("filename") or "") if isinstance(primary, dict) else "",
            "flow": str(job.get("flow") or "pdf"),
        })
        if not cb_ok:
            if mid:
                _tg_delete_msg(bot_tok, chat_id, mid)
            disp_n = str(res.get("name") or "ID Card") if isinstance(res, dict) else "ID Card"
            _tg_send_text(
                bot_tok,
                chat_id,
                f"✅ 4 ID Card PNGs sent! ({disp_n})\n• Color Normal\n• Normal Grayscale\n• A4 Mirrored Color\n• Grayscale A4 Mirrored",
            )
    except Exception as exc:
        err_detail = str(getattr(exc, "detail", None) or exc)[:180]
        _tg_update_or_send(
            bot_tok,
            chat_id,
            mid,
            f"⚠️ Could not generate ID Card PNGs ({err_detail}). Your balance was not charged — please try again.",
        )
        _post_supabase_callback(cb_url, {
            "action": "botPackFailed",
            "jobId": job_id,
            "chatId": chat_id,
            "botId": bot_tok.split(":", 1)[0] if ":" in bot_tok else "",
            "sig": _sign_callback_payload(bot_tok, job_id, chat_id, False),
            "statusMsgId": mid,
            "error": err_detail,
            "flow": str(job.get("flow") or "pdf"),
        })
    finally:
        job["pdf_bytes"] = None
        gc.collect()


@app.post("/api/render-card-pack-async", status_code=202)
def api_render_card_pack_async(
    tg_bot_token: str = Form(...),
    tg_chat_id: str = Form(...),
    tg_file_id: str = Form(""),
    file: Optional[UploadFile] = File(None),
    filename: str = Form("Fayda.pdf"),
    template: str = Form("1"),
    target_mb: float = Form(0.0),
    base_name: str = Form(""),
    caption_prefix: str = Form(""),
    status_msg_id: int = Form(0),
    callback_url: str = Form(""),
    rate: float = Form(10.0),
    fcn: str = Form(""),
    flow: str = Form("pdf"),
    label_color: str = Form(""),
    white_halo: str = Form("0"),
):
    """Accepts either tg_file_id OR an uploaded PDF file, starts a daemon worker thread,
    and returns 202 Accepted immediately (<50ms) so Supabase Edge Function never times out."""
    bot_tok = tg_bot_token.strip()
    chat_id = tg_chat_id.strip()
    if not bot_tok or not chat_id:
        raise HTTPException(status_code=400, detail="tg_bot_token and tg_chat_id are required")

    pdf_bytes: Optional[bytes] = None
    if file is not None:
        pdf_bytes = file.file.read()
    if not pdf_bytes and not tg_file_id.strip():
        raise HTTPException(status_code=400, detail="Either tg_file_id or PDF file is required")

    job_id = uuid.uuid4().hex
    job: Dict[str, object] = {
        "job_id": job_id,
        "tg_bot_token": bot_tok,
        "tg_chat_id": chat_id,
        "tg_file_id": tg_file_id.strip(),
        "pdf_bytes": pdf_bytes,
        "filename": filename or "Fayda.pdf",
        "template": template,
        "target_mb": float(target_mb or 0.0),
        "base_name": base_name,
        "caption_prefix": caption_prefix,
        "status_msg_id": int(status_msg_id or 0),
        "callback_url": callback_url.strip(),
        "rate": float(rate or 10.0),
        "fcn": fcn.strip(),
        "flow": flow.strip() or "pdf",
        "label_color": label_color.strip(),
        "white_halo": _parse_bool_flag(white_halo),
    }
    th = threading.Thread(target=_run_async_pack_job, args=(job,), daemon=True)
    th.start()
    return {
        "ok": True,
        "accepted": True,
        "version": "2.4.9",
        "job_id": job_id,
    }


# ---------------------------------------------------------------------------
# Multi-PDF Batch Async Worker (v2.4.6):
#   - Accepts 1..15 Telegram PDFs (chunked into sheets of up to 5 IDs per A4)
#   - File size scales linearly: 4 MB per PDF (1 PDF = 4 MB, 2 = 8 MB, ..., 5 PDFs = 20 MB!)
#   - Memory-safe: extracts & renders one PDF at a time with gc.collect() between PDFs
# ---------------------------------------------------------------------------
def _render_single_pdf_bytes_to_cards(
    raw: bytes,
    filename_hint: str,
    template: str = "1",
    label_color: str = "",
    white_halo: bool = False,
) -> Tuple[Image.Image, Image.Image, Image.Image, Dict[str, object]]:
    assets = extract_pdf_assets_from_bytes(raw)
    sheet_img = assets.get("sheet")
    portrait = assets.get("portrait")
    qr_img = assets.get("qr")
    if sheet_img is not None:
        rgb = sheet_img.convert("RGB")  # type: ignore[union-attr]
        w, h = rgb.size
        gap_est = int(round(w * 0.018))
        half_w = max(1, (w - gap_est) // 2)
        CW, CH, _GAP, _sx, _sy, _fs = _card_geom()
        front_col = rgb.crop((0, 0, half_w, h)).resize((CW, CH), Image.Resampling.LANCZOS)
        back_rgb = rgb.crop((min(w - 1, w - half_w), 0, w, h)).resize((CW, CH), Image.Resampling.LANCZOS)
        if str(template).strip() == "2":
            front_col = ImageEnhance.Brightness(front_col).enhance(1.03)
            back_rgb = ImageEnhance.Contrast(back_rgb).enhance(1.04)
        front_gray = _apply_portrait_grayscale_on_front(front_col)
        meta: Dict[str, object] = {
            "name": re.sub(r"\.(?:pdf|png|jpe?g)$", "", filename_hint or "Fayda", flags=re.I).strip() or "Fayda",
            "fcn": "",
            "cutout_mode": "card-sheet-passthrough",
        }
        del rgb, sheet_img
        return front_col, front_gray, back_rgb, meta

    card_json = extract_fayda_json_from_bytes(raw, template_id=template, mode="color", assets=assets)
    assets.clear()
    gc.collect()
    front_col, front_gray, back_rgb, meta = render_front_variants_and_back_from_json(
        card_json,
        portrait,  # type: ignore[arg-type]
        qr_img,    # type: ignore[arg-type]
        template_id=template,
        label_color=label_color,
        white_halo=white_halo,
    )
    del portrait, qr_img
    return front_col, front_gray, back_rgb, meta


def _run_async_batch_pack_job(job: Dict[str, object]) -> None:
    job_id = str(job["job_id"])
    bot_tok = str(job["tg_bot_token"])
    chat_id = str(job["tg_chat_id"])
    mid = int(job.get("status_msg_id") or 0)
    cb_url = str(job.get("callback_url") or "").strip()
    tg_files: List[Dict[str, str]] = list(job.get("tg_files") or [])  # type: ignore[arg-type]
    template = str(job.get("template") or "1")
    label_color = str(job.get("label_color") or "")
    white_halo = _parse_bool_flag(job.get("white_halo"))
    unit_rate = float(job.get("unit_rate") or 10.0)
    mb_per_pdf = max(1.0, min(8.0, float(job.get("target_mb_per_pdf") or 4.0)))
    t0 = time.perf_counter()

    try:
        if not tg_files:
            raise RuntimeError("No PDF files queued.")

        # If only 1 PDF in batch, route cleanly through the single-PDF 4-PNG pipeline at mb_per_pdf (4 MB)!
        mid = _tg_ensure_processing(bot_tok, chat_id, mid)
        if len(tg_files) == 1:
            one = tg_files[0]
            raw, dl_err = _tg_download_file_bytes(bot_tok, str(one.get("file_id") or ""))
            if not raw:
                raise RuntimeError(dl_err or "Could not download PDF from Telegram.")
            res = _execute_card_pack_pipeline(
                raw=raw,
                filename_hint=str(one.get("filename") or "Fayda.pdf"),
                template=template,
                target_mb=mb_per_pdf,
                base_name="",
                tg_bot_token=bot_tok,
                tg_chat_id=chat_id,
                caption_prefix="",
                status_msg_id=mid,
                t_req0=t0,
                label_color=label_color,
                white_halo=white_halo,
            )
            files_list = res.get("files") if isinstance(res, dict) else []
            primary = files_list[0] if isinstance(files_list, list) and files_list else {}
            cb_ok = _post_supabase_callback(cb_url, {
                "action": "botPackComplete",
                "jobId": job_id,
                "chatId": chat_id,
                "botId": bot_tok.split(":", 1)[0] if ":" in bot_tok else "",
                "sig": _sign_callback_payload(bot_tok, job_id, chat_id, True),
                "statusMsgId": mid,
                "name": str(res.get("name") or "Fayda") if isinstance(res, dict) else "Fayda",
                "fcn": str(res.get("fcn") or "") if isinstance(res, dict) else "",
                "rate": unit_rate,
                "pdfCount": 1,
                "targetMb": int(round(mb_per_pdf)),
                "primaryFileId": str(primary.get("file_id") or "") if isinstance(primary, dict) else "",
                "primaryFilename": str(primary.get("filename") or "") if isinstance(primary, dict) else "",
                "flow": "pdf",
            })
            if not cb_ok:
                if mid:
                    _tg_delete_msg(bot_tok, chat_id, mid)
                _tg_send_text(bot_tok, chat_id, f"✅ 4 ID Card PNGs sent! ({int(round(mb_per_pdf))} MB each)")
            return

        # Multi-PDF batch (2..15 PDFs -> chunked into sheets of up to 5 IDs per A4 sheet!)
        chunks = [tg_files[i : i + 5] for i in range(0, len(tg_files), 5)]
        total_ok = 0
        all_names: List[str] = []
        first_fcn = ""
        primary_file_id = ""
        primary_filename = ""
        last_sheet_mb = int(round(mb_per_pdf))

        for ch_idx, chunk in enumerate(chunks, start=1):
            sheet_tag = f"Sheet {ch_idx}/{len(chunks)} · " if len(chunks) > 1 else ""
            col_pairs: List[Tuple[Image.Image, Image.Image]] = []
            gray_pairs: List[Tuple[Image.Image, Image.Image]] = []
            chunk_names: List[str] = []

            for f_idx, item in enumerate(chunk, start=1):
                fid = str(item.get("file_id") or "").strip()
                fname = str(item.get("filename") or f"Fayda_{f_idx}.pdf")
                _tg_send_chat_action(bot_tok, chat_id, "upload_document")
                raw_b, dl_err = _tg_download_file_bytes(bot_tok, fid)
                if not raw_b:
                    continue
                if not _render_lock.acquire(timeout=30):
                    raise RuntimeError("Render worker busy, please retry.")
                try:
                    fc, fg, bk, meta = _render_single_pdf_bytes_to_cards(
                        raw_b,
                        fname,
                        template=template,
                        label_color=label_color,
                        white_halo=white_halo,
                    )
                    del raw_b
                    col_pairs.append((fc, bk))
                    gray_pairs.append((fg, bk))
                    nm = str(meta.get("name") or re.sub(r"\.pdf$", "", fname, flags=re.I)).strip() or f"ID_{f_idx}"
                    chunk_names.append(nm)
                    all_names.append(nm)
                    if not first_fcn and meta.get("fcn"):
                        first_fcn = str(meta.get("fcn"))
                    gc.collect()
                finally:
                    _render_lock.release()

            k = len(col_pairs)
            if k == 0:
                continue
            total_ok += k
            sheet_mb = float(k) * mb_per_pdf
            last_sheet_mb = int(round(sheet_mb))
            batch_stem = _safe_file_stem(f"{k}_IDs_{chunk_names[0]}" if chunk_names else f"{k}_IDs", f"{k}_IDs")
            names_preview = ", ".join(chunk_names[:3]) + (f" +{k - 3} more" if k > 3 else "")

            variants = [
                ("a4_mirror_color", f"🖨 A4 Mirrored Color ({k} IDs · {last_sheet_mb} MB)", f"a4_mirrored_color_{batch_stem}.png", lambda: build_a4_multi_sheet(col_pairs, mirrored=True)),
                ("a4_mirror_grayscale", f"🖨 Grayscale A4 Mirrored ({k} IDs · {last_sheet_mb} MB)", f"grayscale_a4_mirrored_{batch_stem}.png", lambda: build_a4_multi_sheet(gray_pairs, mirrored=True)),
                ("a4_normal_color", f"🎨 A4 Normal Color ({k} IDs · {last_sheet_mb} MB)", f"a4_normal_color_{batch_stem}.png", lambda: build_a4_multi_sheet(col_pairs, mirrored=False)),
                ("a4_normal_grayscale", f"◑ A4 Normal Grayscale ({k} IDs · {last_sheet_mb} MB)", f"a4_normal_grayscale_{batch_stem}.png", lambda: build_a4_multi_sheet(gray_pairs, mirrored=False)),
            ]

            for v_idx, (vkey, vlabel, vfname, vbuilder) in enumerate(variants, start=1):
                _tg_send_chat_action(bot_tok, chat_id, "upload_document")
                im_v = vbuilder()
                png_b = _encode_png_fast(im_v, target_mb=sheet_mb)
                del im_v
                res_tg = _send_png_to_telegram(bot_tok, chat_id, vfname, png_b, f"{vlabel} · {names_preview}")
                del png_b
                gc.collect()
                if not res_tg.get("ok"):
                    raise RuntimeError(f"Telegram send failed on {vkey}: {res_tg.get('error')}")
                if not primary_file_id and res_tg.get("file_id"):
                    primary_file_id = str(res_tg.get("file_id"))
                    primary_filename = vfname

            col_pairs.clear()
            gray_pairs.clear()
            gc.collect()

        if total_ok == 0:
            raise RuntimeError("Could not process any of the sent PDF files.")

        disp_title = f"{total_ok} IDs ({all_names[0]}" + (f" +{total_ok - 1} more)" if total_ok > 1 else ")")
        total_cost = round(unit_rate * total_ok, 2)
        cb_ok = _post_supabase_callback(cb_url, {
            "action": "botPackComplete",
            "jobId": job_id,
            "chatId": chat_id,
            "botId": bot_tok.split(":", 1)[0] if ":" in bot_tok else "",
            "sig": _sign_callback_payload(bot_tok, job_id, chat_id, True),
            "statusMsgId": mid,
            "name": disp_title,
            "fcn": first_fcn or f"{total_ok}_IDs",
            "rate": total_cost,
            "pdfCount": total_ok,
            "targetMb": last_sheet_mb,
            "primaryFileId": primary_file_id,
            "primaryFilename": primary_filename or f"{total_ok}_IDs.png",
            "flow": "pdf",
        })
        if not cb_ok:
            if mid:
                _tg_delete_msg(bot_tok, chat_id, mid)
            _tg_send_text(
                bot_tok,
                chat_id,
                f"✅ 4 Merged A4 PNGs sent! ({total_ok} PDFs · {last_sheet_mb} MB each)",
            )
    except Exception as exc:
        err_detail = str(getattr(exc, "detail", None) or exc)[:180]
        _tg_update_or_send(
            bot_tok,
            chat_id,
            mid,
            f"⚠️ Could not generate batch ID Card PNGs ({err_detail}). Your balance was not charged — please try again.",
        )
        _post_supabase_callback(cb_url, {
            "action": "botPackFailed",
            "jobId": job_id,
            "chatId": chat_id,
            "botId": bot_tok.split(":", 1)[0] if ":" in bot_tok else "",
            "sig": _sign_callback_payload(bot_tok, job_id, chat_id, False),
            "statusMsgId": mid,
            "error": err_detail,
            "flow": "pdf",
        })
    finally:
        gc.collect()


@app.post("/api/render-card-pack-batch-async", status_code=202)
def api_render_card_pack_batch_async(
    tg_bot_token: str = Form(...),
    tg_chat_id: str = Form(...),
    tg_files_json: str = Form(...),
    template: str = Form("1"),
    target_mb_per_pdf: float = Form(4.0),
    status_msg_id: int = Form(0),
    callback_url: str = Form(""),
    unit_rate: float = Form(10.0),
    label_color: str = Form(""),
    white_halo: str = Form("0"),
):
    """Accepts 1..15 Telegram PDF file_ids in tg_files_json, spawns a daemon worker thread,
    and returns 202 Accepted immediately (<50ms). Output PNGs scale linearly at target_mb_per_pdf (4 MB/PDF)."""
    bot_tok = tg_bot_token.strip()
    chat_id = tg_chat_id.strip()
    if not bot_tok or not chat_id:
        raise HTTPException(status_code=400, detail="tg_bot_token and tg_chat_id are required")
    try:
        parsed = json.loads(tg_files_json or "[]")
        if not isinstance(parsed, list) or not parsed:
            raise ValueError("tg_files_json must be a non-empty JSON array")
        tg_files = [
            {"file_id": str(x.get("file_id") or "").strip(), "filename": str(x.get("filename") or "Fayda.pdf")}
            for x in parsed[:15]
            if isinstance(x, dict) and str(x.get("file_id") or "").strip()
        ]
        if not tg_files:
            raise ValueError("No valid file_id entries in tg_files_json")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid tg_files_json: {exc}") from exc

    job_id = uuid.uuid4().hex
    job: Dict[str, object] = {
        "job_id": job_id,
        "tg_bot_token": bot_tok,
        "tg_chat_id": chat_id,
        "tg_files": tg_files,
        "template": template,
        "target_mb_per_pdf": float(target_mb_per_pdf or 4.0),
        "status_msg_id": int(status_msg_id or 0),
        "callback_url": callback_url.strip(),
        "unit_rate": float(unit_rate or 10.0),
        "label_color": label_color.strip(),
        "white_halo": _parse_bool_flag(white_halo),
    }
    th = threading.Thread(target=_run_async_batch_pack_job, args=(job,), daemon=True)
    th.start()
    return {
        "ok": True,
        "accepted": True,
        "version": "2.4.9",
        "job_id": job_id,
        "pdf_count": len(tg_files),
        "target_mb_per_pdf": float(target_mb_per_pdf or 4.0),
    }
