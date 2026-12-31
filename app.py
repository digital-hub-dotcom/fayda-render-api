"""
Fayda Render API — FastAPI backend for:
  1) Portrait background removal:  POST /api/remove           (multipart field: "file")
  2) Bot & Web PDF -> ID Card PNG: POST /api/render-card-png  (multipart field: "file", template, mode, target_mb)
  3) Health check:                 GET  /health  &  GET /

Optimized for Render Free Tier (512 MB RAM) using u2netp by default with automatic memory cleanup
and graceful near-white portrait cutout fallback.
"""
import gc
import io
import os
import re
import struct
import threading
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

MODEL_NAME = os.getenv("REMBG_MODEL", "u2netp").strip() or "u2netp"
ALPHA_MATTING = os.getenv("ALPHA_MATTING", "0").strip() == "1"
POST_PROCESS_MASK = os.getenv("POST_PROCESS_MASK", "0").strip() == "1"
FORCE_REMBG = os.getenv("FORCE_REMBG", "0").strip() == "1"
HERE = Path(__file__).resolve().parent

app = FastAPI(title="Fayda Render API", version="2.2.3")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_session = None
_render_lock = threading.Lock()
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


def _split_script_runs(text: str) -> List[Tuple[str, bool]]:
    """Split mixed Amharic | English strings so Ethiopic uses NotoSansEthiopic and Latin uses NotoSans/DejaVu."""
    runs: List[Tuple[str, bool]] = []
    cur = ""
    cur_eth: Optional[bool] = None
    for ch in text:
        is_eth = ("\u1200" <= ch <= "\u137f")
        if ch in " |:/-.,()0123456789" and cur_eth is not None:
            is_eth = cur_eth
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
    """Detect clean studio/white/plain borders so we can skip heavy ONNX inference on 0.1 vCPU."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w < 16 or h < 16:
        return False, (255.0, 255.0, 255.0)
    samples = []
    step_x = max(1, w // 18)
    step_y = max(1, h // 18)
    px = rgb.load()
    for x in range(0, w, step_x):
        samples.append(px[x, min(2, h - 1)])
    for y in range(0, int(h * 0.48), step_y):
        samples.append(px[min(2, w - 1), y])
        samples.append(px[max(0, w - 3), y])
    n = float(len(samples))
    mr = sum(c[0] for c in samples) / n
    mg = sum(c[1] for c in samples) / n
    mb = sum(c[2] for c in samples) / n
    vr = sum((c[0] - mr) ** 2 for c in samples) / n
    vg = sum((c[1] - mg) ** 2 for c in samples) / n
    vb = sum((c[2] - mb) ** 2 for c in samples) / n
    max_std = max(vr, vg, vb) ** 0.5
    is_light_or_plain = (min(mr, mg, mb) >= 185.0 and max_std <= 20.0) or (max_std <= 11.0)
    return is_light_or_plain, (mr, mg, mb)


def _fallback_white_cutout(img: Image.Image, bg_hint: Optional[Tuple[float, float, float]] = None, tol: float = 95.0) -> Image.Image:
    """Fast pure-Pillow border floodfill removal for clean studio/white/uniform backgrounds."""
    rgba = img.convert("RGBA")
    w, h = rgba.size
    px = rgba.load()
    if bg_hint is not None:
        bg_r, bg_g, bg_b = bg_hint
    else:
        corners = [px[min(2, w - 1), min(2, h - 1)][:3], px[max(0, w - 3), min(2, h - 1)][:3], px[min(2, w - 1), min(h - 1, h // 3)][:3], px[max(0, w - 3), min(h - 1, h // 3)][:3]]
        bg_r = sum(c[0] for c in corners) / 4.0
        bg_g = sum(c[1] for c in corners) / 4.0
        bg_b = sum(c[2] for c in corners) / 4.0
        if min(bg_r, bg_g, bg_b) < 165:
            return rgba

    visited = bytearray(w * h)
    # Seed top edge and upper left/right margins
    stack = [(x, 0) for x in range(0, w, max(1, w // 24))]
    stack.extend([(0, y) for y in range(0, int(h * 0.6), max(1, h // 20))])
    stack.extend([(w - 1, y) for y in range(0, int(h * 0.6), max(1, h // 20))])
    while stack:
        x, y = stack.pop()
        if x < 0 or x >= w or y < 0 or y >= h:
            continue
        idx = y * w + x
        if visited[idx]:
            continue
        visited[idx] = 1
        r, g, b, _ = px[x, y]
        dist = abs(r - bg_r) + abs(g - bg_g) + abs(b - bg_b)
        if dist < tol:
            px[x, y] = (r, g, b, 0)
            stack.append((x + 1, y))
            stack.append((x - 1, y))
            stack.append((x, y + 1))
            stack.append((x, y - 1))
    return rgba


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
    if not target_bytes or len(png_bytes) >= target_bytes:
        return png_bytes
    if len(png_bytes) < 33 or png_bytes[:4] != b"\x89PNG" or png_bytes[-8:-4] != b"IEND":
        return png_bytes
    iend_pos = len(png_bytes) - 12
    need = target_bytes - len(png_bytes)
    if need <= 12:
        return png_bytes
    data = b"\x00" * (need - 12)
    chunk_type = b"fAYd"
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    chunk = struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)
    return png_bytes[:iend_pos] + chunk + png_bytes[iend_pos:]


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


def _make_sn(fan_digits: str) -> str:
    digits = re.sub(r"\D", "", fan_digits or "")
    h = 2166136261
    for ch in (digits or "0000000000000000"):
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return str(10000000 + (h % 89999999))


def parse_fayda_pdf_text(full_text: str) -> Dict[str, str]:
    txt = str(full_text or "")
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in txt.splitlines() if ln.strip()]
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

    m_fan = re.search(r"\b(\d{4})\s?(\d{4})\s?(\d{4})\s?(\d{4})\b", flat)
    if m_fan:
        out["fan_number"] = "".join(m_fan.groups())

    m_fin = re.search(r"\bFIN\s*[:\-]?\s*(\d{4})[\s\-]?(\d{4})[\s\-]?(\d{4})\b", flat, re.I)
    if not m_fin:
        m_fin = re.search(r"(?<!\d)(\d{4})[\s\-](\d{4})[\s\-](\d{4})(?!\d)", flat)
    if m_fin:
        out["id_number"] = f"{m_fin.group(1)}-{m_fin.group(2)}-{m_fin.group(3)}"

    m_sn = re.search(r"\bSN\s*[:\-]?\s*(\d{6,12})\b", flat, re.I)
    if m_sn:
        out["serial_number"] = m_sn.group(1)

    m_ph = re.search(r"(?:\+?251|0)([79]\d{8})\b", flat)
    if m_ph:
        out["phone_number"] = "0" + m_ph.group(1)

    if re.search(r"\bFemale\b|ሴት", flat, re.I):
        out["sex"] = "Female"
        out["sex_am"] = "ሴት"
    elif re.search(r"\bMale\b|ወንድ", flat, re.I):
        out["sex"] = "Male"
        out["sex_am"] = "ወንድ"

    ec_dates = re.findall(r"\b\d{1,2}/\d{1,2}/\d{4}\b|\b20\d{2}/\d{2}/\d{2}\b", flat)
    gc_dates = re.findall(r"\b(?:19|20)\d{2}/(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|\d{2})/\d{1,2}\b", flat, re.I)
    if ec_dates:
        out["date_of_birth_eth"] = ec_dates[0]
    if gc_dates:
        out["date_of_birth"] = _fmt_gc_date(gc_dates[0])
    for d in ec_dates[1:]:
        yr_m = re.search(r"(\d{4})", d)
        yr = int(yr_m.group(1)) if yr_m else 0
        if not out["expiry_date_eth"] and yr >= 2024 and d != out["date_of_birth_eth"]:
            out["expiry_date_eth"] = d
        elif not out["date_of_issue_eth"] and d not in (out["date_of_birth_eth"], out["expiry_date_eth"]):
            out["date_of_issue_eth"] = d
    for d in gc_dates[1:]:
        fd = _fmt_gc_date(d)
        yr = int(fd[:4]) if fd[:4].isdigit() else 0
        if not out["expiry_date"] and yr >= 2028 and fd != out["date_of_birth"]:
            out["expiry_date"] = fd
        elif not out["date_of_issue"] and fd not in (out["date_of_birth"], out["expiry_date"]):
            out["date_of_issue"] = fd

    skip_re = re.compile(
        r"Ethiopian|Digital|ID\s*Card|National|Demographic|Full\s*Name|Date\s*of|Sex|Phone|Nationality|"
        r"Self\s*Declared|Address|Region|Zone|Woreda|Subcity|FIN|FAN|SN|Disclaimer|If\s*lost|"
        r"የኢትዮጵያ|ዲጂታል|መታወቂያ|ብሔራዊ|ሙሉ\s*ስም|የትውልድ|ጾታ|የሚያበቃበት|የተሰጠበት|ስልክ|ዜግነት|አድራሻ|ፋይዳ|ካርድ|ቁጥር",
        re.I,
    )
    for i, ln in enumerate(lines):
        if re.search(r"ሙሉ\s*ስም|Full\s*Name|First,\s*Middle", ln, re.I):
            for nxt in lines[i + 1 : i + 6]:
                if skip_re.search(nxt) or re.search(r"\d{4}", nxt):
                    continue
                if _has_ethiopic(nxt) and not out["full_name_am"]:
                    out["full_name_am"] = nxt
                elif not _has_ethiopic(nxt) and re.match(r"^[A-Za-z][A-Za-z\s'\-\.]{3,}$", nxt) and not out["full_name_en"]:
                    out["full_name_en"] = nxt
            break

    if not out["full_name_am"] or not out["full_name_en"]:
        for ln in lines:
            if skip_re.search(ln) or re.search(r"\d", ln):
                continue
            words = ln.split()
            if _has_ethiopic(ln) and 2 <= len(words) <= 4 and not out["full_name_am"]:
                out["full_name_am"] = ln
            elif not _has_ethiopic(ln) and 2 <= len(words) <= 4 and all(re.match(r"^[A-Za-z'\-\.]+$", w) for w in words) and not out["full_name_en"]:
                out["full_name_en"] = ln

    addr_am: List[str] = []
    addr_en: List[str] = []
    addr_start = -1
    for i, ln in enumerate(lines):
        if re.search(r"አድራሻ|Address|Region|ክልል", ln, re.I):
            addr_start = i + 1
            break
    if addr_start >= 0:
        for ln in lines[addr_start : addr_start + 14]:
            if re.search(r"^FIN\b|^SN\b|If\s*lost|ይህ\s*መታወቂያ|Disclaimer", ln, re.I):
                break
            if skip_re.search(ln) or re.match(r"^[\d\s\-/]+$", ln):
                continue
            if _has_ethiopic(ln):
                addr_am.append(ln)
            elif re.match(r"^[A-Za-z0-9\s\-–—',./]+$", ln):
                addr_en.append(ln)

    if len(addr_am) >= 1: out["region_am"] = addr_am[0]
    if len(addr_am) >= 2: out["zone_am"] = addr_am[1]
    if len(addr_am) >= 3: out["woreda_am"] = addr_am[2]
    if len(addr_en) >= 1: out["region"] = addr_en[0]
    if len(addr_en) >= 2: out["zone"] = addr_en[1]
    if len(addr_en) >= 3: out["woreda"] = addr_en[2]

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


def render_id_card_pair(
    fields: Dict[str, str],
    portrait: Optional[Image.Image],
    qr_img: Optional[Image.Image],
    template_id: str = "1",
    mode: str = "color",
    return_meta: bool = False,
):
    S = 1.35
    CW, CH, GAP = int(round(1024 * S)), int(round(644 * S)), int(round(64 * S))
    sx = lambda v: v * S
    sy = lambda v: v * S

    is_tpl2 = str(template_id).strip() == "2"
    INK = (11, 15, 20, 255)
    OLIVE = (142, 159, 110, 255) if is_tpl2 else (91, 88, 34, 255)
    TEAL = (15, 95, 107, 255) if is_tpl2 else (11, 79, 100, 255)

    front_bg = _load_asset("template_1_front_clean.jpg")
    back_bg = _load_asset("template_1_back_clean.jpg")
    front = front_bg.resize((CW, CH), Image.Resampling.LANCZOS) if front_bg else Image.new("RGBA", (CW, CH), (188, 238, 214, 255))
    back = back_bg.resize((CW, CH), Image.Resampling.LANCZOS) if back_bg else Image.new("RGBA", (CW, CH), (179, 224, 206, 255))

    def _tint_rgba(im_src: Image.Image, target_rgb: Tuple[int, int, int], strength: float = 0.85) -> Image.Image:
        rgba = im_src.convert("RGBA")
        _, _, _, a_c = rgba.split()
        lum = rgba.convert("L")
        tr, tg, tb = target_rgb
        nr = lum.point(lambda p: int(min(255, max(0, p * (1.0 - strength) + (tr * (0.65 + 0.35 * p / 255.0)) * strength))))
        ng = lum.point(lambda p: int(min(255, max(0, p * (1.0 - strength) + (tg * (0.65 + 0.35 * p / 255.0)) * strength))))
        nb = lum.point(lambda p: int(min(255, max(0, p * (1.0 - strength) + (tb * (0.65 + 0.35 * p / 255.0)) * strength))))
        return Image.merge("RGBA", (nr, ng, nb, a_c))

    if is_tpl2:
        front = ImageEnhance.Brightness(front).enhance(1.03)
        back = ImageEnhance.Contrast(back).enhance(1.04)

    star_im = _load_asset("star_watermark_v411.png")
    if star_im is not None:
        st_sz = int(round(sx(310)))
        st_r = star_im.resize((st_sz, st_sz), Image.Resampling.LANCZOS)
        r_ch, g_ch, b_ch, a_ch = st_r.split()
        if is_tpl2:
            r_ch = r_ch.point(lambda p: int(min(255, 195 + p * 0.24)))
            g_ch = g_ch.point(lambda p: int(min(255, 222 + p * 0.13)))
            b_ch = b_ch.point(lambda p: int(min(255, 212 + p * 0.17)))
        a_ch = a_ch.point(lambda p: int(p * (0.34 if is_tpl2 else 0.20)))
        st_r = Image.merge("RGBA", (r_ch, g_ch, b_ch, a_ch))
        front.alpha_composite(st_r, (int(round(sx(642))), int(round(sy(158)))))

    flag_im = _load_asset("flag_et.png")
    if flag_im is not None:
        front.alpha_composite(flag_im.resize((int(round(sx(142))), int(round(sy(74.5)))), Image.Resampling.LANCZOS), (int(round(sx(62))), int(round(sy(19.5)))))

    nid_im = _load_asset("nid_logo.png")
    if nid_im is not None:
        nr = int(round(sx(73)))
        nid_draw = _tint_rgba(nid_im, (15, 95, 107), strength=0.72) if is_tpl2 else nid_im
        front.alpha_composite(nid_draw.resize((nr, nr), Image.Resampling.LANCZOS), (int(round(sx(774 - 36.5))), int(round(sy(58 - 36.5)))))

    df = ImageDraw.Draw(front)
    db = ImageDraw.Draw(back)

    draw_text_fit(df, "ብሔራዊ መታወቂያ", sx(884), sy(50), sy(17.5), TEAL, bold=True, align="center", max_w=sx(166))
    draw_text_fit(df, "National ID", sx(884), sy(76), sy(21.5), TEAL, bold=True, align="center", max_w=sx(166))
    draw_text_fit(df, "የኢትዮጵያ ዲጂታል መታወቂያ ካርድ", sx(476), sy(54), sy(24), INK, bold=True, align="center", max_w=sx(520))
    draw_text_fit(df, "Ethiopian Digital ID Card", sx(476), sy(87), sy(26), INK, bold=True, align="center", max_w=sx(520))

    if fields.get("date_of_issue_eth") or fields.get("date_of_issue"):
        v_strip = Image.new("RGBA", (int(round(sy(560))), int(round(sx(48)))), (0, 0, 0, 0))
        dv = ImageDraw.Draw(v_strip)
        draw_text_fit(dv, "የተሰጠበት ቀን:", 4, int(round(sx(34))), sy(17.5), OLIVE, bold=True)
        draw_text_fit(dv, fields.get("date_of_issue_eth", ""), sx(126), int(round(sx(34))), sy(17.5), INK, bold=True)
        draw_text_fit(dv, "Date of issue:", sx(280), int(round(sx(34))), sy(17.5), OLIVE, bold=True)
        draw_text_fit(dv, fields.get("date_of_issue", ""), sx(426), int(round(sx(34))), sy(17.5), INK, bold=True)
        v_rot = v_strip.rotate(90, expand=True)
        front.alpha_composite(v_rot, (int(round(sx(5))), int(round(sy(22)))))

    cutout_mode = "none"
    if portrait is not None:
        p_cut, cutout_mode = cutout_portrait_with_mode(portrait)
        if mode.lower() == "bw":
            alpha = p_cut.split()[-1]
            p_cut = p_cut.convert("L").convert("RGBA")
            p_cut.putalpha(alpha)

        def paste_contain(dst: Image.Image, src: Image.Image, bx: int, by: int, bw: int, bh: int):
            sw, sh = src.size
            sc = min(bw / max(1, sw), bh / max(1, sh))
            nw, nh = max(1, int(round(sw * sc))), max(1, int(round(sh * sc)))
            rs = src.resize((nw, nh), Image.Resampling.LANCZOS)
            ox = bx + (bw - nw) // 2
            oy = by + (bh - nh)
            dst.alpha_composite(rs, (ox, oy))

        paste_contain(front, p_cut, int(round(sx(58))), int(round(sy(120))), int(round(sx(316))), int(round(sy(456))))
        paste_contain(front, p_cut, int(round(sx(822))), int(round(sy(454))), int(round(sx(98))), int(round(sy(122))))

    fayda_im = _load_asset("fayda_wordmark.png")
    if fayda_im is not None:
        fw_src = _tint_rgba(fayda_im, (138, 134, 73), strength=0.92) if is_tpl2 else fayda_im
        fw_im = fw_src.resize((int(round(sx(156))), int(round(sy(62)))), Image.Resampling.LANCZOS)
        front.alpha_composite(fw_im, (int(round(sx(791))), int(round(sy(382)))))

    lbl_bold = not is_tpl2
    draw_text_fit(df, "ሙሉ ስም | Full Name", sx(398), sy(152), sy(20), OLIVE, bold=lbl_bold, max_w=sx(520))
    draw_text_fit(df, fields.get("full_name_am", ""), sx(398), sy(187), sy(25), INK, bold=True, max_w=sx(520))
    draw_text_fit(df, fields.get("full_name_en", ""), sx(398), sy(222), sy(26), INK, bold=True, max_w=sx(520))

    draw_text_fit(df, "የትውልድ ቀን | Date of Birth", sx(398), sy(258), sy(20), OLIVE, bold=lbl_bold, max_w=sx(420))
    dob_txt = " | ".join([x for x in [fields.get("date_of_birth_eth", ""), fields.get("date_of_birth", "")] if x])
    draw_text_fit(df, dob_txt, sx(398), sy(293), sy(25.5), INK, bold=True, max_w=sx(420))

    draw_text_fit(df, "ጾታ | Sex", sx(398), sy(326), sy(20), OLIVE, bold=lbl_bold, max_w=sx(320))
    sex_txt = " | ".join([x for x in [fields.get("sex_am", ""), fields.get("sex", "")] if x])
    draw_text_fit(df, sex_txt, sx(398), sy(359), sy(26), INK, bold=True, max_w=sx(320))

    draw_text_fit(df, "የሚያበቃበት ቀን | Date of Expiry", sx(398), sy(397), sy(20), OLIVE, bold=lbl_bold, max_w=sx(420))
    exp_txt = " | ".join([x for x in [fields.get("expiry_date_eth", ""), fields.get("expiry_date", "")] if x])
    draw_text_fit(df, exp_txt, sx(398), sy(430), sy(25.5), INK, bold=True, max_w=sx(420))

    draw_text_fit(df, "ካርድ", sx(397), sy(501), sy(21), OLIVE, bold=True, max_w=sx(46))
    draw_text_fit(df, "ቁጥር", sx(397), sy(529), sy(21), OLIVE, bold=True, max_w=sx(46))
    draw_text_fit(df, "FAN", sx(397), sy(557), sy(21), OLIVE, bold=True, max_w=sx(46))

    fan_raw = re.sub(r"\D", "", fields.get("fan_number", "")) or "0000000000000000"
    fan_disp = " ".join(fan_raw[i : i + 4] for i in range(0, len(fan_raw), 4))
    df.rounded_rectangle([int(round(sx(450))), int(round(sy(469))), int(round(sx(450 + 269))), int(round(sy(469 + 107)))], radius=int(round(sx(10))), fill=(255, 255, 255, 255))
    draw_text_fit(df, fan_disp, sx(450 + 134.5), sy(494), sy(21), INK, bold=True, align="center", max_w=sx(248))
    draw_code128b(df, fan_raw, int(round(sx(462))), int(round(sy(504))), int(round(sx(246))), int(round(sy(62))), fill=INK)

    # BACK CARD
    draw_text_fit(db, "ስልክ | Phone Number", sx(55), sy(66), sy(21), OLIVE, bold=lbl_bold, max_w=sx(384))
    draw_text_fit(db, fields.get("phone_number", ""), sx(55), sy(100), sy(29), INK, bold=True, max_w=sx(384))

    draw_text_fit(db, "ዜግነት | Nationality", sx(55), sy(134), sy(21), OLIVE, bold=lbl_bold, max_w=sx(384))
    draw_text_fit(db, "(በተገለጸው መሰረት | Self Declared)", sx(55), sy(155), sy(15.5), OLIVE, bold=lbl_bold, max_w=sx(384))
    nat_txt = f"{fields.get('nationality_am', 'ኢትዮጵያዊ')} | {fields.get('nationality', 'Ethiopian')}"
    draw_text_fit(db, nat_txt, sx(55), sy(187), sy(27), INK, bold=True, max_w=sx(384))

    db.rounded_rectangle([int(round(sx(448))), int(round(sy(29))), int(round(sx(448 + 513))), int(round(sy(29 + 514)))], radius=int(round(sx(12))), fill=(255, 255, 255, 255))
    qx, qy, qw, qh = int(round(sx(467))), int(round(sy(48))), int(round(sx(477))), int(round(sy(476)))
    if qr_img is not None:
        back.paste(qr_img.convert("RGBA").resize((qw, qh), Image.Resampling.NEAREST), (qx, qy))
    else:
        try:
            import qrcode
            qr = qrcode.QRCode(border=1)
            qr.add_data(fields.get("id_number") or fan_raw)
            qr.make(fit=True)
            qim = qr.make_image(fill_color="black", back_color="white").convert("RGBA").resize((qw, qh), Image.Resampling.NEAREST)
            back.paste(qim, (qx, qy))
        except Exception:
            pass

    draw_text_fit(db, "አድራሻ | Address", sx(55), sy(224), sy(21), OLIVE, bold=lbl_bold, max_w=sx(384))
    addr_pairs = [
        (fields.get("region_am", ""), fields.get("region", "")),
        (fields.get("zone_am", ""), fields.get("zone", "")),
        (fields.get("woreda_am", ""), fields.get("woreda", "")),
    ]
    cur_y = 258.0
    addr_sz = 27.5
    for am_v, en_v in addr_pairs:
        if am_v:
            for ln in _wrap_text(db, am_v, int(round(sy(addr_sz))), sx(384), bold=True):
                if cur_y <= 492:
                    draw_text_fit(db, ln, sx(55), sy(cur_y), sy(addr_sz), INK, bold=True, max_w=sx(384))
                cur_y += 28.0
        if en_v:
            for ln in _wrap_text(db, en_v, int(round(sy(addr_sz))), sx(384), bold=True):
                if cur_y <= 492:
                    draw_text_fit(db, ln, sx(55), sy(cur_y), sy(addr_sz), INK, bold=True, max_w=sx(384))
                cur_y += 30.0
        if am_v or en_v:
            cur_y += 14.0

    db.rounded_rectangle([int(round(sx(55))), int(round(sy(510))), int(round(sx(55 + 289))), int(round(sy(510 + 37)))], radius=int(round(sx(7))), fill=(255, 255, 255, 255))
    draw_text_fit(db, "ፋይዳ", sx(82), sy(524), sy(10), INK, bold=True, align="center", max_w=sx(48))
    draw_text_fit(db, "ልዩ ቁጥር", sx(82), sy(537), sy(10), INK, bold=True, align="center", max_w=sx(48))
    db.line([int(round(sx(110))), int(round(sy(515))), int(round(sx(110))), int(round(sy(542)))], fill=(136, 136, 136, 255), width=max(2, int(round(S * 1.5))))
    fin_digits = re.sub(r"\D", "", fields.get("id_number", ""))
    fin_disp = f"{fin_digits[:4]}-{fin_digits[4:8]}-{fin_digits[8:12]}" if len(fin_digits) == 12 else fields.get("id_number", "")
    draw_text_fit(db, f"FIN {fin_disp}".strip(), sx(118), sy(536), sy(22), INK, bold=True, max_w=sx(218))

    draw_text_fit(
        db,
        "ይህ መታወቂያ ጠፍቶ ካገኛችሁት በአቅራቢያዎ ላለ ፖሊስ ጣቢያ ወይም ለተቋሙ ያስረክቡ። ለተጨማሪ 9779 ላይ ይደውሉ ወይም id.et/cardprint ይጎብኙ።",
        sx(55), sy(577), sy(12.2), (17, 24, 39, 255), bold=True, max_w=sx(692),
    )
    draw_text_fit(
        db,
        "If lost and found, please return to nearby police station or to the institution. Call 9779 or visit id.et/cardprint for more.",
        sx(55), sy(597), sy(12.2), (17, 24, 39, 255), bold=True, max_w=sx(692),
    )

    db.rounded_rectangle([int(round(sx(764))), int(round(sy(564))), int(round(sx(764 + 200))), int(round(sy(564 + 36)))], radius=int(round(sx(7))), fill=(255, 255, 255, 255))
    draw_text_fit(db, "SN :", sx(778), sy(588), sy(17), OLIVE, bold=True, max_w=sx(42))
    sn_val = fields.get("serial_number") or _make_sn(fan_raw)
    draw_text_fit(db, sn_val, sx(816), sy(589), sy(22), INK, bold=True, max_w=sx(140))

    pair = Image.new("RGB", (CW * 2 + GAP, CH), (255, 255, 255))
    pair.paste(front.convert("RGB"), (0, 0))
    pair.paste(back.convert("RGB"), (CW + GAP, 0))
    if return_meta:
        return pair, {"cutout_mode": cutout_mode}
    return pair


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
        "version": "2.2.3",
        "model": MODEL_NAME,
        "alpha_matting": ALPHA_MATTING,
        "post_process_mask": POST_PROCESS_MASK,
        "force_rembg": FORCE_REMBG,
        "render_card_png": True,
        "ethiopic_font": bool(fonts.get("am_bold") or fonts.get("am_reg")),
    }


@app.post("/api/remove")
async def api_remove(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        if not _render_lock.acquire(timeout=15):
            raise HTTPException(status_code=503, detail="Worker busy, please retry.")
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGBA")
            out, c_mode = cutout_portrait_with_mode(img)
            buf = io.BytesIO()
            out.save(buf, format="PNG", compress_level=1)
            res = buf.getvalue()
            del img, out, buf
            gc.collect()
            return Response(content=res, media_type="image/png", headers={"X-Cutout-Mode": c_mode})
        finally:
            _render_lock.release()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/render-card-png")
async def api_render_card_png(
    file: UploadFile = File(...),
    template: str = Form("1"),
    mode: str = Form("color"),
    target_mb: float = Form(4.0),
):
    raw = await file.read()
    if not raw or not raw.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Valid Fayda PDF file required")
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        full_text = "\n".join((p.extract_text() or "") for p in reader.pages)
        fields = parse_fayda_pdf_text(full_text)

        extracted_imgs: List[Image.Image] = []
        for page in reader.pages:
            for imf in getattr(page, "images", []):
                try:
                    im = Image.open(io.BytesIO(imf.data)).convert("RGBA")
                    extracted_imgs.append(im)
                except Exception:
                    pass

        portrait: Optional[Image.Image] = None
        qr_img: Optional[Image.Image] = None
        for im in extracted_imgs:
            w, h = im.size
            ratio = w / max(1, h)
            if 0.90 <= ratio <= 1.12 and w >= 160:
                if qr_img is None or w * h > qr_img.size[0] * qr_img.size[1]:
                    qr_img = im
            elif 0.55 <= ratio <= 0.95 and h >= 120:
                if portrait is None or w * h > portrait.size[0] * portrait.size[1]:
                    portrait = im

        t0 = time.perf_counter()
        if not _render_lock.acquire(timeout=15):
            raise HTTPException(status_code=503, detail="Render worker busy, please retry in a few seconds.")
        try:
            pair, meta = render_id_card_pair(fields, portrait, qr_img, template_id=template, mode=mode, return_meta=True)
            target_bytes = int(max(1.0, min(25.0, float(target_mb or 4.0))) * 1024 * 1024)
            out_bytes = encode_png_exact_target(pair, target_bytes)
            render_ms = int((time.perf_counter() - t0) * 1000)
            del pair, extracted_imgs
            gc.collect()
            return Response(
                content=out_bytes,
                media_type="image/png",
                headers={
                    "X-Render-Ms": str(render_ms),
                    "X-Cutout-Mode": str(meta.get("cutout_mode", "none")),
                },
            )
        finally:
            _render_lock.release()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
