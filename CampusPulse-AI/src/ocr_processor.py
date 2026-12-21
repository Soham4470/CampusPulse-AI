"""
ocr_processor.py
----------------
Optional OCR support for scanned / image-only PDF pages using pytesseract.

Design:
    - OCR is OPTIONAL. If Tesseract is not installed, the app still works
      fully for text-based PDFs. OCR simply adds the ability to handle
      scanned documents.
    - Called from pdf_processor.py when a page has no extractable text.
    - Each scanned page is rendered to an image by PyMuPDF, then passed
      to pytesseract for text recognition.
    - Rendered image dimensions are capped to prevent excessive memory use on
      oversized poster/blueprint pages.
    - Page numbers are preserved exactly as they were in the original PDF.
    - Supports English, Hindi (hin), and Gujarati (guj) if the corresponding
      Tesseract language packs are installed.

Key public functions:
    is_ocr_available()                        -> bool
    get_ocr_status()                          -> dict
    ocr_page(fitz_page, language="English")   -> str
    get_ocr_instructions()                    -> str
    LANGUAGE_CODES                            -> dict  (display -> tesseract code)
"""

import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional imports — graceful degradation if not installed
# ---------------------------------------------------------------------------

try:
    import pytesseract
    _PYTESSERACT_AVAILABLE = True
except ImportError:
    pytesseract = None
    _PYTESSERACT_AVAILABLE = False

try:
    from PIL import Image
    _PILLOW_AVAILABLE = True
except ImportError:
    Image = None
    _PILLOW_AVAILABLE = False

try:
    import pymupdf as fitz
except ImportError:
    import fitz

# ---------------------------------------------------------------------------
# Language mapping & rendering limits
# ---------------------------------------------------------------------------

LANGUAGE_CODES = {
    "English": "eng",
    "Hindi": "hin",
    "Gujarati": "guj",
}

# Default Tesseract DPI — 300 is standard for OCR quality
_OCR_DPI = 300

# Maximum rendered image width or height in pixels to prevent memory DoS
# on giant PDF pages (e.g. A0 posters).
_MAX_OCR_DIMENSION = 3500

# Cached availability check (avoids spawning `tesseract --version` on every rerun)
_tesseract_available_cache = None
_installed_langs_cache = None


def _reset_ocr_cache() -> None:
    """Reset cached Tesseract availability/language checks (useful for tests)."""
    global _tesseract_available_cache, _installed_langs_cache
    _tesseract_available_cache = None
    _installed_langs_cache = None


def _get_installed_languages() -> list:
    """Return cached list of installed Tesseract language codes."""
    global _installed_langs_cache
    if _installed_langs_cache is not None:
        return list(_installed_langs_cache)
    try:
        langs = pytesseract.get_languages(config="")
        _installed_langs_cache = list(langs) if langs else ["eng"]
    except Exception:
        _installed_langs_cache = ["eng"]
    return list(_installed_langs_cache)


# ---------------------------------------------------------------------------
# Availability check
# ---------------------------------------------------------------------------

def is_ocr_available() -> bool:
    """
    Return True if pytesseract, Pillow, and the Tesseract binary are all
    available. Result is cached for the process lifetime to avoid repeated
    subprocess checks.
    """
    global _tesseract_available_cache
    if not _PYTESSERACT_AVAILABLE or not _PILLOW_AVAILABLE:
        return False
    if _tesseract_available_cache is not None:
        return _tesseract_available_cache
    try:
        pytesseract.get_tesseract_version()
        _tesseract_available_cache = True
    except Exception:
        _tesseract_available_cache = False
    return _tesseract_available_cache


def get_ocr_status() -> dict:
    """
    Return a detailed status dict for display in the UI and diagnostics.

    Returns:
        {
            "available": bool,
            "pytesseract_installed": bool,
            "pillow_installed": bool,
            "tesseract_binary": bool,
            "installed_languages": list[str],
            "message": str,
        }
    """
    result = {
        "available": False,
        "pytesseract_installed": _PYTESSERACT_AVAILABLE,
        "pillow_installed": _PILLOW_AVAILABLE,
        "tesseract_binary": False,
        "installed_languages": [],
        "message": "",
    }

    if not _PYTESSERACT_AVAILABLE:
        result["message"] = (
            "pytesseract is not installed. "
            "Run: pip install pytesseract"
        )
        return result

    if not _PILLOW_AVAILABLE:
        result["message"] = (
            "Pillow is not installed. "
            "Run: pip install pillow"
        )
        return result

    if not is_ocr_available():
        result["message"] = (
            "Tesseract OCR binary not found. "
            "See README.md for installation instructions."
        )
        return result

    result["tesseract_binary"] = True
    result["installed_languages"] = _get_installed_languages()
    result["available"] = True
    result["message"] = (
        f"OCR available. Installed language packs: "
        f"{', '.join(result['installed_languages'])}"
    )
    return result


# ---------------------------------------------------------------------------
# Core OCR function
# ---------------------------------------------------------------------------

def _compute_ocr_scale(page_rect) -> float:
    """
    Compute a safe rendering scale targeting _OCR_DPI while capping either
    image dimension to _MAX_OCR_DIMENSION pixels.
    """
    scale = _OCR_DPI / 72.0
    width = float(getattr(page_rect, "width", 0) or 0)
    height = float(getattr(page_rect, "height", 0) or 0)
    max_pt = max(width, height)
    if max_pt > 0 and max_pt * scale > _MAX_OCR_DIMENSION:
        scale = _MAX_OCR_DIMENSION / max_pt
    return max(scale, 0.25)


def ocr_page(fitz_page, language: str = "English") -> str:
    """
    Run OCR on a single PyMuPDF page object.

    Args:
        fitz_page : A fitz.Page object (not yet closed).
        language  : App display language ("English", "Hindi", "Gujarati").
                    Mapped to Tesseract language code internally.

    Returns:
        Extracted text string, or "" if OCR fails or is unavailable.

    Notes:
        - For Hindi/Gujarati pages, combines with 'eng' (e.g. 'hin+eng') if
          both language packs are installed so English dates/numbers stay sharp.
        - If a requested language pack is unavailable, falls back to "eng".
        - Never raises — always returns a string.
    """
    if not is_ocr_available():
        logger.debug("OCR not available, skipping page.")
        return ""

    base_code = LANGUAGE_CODES.get(language, "eng")
    installed = set(_get_installed_languages())
    if base_code != "eng" and base_code in installed and "eng" in installed:
        lang_code = f"{base_code}+eng"
    elif base_code in installed:
        lang_code = base_code
    else:
        lang_code = "eng"

    try:
        scale = _compute_ocr_scale(getattr(fitz_page, "rect", None))
        matrix = fitz.Matrix(scale, scale)
        pix = fitz_page.get_pixmap(matrix=matrix, alpha=False)

        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        try:
            text = pytesseract.image_to_string(img, lang=lang_code)
        except pytesseract.TesseractError as lang_err:
            logger.warning(
                "Tesseract language pack '%s' failed, falling back to 'eng': %s",
                lang_code, lang_err,
            )
            text = pytesseract.image_to_string(img, lang="eng")

        return text.strip()

    except Exception as exc:
        logger.error("OCR failed on page: %s", type(exc).__name__)
        return ""


# ---------------------------------------------------------------------------
# Setup instructions
# ---------------------------------------------------------------------------

def get_ocr_instructions() -> str:
    """Return a markdown-formatted setup guide for displaying in the UI."""
    return """
### Setting up OCR for Scanned PDFs

OCR (Optical Character Recognition) lets CampusPulse AI read scanned PDF pages
that contain images of text rather than actual text characters.

#### Step 1 — Install Tesseract OCR

**Windows:**
1. Download the installer from: https://github.com/UB-Mannheim/tesseract/wiki
2. Run the installer. During installation, check the boxes for additional
   language packs if you need Hindi or Gujarati support.
3. Add the Tesseract installation folder to your PATH, e.g.:
   `C:\\Program Files\\Tesseract-OCR`

**Verify installation:**
```
tesseract --version
```

#### Step 2 — Install Python package

```powershell
pip install pytesseract
```

> Pillow is already installed as a Streamlit dependency.

#### Step 3 — Install language packs (optional)

For Hindi OCR: select **hin** (Hindi) during Tesseract installation.
For Gujarati OCR: select **guj** (Gujarati) during Tesseract installation.

Alternatively, download `.traineddata` files from:
https://github.com/tesseract-ocr/tessdata
and place them in your Tesseract `tessdata` folder.

#### Step 4 — Restart the application

After installation, restart CampusPulse AI. The OCR feature will activate
automatically when a scanned PDF page is detected.

#### Notes
- OCR quality depends on scan quality. Blurry or low-resolution scans may
  produce poor results.
- OCR is applied only to pages that have no extractable text.
- CampusPulse AI never fabricates text. If OCR returns nothing, the page is
  treated as unreadable and the user is notified.
"""
