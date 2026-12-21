"""
pdf_processor.py
----------------
Handles PDF loading, security validation, and text extraction using PyMuPDF.

Each PDF page is extracted individually so we can track the page number
alongside the text for accurate citations.

Security & reliability safeguards:
    - Extension and PDF header (%PDF-) validation before parsing.
    - File size limit checked before reading full file buffers when possible.
    - Page count limit (MAX_PDF_PAGES) and extracted text limit
      (MAX_EXTRACTED_CHARS) to protect against malformed PDF bombs.
    - Filename sanitization (basename only, control characters removed) and
      duplicate filename deduplication for unambiguous citations.
    - Guaranteed PyMuPDF document closure via try/finally.

OCR integration:
    When a page has no extractable text (scanned), and OCR is available,
    ocr_processor.ocr_page() is called to attempt text recognition.
    OCR is completely optional — if Tesseract is not installed, the app
    falls back to a clear "scanned page" warning.

Key public functions:
    sanitize_filename(name)                       -> str
    validate_pdf_file(uploaded_file)              -> (bool, str)
    extract_text_from_pdf(file_bytes, filename)   -> dict
    process_multiple_pdfs(uploaded_files)         -> list
"""

import io
import os
import re
import logging

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24 (new import name)
except ImportError:
    import fitz  # PyMuPDF < 1.24 (legacy import name)

from src.ocr_processor import is_ocr_available, ocr_page

logger = logging.getLogger(__name__)

# Maximum file size allowed (in bytes). 20 MB is generous for a college PDF.
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB

# Maximum number of pages processed per PDF (mitigates page-count DoS / hangs).
MAX_PDF_PAGES = 200

# Maximum number of files processed in a single upload batch.
MAX_UPLOAD_FILES = 20

# Maximum extracted characters kept per document (mitigates decompression bombs).
MAX_EXTRACTED_CHARS = 1_000_000

# Minimum characters on a page to consider it "has text".
MIN_PAGE_TEXT_LENGTH = 10

# PDF magic bytes — standard PDF header prefix (%PDF-1.x / %PDF-2.x)
_PDF_MAGIC = b"%PDF-"

# Control characters to strip from uploaded filenames
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def sanitize_filename(name: str) -> str:
    """
    Sanitize an uploaded filename to prevent path traversal and control-char
    spoofing while keeping the display name readable.
    """
    if not isinstance(name, str) or not name.strip():
        return "document.pdf"
    # Replace Windows and POSIX separators, then take basename only
    cleaned = _CONTROL_CHARS_RE.sub("", name).replace("\\", "/")
    cleaned = os.path.basename(cleaned).strip()
    if not cleaned or cleaned in (".", ".."):
        return "document.pdf"
    return cleaned[:200]


def _deduplicate_filename(filename: str, seen_names: set) -> str:
    """Ensure every processed document in a batch has a unique filename."""
    candidate = filename
    if candidate not in seen_names:
        seen_names.add(candidate)
        return candidate

    stem, ext = os.path.splitext(filename)
    counter = 2
    while True:
        candidate = f"{stem} ({counter}){ext}"
        if candidate not in seen_names:
            seen_names.add(candidate)
            return candidate
        counter += 1


def validate_pdf_file(uploaded_file) -> tuple:
    """
    Validate a Streamlit UploadedFile before processing.

    Checks:
    1. File is not None and has a string filename.
    2. Filename ends with .pdf.
    3. File size (when exposed via .size) does not exceed MAX_FILE_SIZE_BYTES
       before reading the entire buffer into memory.
    4. File is not empty.
    5. File content starts with the PDF header (%PDF-).
    6. Actual byte length does not exceed MAX_FILE_SIZE_BYTES.

    Returns:
        (True, "") if the file is valid.
        (False, error_message) if the file is invalid.
    """
    if uploaded_file is None:
        return False, "No file provided."

    raw_name = getattr(uploaded_file, "name", None)
    safe_name = sanitize_filename(raw_name)
    if not isinstance(raw_name, str) or not raw_name.strip().lower().endswith(".pdf"):
        return False, (
            f"'{safe_name}' is not a PDF file. "
            "Please upload only .pdf files."
        )

    # Reject oversized files before loading the entire buffer into memory
    declared_size = getattr(uploaded_file, "size", None)
    if isinstance(declared_size, (int, float)) and declared_size > MAX_FILE_SIZE_BYTES:
        size_mb = declared_size / (1024 * 1024)
        return False, (
            f"'{safe_name}' is {size_mb:.1f} MB. "
            f"Maximum allowed size is {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
        )

    try:
        file_bytes = uploaded_file.getvalue()
    except Exception:
        return False, f"Could not read '{safe_name}'. Please try uploading it again."

    if not file_bytes:
        return False, f"'{safe_name}' appears to be an empty file."

    # Check PDF header magic bytes — rejects executables, ZIPs, HTML, etc.
    if not file_bytes.startswith(_PDF_MAGIC):
        return False, (
            f"'{safe_name}' does not appear to be a valid PDF file. "
            "The file contents do not match the PDF format."
        )

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        return False, (
            f"'{safe_name}' is {size_mb:.1f} MB. "
            f"Maximum allowed size is {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
        )

    return True, ""


def extract_text_from_pdf(
    file_bytes: bytes,
    filename: str,
    ocr_language: str = "English",
) -> dict:
    """
    Extract text from a PDF file, page by page.

    If a page has no extractable text AND OCR is available, OCR is applied
    automatically for that page.

    Args:
        file_bytes  : Raw bytes of the PDF file.
        filename    : Original filename (sanitized for display/citations).
        ocr_language: App language name for OCR ("English", "Hindi", "Gujarati").
                      Only used when OCR is available.

    Returns:
        A dict with keys:
            "filename"    : str   — sanitized filename
            "pages"       : list  — list of page dicts:
                                {"page_number": int, "text": str, "ocr_used": bool}
            "total_pages" : int   — total page count in the PDF
            "has_text"    : bool  — True if at least one page has text
            "warnings"    : list  — warning messages
            "error"       : str or None
            "ocr_applied" : bool  — True if OCR was used on at least one page
    """
    safe_name = sanitize_filename(filename)

    result = {
        "filename": safe_name,
        "pages": [],
        "total_pages": 0,
        "has_text": False,
        "warnings": [],
        "error": None,
        "ocr_applied": False,
    }

    if not file_bytes or not isinstance(file_bytes, (bytes, bytearray)):
        result["error"] = f"'{safe_name}' contains no readable PDF data."
        return result

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        result["error"] = (
            f"'{safe_name}' is {size_mb:.1f} MB. "
            f"Maximum allowed size is {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
        )
        return result

    doc = None
    try:
        pdf_stream = io.BytesIO(file_bytes)
        doc = fitz.open(stream=pdf_stream, filetype="pdf")
    except Exception as exc:
        logger.warning("Failed to open PDF '%s': %s", safe_name, type(exc).__name__)
        result["error"] = (
            f"Could not open '{safe_name}'. "
            "The file may be corrupted or not a valid PDF."
        )
        return result

    scanned_pages = []
    extractable_pages = 0
    ocr_pages = []
    total_chars = 0
    char_limit_hit = False

    try:
        total_pages = len(doc)
        result["total_pages"] = total_pages

        if total_pages == 0:
            result["error"] = f"'{safe_name}' has no pages."
            return result

        if doc.is_encrypted:
            result["error"] = (
                f"'{safe_name}' is password-protected. "
                "Please provide an unlocked version of the document."
            )
            return result

        pages_to_process = min(total_pages, MAX_PDF_PAGES)
        if total_pages > MAX_PDF_PAGES:
            result["warnings"].append(
                f"'{safe_name}' has {total_pages} pages. "
                f"Only the first {MAX_PDF_PAGES} pages were processed."
            )

        ocr_available = is_ocr_available()

        for page_index in range(pages_to_process):
            if total_chars >= MAX_EXTRACTED_CHARS:
                char_limit_hit = True
                break

            page = doc[page_index]
            page_number = page_index + 1

            try:
                text = page.get_text("text")
            except Exception:
                text = ""

            text = text.strip()

            if len(text) >= MIN_PAGE_TEXT_LENGTH:
                remaining = MAX_EXTRACTED_CHARS - total_chars
                if len(text) > remaining:
                    text = text[:remaining]
                    char_limit_hit = True
                total_chars += len(text)
                extractable_pages += 1
                result["pages"].append(
                    {
                        "page_number": page_number,
                        "text": text,
                        "ocr_used": False,
                    }
                )
            elif ocr_available:
                ocr_text = ocr_page(page, language=ocr_language)
                if ocr_text and len(ocr_text) >= MIN_PAGE_TEXT_LENGTH:
                    remaining = MAX_EXTRACTED_CHARS - total_chars
                    if len(ocr_text) > remaining:
                        ocr_text = ocr_text[:remaining]
                        char_limit_hit = True
                    total_chars += len(ocr_text)
                    extractable_pages += 1
                    result["ocr_applied"] = True
                    ocr_pages.append(page_number)
                    result["pages"].append(
                        {
                            "page_number": page_number,
                            "text": ocr_text,
                            "ocr_used": True,
                        }
                    )
                else:
                    scanned_pages.append(page_number)
            else:
                scanned_pages.append(page_number)
    except Exception as exc:
        logger.error("Error extracting text from '%s': %s", safe_name, type(exc).__name__)
        result["error"] = f"An error occurred while reading '{safe_name}'."
        return result
    finally:
        if doc is not None:
            doc.close()

    if char_limit_hit:
        result["warnings"].append(
            f"'{safe_name}' contained very large amounts of text and was "
            "truncated at the safety limit."
        )

    if ocr_pages:
        result["warnings"].append(
            f"'{safe_name}': OCR was applied to pages {ocr_pages}. "
            "OCR results may contain errors — please verify important information."
        )

    if scanned_pages:
        if extractable_pages == 0:
            if ocr_available:
                result["warnings"].append(
                    f"'{safe_name}' appears to be a scanned document. "
                    "OCR was attempted but could not extract readable text. "
                    "The scan quality may be too low for OCR to work reliably."
                )
            else:
                result["warnings"].append(
                    f"'{safe_name}' appears to be a scanned document. "
                    "No extractable text was found. "
                    "Install Tesseract OCR to read scanned PDFs — "
                    "see the About page for setup instructions."
                )
        else:
            result["warnings"].append(
                f"'{safe_name}': pages {scanned_pages} appear to be scanned images "
                "and could not be read. Other pages were processed successfully."
            )

    result["has_text"] = extractable_pages > 0
    return result


def process_multiple_pdfs(uploaded_files: list, ocr_language: str = "English") -> list:
    """
    Process a list of Streamlit UploadedFile objects.

    Validates each file, deduplicates filenames across the batch, caps total
    uploads at MAX_UPLOAD_FILES, and reads file bytes only once per valid file.

    Returns a list of extraction result dicts (one per uploaded file).
    Files that fail validation are included with their error field set.
    """
    results = []
    seen_names = set()

    for idx, uploaded_file in enumerate(uploaded_files):
        raw_name = getattr(uploaded_file, "name", "unknown.pdf")
        safe_name = sanitize_filename(raw_name)

        if idx >= MAX_UPLOAD_FILES:
            results.append(
                {
                    "filename": _deduplicate_filename(safe_name, seen_names),
                    "pages": [],
                    "total_pages": 0,
                    "has_text": False,
                    "warnings": [],
                    "error": (
                        f"Maximum of {MAX_UPLOAD_FILES} files per batch exceeded. "
                        f"'{safe_name}' was skipped."
                    ),
                    "ocr_applied": False,
                }
            )
            continue

        is_valid, error_msg = validate_pdf_file(uploaded_file)
        unique_name = _deduplicate_filename(safe_name, seen_names)
        if not is_valid:
            results.append(
                {
                    "filename": unique_name,
                    "pages": [],
                    "total_pages": 0,
                    "has_text": False,
                    "warnings": [],
                    "error": error_msg,
                    "ocr_applied": False,
                }
            )
            continue

        file_bytes = uploaded_file.getvalue()
        result = extract_text_from_pdf(file_bytes, unique_name, ocr_language)
        results.append(result)

    return results
