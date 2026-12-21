"""
test_pdf_processor.py
----------------------
Unit tests for src/pdf_processor.py.

These tests run without any API key and without uploading real files.
They use in-memory PDF bytes created with PyMuPDF so the tests are
self-contained and reproducible.

Run with:
    python -m pytest tests/ -v
"""

import io
import sys
import os

# Add the project root to sys.path so "src" is importable when running
# tests from the project root directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:
    import fitz  # PyMuPDF < 1.24
from src.pdf_processor import (
    sanitize_filename,
    validate_pdf_file,
    extract_text_from_pdf,
    process_multiple_pdfs,
    MAX_FILE_SIZE_BYTES,
    MAX_PDF_PAGES,
)
from src.ocr_processor import _compute_ocr_scale, _MAX_OCR_DIMENSION


# ---------------------------------------------------------------------------
# Helpers to build in-memory test PDFs
# ---------------------------------------------------------------------------

def _make_pdf_bytes(pages: list) -> bytes:
    """
    Create a minimal PDF in memory with the given page texts.
    Returns raw bytes.
    """
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        # Insert text at a fixed position on the page
        page.insert_text((72, 100), text, fontsize=12)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _make_empty_pdf_bytes() -> bytes:
    """Create a valid PDF with one blank page (no text)."""
    doc = fitz.open()
    doc.new_page()
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Mock UploadedFile for validate_pdf_file tests
# ---------------------------------------------------------------------------

class MockUploadedFile:
    """Simulates a Streamlit UploadedFile object for testing."""

    def __init__(self, name: str, content: bytes):
        self.name = name
        self._content = content

    def getvalue(self) -> bytes:
        return self._content


# ---------------------------------------------------------------------------
# Tests for validate_pdf_file
# ---------------------------------------------------------------------------

class TestValidatePdfFile:

    def test_valid_pdf_passes(self):
        content = _make_pdf_bytes(["Hello World"])
        f = MockUploadedFile("notice.pdf", content)
        is_valid, msg = validate_pdf_file(f)
        assert is_valid, f"Expected valid, got error: {msg}"
        assert msg == ""

    def test_non_pdf_extension_rejected(self):
        f = MockUploadedFile("document.docx", b"%PDF fake")
        is_valid, msg = validate_pdf_file(f)
        assert not is_valid
        assert "not a PDF" in msg

    def test_empty_file_rejected(self):
        f = MockUploadedFile("empty.pdf", b"")
        is_valid, msg = validate_pdf_file(f)
        assert not is_valid
        assert "empty" in msg.lower()

    def test_oversized_file_rejected(self):
        # Create a fake PDF that exceeds the size limit
        large_content = b"%PDF-1.4" + b"x" * (MAX_FILE_SIZE_BYTES + 1)
        f = MockUploadedFile("huge.pdf", large_content)
        is_valid, msg = validate_pdf_file(f)
        assert not is_valid
        assert "MB" in msg

    def test_none_file_rejected(self):
        is_valid, msg = validate_pdf_file(None)
        assert not is_valid


# ---------------------------------------------------------------------------
# Tests for extract_text_from_pdf
# ---------------------------------------------------------------------------

class TestExtractTextFromPdf:

    def test_single_page_text_extracted(self):
        text_content = "Exam Date: 15 March 2025. All students must attend."
        pdf_bytes = _make_pdf_bytes([text_content])
        result = extract_text_from_pdf(pdf_bytes, "exam_notice.pdf")

        assert result["error"] is None
        assert result["has_text"] is True
        assert result["total_pages"] == 1
        assert len(result["pages"]) == 1
        assert "exam" in result["pages"][0]["text"].lower() or \
               "Exam" in result["pages"][0]["text"]
        assert result["pages"][0]["page_number"] == 1

    def test_multiple_pages(self):
        pages = [
            "Page one content: Circular No. 101",
            "Page two content: Submission deadline is 20 April 2025.",
            "Page three content: Results will be declared by May.",
        ]
        pdf_bytes = _make_pdf_bytes(pages)
        result = extract_text_from_pdf(pdf_bytes, "circular.pdf")

        assert result["error"] is None
        assert result["has_text"] is True
        assert result["total_pages"] == 3
        assert len(result["pages"]) == 3

        for i, page_result in enumerate(result["pages"]):
            assert page_result["page_number"] == i + 1

    def test_page_numbers_are_one_based(self):
        pdf_bytes = _make_pdf_bytes(["First page content here.", "Second page content here."])
        result = extract_text_from_pdf(pdf_bytes, "test.pdf")
        page_numbers = [p["page_number"] for p in result["pages"]]
        assert page_numbers == [1, 2], f"Expected [1, 2], got {page_numbers}"

    def test_blank_page_produces_warning(self):
        # One page with text, one completely blank
        doc = fitz.open()
        p1 = doc.new_page()
        p1.insert_text((72, 100), "Important notice about exams.", fontsize=12)
        doc.new_page()  # Blank page — no text inserted
        buf = io.BytesIO()
        doc.save(buf)
        doc.close()
        pdf_bytes = buf.getvalue()

        result = extract_text_from_pdf(pdf_bytes, "mixed.pdf")
        assert result["has_text"] is True
        assert len(result["warnings"]) > 0  # Should warn about the blank page

    def test_all_blank_pages_flagged(self):
        pdf_bytes = _make_empty_pdf_bytes()
        result = extract_text_from_pdf(pdf_bytes, "blank.pdf")
        assert result["has_text"] is False
        assert len(result["warnings"]) > 0
        assert "scanned" in result["warnings"][0].lower() or \
               "OCR" in result["warnings"][0]

    def test_invalid_bytes_returns_error(self):
        result = extract_text_from_pdf(b"this is not a pdf", "fake.pdf")
        assert result["error"] is not None
        assert result["has_text"] is False

    def test_filename_preserved(self):
        pdf_bytes = _make_pdf_bytes(["Some text"])
        result = extract_text_from_pdf(pdf_bytes, "My_Notice_2025.pdf")
        assert result["filename"] == "My_Notice_2025.pdf"


# ---------------------------------------------------------------------------
# Tests for magic-byte validation (added in Milestone 2)
# ---------------------------------------------------------------------------

class TestMagicByteValidation:

    def test_valid_pdf_bytes_pass(self):
        content = _make_pdf_bytes(["Hello World exam notice."])
        f = MockUploadedFile("notice.pdf", content)
        is_valid, msg = validate_pdf_file(f)
        assert is_valid, f"Expected valid, got: {msg}"

    def test_non_pdf_content_rejected(self):
        """A file with a .pdf extension but ZIP content must be rejected."""
        fake_zip = b"PK\x03\x04" + b"\x00" * 100   # ZIP magic bytes
        f = MockUploadedFile("not_a_pdf.pdf", fake_zip)
        is_valid, msg = validate_pdf_file(f)
        assert not is_valid
        assert "valid PDF" in msg or "PDF format" in msg

    def test_text_file_renamed_to_pdf_rejected(self):
        f = MockUploadedFile("renamed.pdf", b"This is just plain text, not a PDF.")
        is_valid, msg = validate_pdf_file(f)
        assert not is_valid

    def test_ocr_applied_field_present_in_result(self):
        """extract_text_from_pdf must always return an 'ocr_applied' key."""
        pdf_bytes = _make_pdf_bytes(["Some text about examinations."])
        result = extract_text_from_pdf(pdf_bytes, "notice.pdf")
        assert "ocr_applied" in result

    def test_ocr_applied_false_for_text_pdf(self):
        """OCR should not be applied when PDF already has text."""
        pdf_bytes = _make_pdf_bytes(["Examination schedule for all students."])
        result = extract_text_from_pdf(pdf_bytes, "notice.pdf")
        assert result["ocr_applied"] is False

    def test_pages_contain_ocr_used_field(self):
        """Each page dict must include an 'ocr_used' boolean."""
        pdf_bytes = _make_pdf_bytes(["Page one content here about exams."])
        result = extract_text_from_pdf(pdf_bytes, "notice.pdf")
        for page in result["pages"]:
            assert "ocr_used" in page
            assert isinstance(page["ocr_used"], bool)


# ---------------------------------------------------------------------------
# Integration test: PDF extraction → retrieval pipeline
# (no Gemini API calls)
# ---------------------------------------------------------------------------

class TestPdfToRetrievalIntegration:

    def test_extracted_pages_are_indexed_and_retrieved(self):
        """
        End-to-end: extract text from a real in-memory PDF, build a TF-IDF
        index, and verify that a relevant query retrieves the right chunk.
        """
        from src.retrieval import build_chunk_index, retrieve_relevant_chunks

        pages = [
            "The annual examination schedule has been released for all students.",
            "Assignment submission deadline is 25 February 2025.",
        ]
        pdf_bytes = _make_pdf_bytes(pages)
        result = extract_text_from_pdf(pdf_bytes, "schedule.pdf")

        assert result["has_text"]
        assert len(result["pages"]) == 2

        index = build_chunk_index([result])
        assert not index.is_empty

        # Query for exams should retrieve page 1
        chunks = retrieve_relevant_chunks(index, "examination schedule", top_k=3)
        assert len(chunks) >= 1
        top = chunks[0]
        assert "examination" in top["text"].lower() or "schedule" in top["text"].lower()
        assert top["filename"] == "schedule.pdf"

    def test_page_numbers_propagate_to_index(self):
        """Page numbers from extraction must survive into the retrieval index."""
        from src.retrieval import build_chunk_index

        pdf_bytes = _make_pdf_bytes([
            "First page content about examinations and schedules for college.",
            "Second page content about submission deadline for all assignments.",
        ])
        result = extract_text_from_pdf(pdf_bytes, "notice.pdf")
        index = build_chunk_index([result])

        page_numbers = {c["page_number"] for c in index.chunks}
        assert 1 in page_numbers
        assert 2 in page_numbers

    def test_scanned_pdf_has_no_text_flag(self):
        """A blank PDF (simulating a scanned doc) must set has_text=False."""
        doc = fitz.open()
        doc.new_page()   # blank page, no text
        buf = io.BytesIO()
        doc.save(buf)
        doc.close()
        pdf_bytes = buf.getvalue()

        result = extract_text_from_pdf(pdf_bytes, "scanned.pdf")
        assert result["has_text"] is False
        assert len(result["warnings"]) > 0
        # Warning must mention OCR or scanned
        combined = " ".join(result["warnings"]).lower()
        assert "scanned" in combined or "ocr" in combined


# ---------------------------------------------------------------------------
# Security & hardening regression tests
# ---------------------------------------------------------------------------

class TestSecurityAndHardening:

    def test_sanitize_filename_strips_paths_and_control_chars(self):
        assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
        assert sanitize_filename("C:\\Users\\test\\notice\x00.pdf") == "notice.pdf"
        assert sanitize_filename("") == "document.pdf"

    def test_strict_pdf_header_requires_dash(self):
        f = MockUploadedFile("spoof.pdf", b"%PDFfake_header_data")
        is_valid, msg = validate_pdf_file(f)
        assert not is_valid
        assert "valid PDF" in msg

    def test_declared_oversized_file_rejected_without_reading_bytes(self):
        class SizeOnlyFile:
            name = "huge.pdf"
            size = MAX_FILE_SIZE_BYTES + 10

            def getvalue(self):
                raise AssertionError("getvalue() should not be called for oversized .size")

        is_valid, msg = validate_pdf_file(SizeOnlyFile())
        assert not is_valid
        assert "MB" in msg

    def test_duplicate_filenames_are_deduplicated(self):
        pdf1 = _make_pdf_bytes(["First document about exams."])
        pdf2 = _make_pdf_bytes(["Second document about deadlines."])
        results = process_multiple_pdfs([
            MockUploadedFile("notice.pdf", pdf1),
            MockUploadedFile("notice.pdf", pdf2),
        ])
        names = [r["filename"] for r in results]
        assert len(names) == 2
        assert len(set(names)) == 2
        assert names[0] == "notice.pdf"
        assert names[1] == "notice (2).pdf"

    def test_page_limit_enforced_with_warning(self):
        doc = fitz.open()
        for i in range(MAX_PDF_PAGES + 5):
            p = doc.new_page()
            p.insert_text((72, 100), f"Page {i + 1} content.", fontsize=10)
        buf = io.BytesIO()
        doc.save(buf)
        doc.close()
        result = extract_text_from_pdf(buf.getvalue(), "huge_pages.pdf")
        assert result["total_pages"] == MAX_PDF_PAGES + 5
        assert len(result["pages"]) == MAX_PDF_PAGES
        assert any(str(MAX_PDF_PAGES) in w for w in result["warnings"])

    def test_ocr_scale_capped_for_giant_page(self):
        class GiantRect:
            width = 4000.0
            height = 2000.0

        scale = _compute_ocr_scale(GiantRect())
        assert GiantRect.width * scale <= _MAX_OCR_DIMENSION + 1e-6
