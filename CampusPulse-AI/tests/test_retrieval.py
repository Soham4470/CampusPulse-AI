"""
test_retrieval.py
-----------------
Unit tests for src/retrieval.py.

Tests cover text chunking, TF-IDF index building, and chunk retrieval.
No API key required — all logic is local.

Run with:
    python -m pytest tests/ -v
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retrieval import (
    build_chunk_index,
    retrieve_relevant_chunks,
    get_document_full_text,
    _split_into_chunks,
    _tokenize,
    MIN_CHUNK_LENGTH,
)


# ---------------------------------------------------------------------------
# Sample PDF result fixtures
# ---------------------------------------------------------------------------

def _make_pdf_result(filename: str, pages: list, has_text: bool = True) -> dict:
    """
    Build a fake PDF extraction result dict for testing retrieval.
    pages: list of (page_number, text) tuples.
    """
    return {
        "filename": filename,
        "pages": [{"page_number": p[0], "text": p[1]} for p in pages],
        "total_pages": len(pages),
        "has_text": has_text,
        "warnings": [],
        "error": None,
    }


# ---------------------------------------------------------------------------
# Tests for _tokenize
# ---------------------------------------------------------------------------

class TestTokenize:

    def test_basic_tokenization(self):
        tokens = _tokenize("Hello, World!")
        assert "hello" in tokens
        assert "world" in tokens

    def test_removes_single_char_tokens(self):
        tokens = _tokenize("a b c hello world")
        assert "a" not in tokens
        assert "hello" in tokens

    def test_lowercases_text(self):
        tokens = _tokenize("EXAM DATE MARCH")
        assert "exam" in tokens
        assert "date" in tokens
        assert "march" in tokens

    def test_empty_string(self):
        tokens = _tokenize("")
        assert tokens == []

    def test_numbers_kept(self):
        tokens = _tokenize("deadline is 2025 at 12pm")
        # "12" should be kept, single digits stripped
        assert "2025" in tokens or "12pm" in tokens or "12" in tokens


# ---------------------------------------------------------------------------
# Tests for _split_into_chunks
# ---------------------------------------------------------------------------

class TestSplitIntoChunks:

    def test_short_text_produces_one_chunk(self):
        text = "This is a short notice for all students. Please read carefully."
        chunks = _split_into_chunks(text, page_number=1, filename="notice.pdf")
        assert len(chunks) >= 1
        assert all(len(c["text"]) >= MIN_CHUNK_LENGTH for c in chunks)

    def test_chunk_carries_page_number(self):
        text = "A" * 200
        chunks = _split_into_chunks(text, page_number=3, filename="exam.pdf")
        for chunk in chunks:
            assert chunk["page_number"] == 3

    def test_chunk_carries_filename(self):
        text = "B" * 200
        chunks = _split_into_chunks(text, page_number=1, filename="circular.pdf")
        for chunk in chunks:
            assert chunk["filename"] == "circular.pdf"

    def test_long_text_produces_multiple_chunks(self):
        # Create text longer than CHUNK_SIZE
        long_text = ("This is a sample sentence about college examinations. " * 40)
        chunks = _split_into_chunks(long_text, page_number=1, filename="long.pdf")
        assert len(chunks) > 1

    def test_very_short_text_produces_no_chunk(self):
        text = "Hi"  # Too short
        chunks = _split_into_chunks(text, page_number=1, filename="tiny.pdf")
        assert len(chunks) == 0

    def test_chunk_ids_are_unique(self):
        long_text = ("Sentence about examinations and submission deadlines. " * 50)
        chunks = _split_into_chunks(long_text, page_number=2, filename="doc.pdf")
        ids = [c["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids))

    def test_early_sentence_break_does_not_infinite_loop(self):
        """Regression test: early '. ' in a long text must still advance forward."""
        # First sentence ends at char ~40, followed by >900 chars with no period.
        text = "Short notice for all students today. " + ("word " * 250)
        chunks = _split_into_chunks(text, page_number=1, filename="early.pdf")
        assert len(chunks) >= 2
        assert len(chunks) < 20  # must finish quickly, never loop

    def test_no_duplicate_trailing_fragment(self):
        """A text shorter than CHUNK_SIZE must produce exactly one chunk."""
        text = "Important college announcement regarding semester exams. " * 6
        assert len(text) < 800
        chunks = _split_into_chunks(text, page_number=1, filename="single.pdf")
        assert len(chunks) == 1

    def test_unicode_nfc_normalization(self):
        """Composed and decomposed Unicode strings must produce identical tokens."""
        import unicodedata
        nfc = "café परीक्षा"
        nfd = unicodedata.normalize("NFD", nfc)
        assert _tokenize(nfc) == _tokenize(nfd)


# ---------------------------------------------------------------------------
# Tests for build_chunk_index
# ---------------------------------------------------------------------------

class TestBuildChunkIndex:

    def test_index_built_from_valid_results(self):
        result = _make_pdf_result("notice.pdf", [
            (1, "The examination will be held on 15 March 2025 in the main hall."),
            (2, "All students must bring their college ID and admit card."),
        ])
        index = build_chunk_index([result])
        assert not index.is_empty
        assert len(index.chunks) >= 1

    def test_empty_results_gives_empty_index(self):
        index = build_chunk_index([])
        assert index.is_empty

    def test_error_result_skipped(self):
        bad_result = {
            "filename": "bad.pdf",
            "pages": [],
            "total_pages": 0,
            "has_text": False,
            "warnings": [],
            "error": "Could not open file",
        }
        index = build_chunk_index([bad_result])
        assert index.is_empty

    def test_no_text_result_skipped(self):
        result = _make_pdf_result("scanned.pdf", [], has_text=False)
        result["pages"] = []
        index = build_chunk_index([result])
        assert index.is_empty

    def test_multiple_documents_indexed(self):
        r1 = _make_pdf_result("doc1.pdf", [(1, "Exam notice for all students attending college.")])
        r2 = _make_pdf_result("doc2.pdf", [(1, "Assignment submission deadline is 20 April.")])
        index = build_chunk_index([r1, r2])
        assert not index.is_empty
        filenames = {c["filename"] for c in index.chunks}
        assert "doc1.pdf" in filenames
        assert "doc2.pdf" in filenames


# ---------------------------------------------------------------------------
# Tests for retrieve_relevant_chunks
# ---------------------------------------------------------------------------

class TestRetrieveRelevantChunks:

    def _build_test_index(self):
        pages = [
            (1, "The annual examination schedule has been released. Exams start on 10 March 2025."),
            (2, "Assignment submission deadline is 25 February 2025. Late submissions will not be accepted."),
            (3, "Library books must be returned before the end of the semester in May 2025."),
            (4, "Scholarship applications are open until 31 January 2025 for eligible students."),
        ]
        result = _make_pdf_result("college_notice.pdf", pages)
        return build_chunk_index([result])

    def test_exam_query_returns_exam_chunk(self):
        index = self._build_test_index()
        chunks = retrieve_relevant_chunks(index, "When do exams start?", top_k=3)
        assert len(chunks) >= 1
        # The top chunk should mention exams
        top_text = chunks[0]["text"].lower()
        assert "exam" in top_text

    def test_deadline_query_returns_deadline_chunk(self):
        index = self._build_test_index()
        chunks = retrieve_relevant_chunks(index, "What is the assignment submission deadline?", top_k=3)
        assert len(chunks) >= 1
        top_text = chunks[0]["text"].lower()
        assert "assignment" in top_text or "submission" in top_text or "deadline" in top_text

    def test_top_k_respected(self):
        index = self._build_test_index()
        chunks = retrieve_relevant_chunks(index, "college notice", top_k=2)
        assert len(chunks) <= 2

    def test_irrelevant_query_returns_low_scores(self):
        index = self._build_test_index()
        chunks = retrieve_relevant_chunks(index, "xyzzy foobar qux", top_k=5)
        # Either returns nothing or very low scores
        assert all(c["score"] < 0.5 for c in chunks)

    def test_empty_index_returns_empty(self):
        index = build_chunk_index([])
        chunks = retrieve_relevant_chunks(index, "any question", top_k=5)
        assert chunks == []

    def test_returned_chunks_have_required_keys(self):
        index = self._build_test_index()
        chunks = retrieve_relevant_chunks(index, "examination", top_k=3)
        for chunk in chunks:
            assert "text" in chunk
            assert "page_number" in chunk
            assert "filename" in chunk
            assert "score" in chunk

    def test_scores_are_descending(self):
        index = self._build_test_index()
        chunks = retrieve_relevant_chunks(index, "exam schedule march", top_k=5)
        scores = [c["score"] for c in chunks]
        assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# Tests for get_document_full_text
# ---------------------------------------------------------------------------

class TestGetDocumentFullText:

    def test_returns_full_text_for_known_file(self):
        result = _make_pdf_result("annual_report.pdf", [
            (1, "Chapter one introduction"),
            (2, "Chapter two methodology"),
        ])
        text = get_document_full_text([result], "annual_report.pdf")
        assert "Chapter one" in text
        assert "Chapter two" in text
        assert "[Page 1]" in text
        assert "[Page 2]" in text

    def test_returns_empty_for_unknown_file(self):
        result = _make_pdf_result("known.pdf", [(1, "Some text")])
        text = get_document_full_text([result], "unknown.pdf")
        assert text == ""

    def test_returns_empty_for_no_text_document(self):
        result = _make_pdf_result("scanned.pdf", [], has_text=False)
        text = get_document_full_text([result], "scanned.pdf")
        assert text == ""


# ---------------------------------------------------------------------------
# Multilingual tokenizer tests (Milestone 1 — Task 3)
# ---------------------------------------------------------------------------

class TestTokenizeMultilingual:
    """
    Verify that _tokenize() preserves Hindi and Gujarati script tokens after
    the Unicode-aware regex fix (re.UNICODE flag, [^\w\s] pattern).

    These tests would have FAILED before the fix because the old pattern
    [^a-z0-9\s] stripped all non-ASCII characters, returning an empty list
    for Hindi and Gujarati input.
    """

    # --- English (baseline — must keep working) ---

    def test_english_basic(self):
        tokens = _tokenize("exam schedule march 2025")
        assert "exam" in tokens
        assert "schedule" in tokens
        assert "march" in tokens
        assert "2025" in tokens

    def test_english_punctuation_stripped(self):
        tokens = _tokenize("deadline: 15th April, 2025!")
        assert "deadline" in tokens
        assert "april" in tokens
        assert "2025" in tokens
        # Colons, commas, exclamation marks should NOT appear as tokens
        for token in tokens:
            assert ":" not in token
            assert "," not in token
            assert "!" not in token

    def test_english_case_folded(self):
        tokens = _tokenize("SUBMISSION DEADLINE")
        assert "submission" in tokens
        assert "deadline" in tokens

    # --- Hindi (Devanagari script) ---

    def test_hindi_produces_tokens(self):
        """परीक्षा = exam, कब = when, है = is"""
        tokens = _tokenize("परीक्षा कब है?")
        assert len(tokens) > 0, (
            "Hindi query produced no tokens — Unicode tokenizer not working"
        )

    def test_hindi_question_mark_stripped(self):
        """The ? should be stripped; the words should remain."""
        tokens = _tokenize("परीक्षा कब है?")
        # None of the tokens should contain a literal question mark
        for token in tokens:
            assert "?" not in token

    def test_hindi_exam_word_present(self):
        """परीक्षा (pariksha = examination) must survive tokenization."""
        tokens = _tokenize("परीक्षा की तारीख क्या है")
        assert "परीक्षा" in tokens

    def test_hindi_multiple_words(self):
        """A multi-word Hindi sentence should produce multiple tokens."""
        tokens = _tokenize("अंतिम तिथि जमा करें")
        # At least two words should survive (single-char tokens filtered)
        multi_char = [t for t in tokens if len(t) > 1]
        assert len(multi_char) >= 2

    # --- Gujarati script ---

    def test_gujarati_produces_tokens(self):
        """પરીક્ષા = exam, ક્યારે = when, છે = is"""
        tokens = _tokenize("પરીક્ષા ક્યારે છે?")
        assert len(tokens) > 0, (
            "Gujarati query produced no tokens — Unicode tokenizer not working"
        )

    def test_gujarati_question_mark_stripped(self):
        tokens = _tokenize("છેલ્લી તારીખ ક્યારે છે?")
        for token in tokens:
            assert "?" not in token

    def test_gujarati_exam_word_present(self):
        """પરીક્ષા (pariksha = examination) must survive tokenization."""
        tokens = _tokenize("પરીક્ષા ની તારીખ")
        assert "પરીક્ષા" in tokens

    # --- Mixed script (Hindi question about an English document) ---

    def test_mixed_hindi_english_tokens(self):
        """
        A query mixing Hindi words and English words (common for Indian students)
        should preserve tokens from both scripts.
        """
        tokens = _tokenize("exam की तारीख क्या है")
        assert "exam" in tokens      # English word preserved
        assert "तारीख" in tokens     # Hindi word preserved

    def test_mixed_gujarati_english_tokens(self):
        tokens = _tokenize("deadline ક્યારે છે")
        assert "deadline" in tokens
        assert "ક્યારે" in tokens


# ---------------------------------------------------------------------------
# Multilingual retrieval integration tests (Milestone 1 — Task 3)
# ---------------------------------------------------------------------------

class TestMultilingualRetrieval:
    """
    End-to-end retrieval tests using Unicode queries against an index built
    from English document text.

    These tests confirm that:
    1. A Hindi query whose keywords appear verbatim in the index (e.g. a
       document that uses the same Hindi words) can retrieve the right chunk.
    2. A Hindi query against a purely English index returns a non-crash result
       (empty list is acceptable — the index has no overlapping tokens).
    3. The pipeline does not raise an exception on Unicode input.
    """

    def _build_english_index(self):
        pages = [
            (1, "The annual examination schedule has been released for all students."),
            (2, "Assignment submission deadline is 25 February 2025."),
            (3, "Library books must be returned before May 2025."),
        ]
        result = _make_pdf_result("notice.pdf", pages)
        return build_chunk_index([result])

    def _build_hindi_index(self):
        """Index built from Hindi-language document text."""
        pages = [
            (1, "परीक्षा की अनुसूची जारी कर दी गई है। परीक्षा 15 मार्च को होगी।"),
            (2, "असाइनमेंट जमा करने की अंतिम तिथि 25 फरवरी 2025 है।"),
        ]
        result = _make_pdf_result("hindi_notice.pdf", pages)
        return build_chunk_index([result])

    def _build_gujarati_index(self):
        """Index built from Gujarati-language document text."""
        pages = [
            (1, "પરીક્ષાનું સમયપત્રક જાહેર કરવામાં આવ્યું છે. પરીક્ષા 15 માર્ચે છે."),
            (2, "સોંપણી સબમિટ કરવાની છેલ્લી તારીખ 25 ફેબ્રુઆરી 2025 છે."),
        ]
        result = _make_pdf_result("gujarati_notice.pdf", pages)
        return build_chunk_index([result])

    def test_english_query_on_english_index_works(self):
        """Baseline: English retrieval still works after the tokenizer change."""
        index = self._build_english_index()
        chunks = retrieve_relevant_chunks(index, "exam schedule", top_k=3)
        assert len(chunks) >= 1
        assert "exam" in chunks[0]["text"].lower() or "schedule" in chunks[0]["text"].lower()

    def test_hindi_query_does_not_raise(self):
        """A Hindi query must not raise an exception."""
        index = self._build_english_index()
        try:
            chunks = retrieve_relevant_chunks(index, "परीक्षा कब है", top_k=3)
        except Exception as exc:
            raise AssertionError(f"Hindi query raised exception: {exc}")
        # Result is a list (may be empty if no token overlap — that is acceptable)
        assert isinstance(chunks, list)

    def test_gujarati_query_does_not_raise(self):
        """A Gujarati query must not raise an exception."""
        index = self._build_english_index()
        try:
            chunks = retrieve_relevant_chunks(index, "પરીક્ષા ક્યારે છે", top_k=3)
        except Exception as exc:
            raise AssertionError(f"Gujarati query raised exception: {exc}")
        assert isinstance(chunks, list)

    def test_hindi_query_on_hindi_index_retrieves_relevant_chunk(self):
        """
        When the document is in Hindi, a Hindi query should retrieve the
        relevant chunk (token overlap between query and index exists).
        """
        index = self._build_hindi_index()
        chunks = retrieve_relevant_chunks(index, "परीक्षा की तारीख", top_k=3)
        assert len(chunks) >= 1, "Hindi query on Hindi index returned no chunks"
        assert "परीक्षा" in chunks[0]["text"]

    def test_gujarati_query_on_gujarati_index_retrieves_relevant_chunk(self):
        """
        When the document is in Gujarati, a Gujarati query should retrieve
        the relevant chunk.
        """
        index = self._build_gujarati_index()
        chunks = retrieve_relevant_chunks(index, "પરીક્ષા ક્યારે", top_k=3)
        assert len(chunks) >= 1, "Gujarati query on Gujarati index returned no chunks"
        assert "પરીક્ષા" in chunks[0]["text"]

    def test_hindi_deadline_query_retrieves_deadline_chunk(self):
        """Hindi deadline query should retrieve the deadline page, not the exam page."""
        index = self._build_hindi_index()
        chunks = retrieve_relevant_chunks(index, "अंतिम तिथि असाइनमेंट", top_k=2)
        assert len(chunks) >= 1
        # Page 2 of the Hindi notice is about the deadline
        assert chunks[0]["page_number"] == 2

    def test_scores_still_descending_for_unicode_query(self):
        """Scores must remain in descending order for a Unicode query."""
        index = self._build_hindi_index()
        chunks = retrieve_relevant_chunks(index, "परीक्षा अनुसूची", top_k=5)
        scores = [c["score"] for c in chunks]
        assert scores == sorted(scores, reverse=True)

    def test_empty_unicode_query_returns_empty(self):
        """An empty string query (after tokenisation) returns an empty list."""
        index = self._build_english_index()
        # A query consisting only of punctuation tokenises to nothing
        chunks = retrieve_relevant_chunks(index, "??? !!!", top_k=5)
        assert chunks == []
