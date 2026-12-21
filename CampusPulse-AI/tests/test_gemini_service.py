"""
test_gemini_service.py
----------------------
Unit tests for src/gemini_service.py.

ALL tests are fully mocked — no real API calls are made and no API key is
required. The google-genai client is patched at the module boundary.

Run with:
    python -m pytest tests/ -v
"""

import sys
import os
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.gemini_service as svc
from src.gemini_service import (
    init_gemini,
    create_gemini_client,
    answer_question,
    summarize_document,
    extract_deadlines,
    _validate_citations,
    _build_source_map,
    _build_qa_prompt,
    _build_qa_system_instruction,
    _build_generation_config,
    _classify_error,
    _is_retryable,
    _is_model_not_found,
    is_fatal_api_error,
    GEMINI_MODEL,
    GEMINI_FALLBACK_MODEL,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunks(n: int = 3) -> list:
    """Return n fake chunk dicts for testing."""
    return [
        {
            "text": f"Sample text for chunk {i} about examinations.",
            "page_number": i,
            "filename": f"doc{i}.pdf",
            "chunk_id": f"doc{i}.pdf::p{i}::c0",
            "score": 0.9 - i * 0.1,
        }
        for i in range(1, n + 1)
    ]


def _mock_response(text: str):
    """Return a mock Gemini response object with .text and .candidates."""
    resp = MagicMock()
    resp.text = text
    resp.candidates = [MagicMock()]
    return resp


# ---------------------------------------------------------------------------
# Fixtures: set up a fake client before each test class
# ---------------------------------------------------------------------------

def _install_fake_client():
    """Replace svc._client with a MagicMock so tests control generate_content."""
    fake_client = MagicMock()
    svc._client = fake_client
    svc._active_model = GEMINI_MODEL
    return fake_client


# ===========================================================================
# Tests for init_gemini
# ===========================================================================

class TestInitGemini:

    def setup_method(self):
        # Reset module state before each test
        svc._client = None
        svc._active_model = None

    def test_missing_key_returns_false(self):
        with patch.dict(os.environ, {}, clear=True):
            # Ensure env var is absent
            os.environ.pop("GEMINI_API_KEY", None)
            ok, msg = init_gemini(api_key="")
        assert not ok
        assert "GEMINI_API_KEY" in msg

    def test_placeholder_key_returns_false(self):
        ok, msg = init_gemini(api_key="your_gemini_api_key_here")
        assert not ok
        assert "placeholder" in msg.lower()

    def test_valid_key_initialises_client(self):
        with patch("src.gemini_service.genai.Client") as mock_cls:
            mock_cls.return_value = MagicMock()
            ok, model_name = init_gemini(api_key="AIzaFakeValidKey123")
        assert ok
        assert model_name == GEMINI_MODEL
        assert svc._client is not None

    def test_client_constructor_exception_returns_false(self):
        with patch("src.gemini_service.genai.Client", side_effect=RuntimeError("boom")):
            ok, msg = init_gemini(api_key="AIzaFakeValidKey123")
        assert not ok
        # Must NOT expose the key
        assert "AIzaFakeValidKey123" not in msg
        # Must NOT expose internal traceback details beyond class name
        assert "RuntimeError" in msg or "Failed" in msg


# ===========================================================================
# Tests for _validate_citations
# ===========================================================================

class TestValidateCitations:

    def _make_source_map(self, n=3):
        chunks = _make_chunks(n)
        return _build_source_map(chunks)

    def test_valid_single_citation(self):
        source_map = self._make_source_map(3)
        answer = "The exam is on 15 March [SRC-1]."
        _, verified, fabricated = _validate_citations(answer, source_map)
        assert len(verified) == 1
        assert verified[0]["filename"] == "doc1.pdf"
        assert fabricated == []

    def test_valid_multiple_citations(self):
        source_map = self._make_source_map(3)
        answer = "Exams [SRC-1] and deadlines [SRC-2] are covered."
        _, verified, fabricated = _validate_citations(answer, source_map)
        assert len(verified) == 2
        filenames = {v["filename"] for v in verified}
        assert "doc1.pdf" in filenames
        assert "doc2.pdf" in filenames
        assert fabricated == []

    def test_fabricated_citation_detected(self):
        source_map = self._make_source_map(3)   # only SRC-1, SRC-2, SRC-3 valid
        answer = "See [SRC-99] for details."     # SRC-99 was never provided
        _, verified, fabricated = _validate_citations(answer, source_map)
        assert verified == []
        assert 99 in fabricated

    def test_duplicate_citation_deduplicated(self):
        source_map = self._make_source_map(3)
        answer = "Exam [SRC-1] is important [SRC-1] yes [SRC-1]."
        _, verified, fabricated = _validate_citations(answer, source_map)
        assert len(verified) == 1    # deduplicated
        assert fabricated == []

    def test_no_citations_returns_empty(self):
        source_map = self._make_source_map(3)
        answer = "The uploaded documents do not contain enough information."
        _, verified, fabricated = _validate_citations(answer, source_map)
        assert verified == []
        assert fabricated == []

    def test_mixed_valid_and_fabricated(self):
        source_map = self._make_source_map(2)
        answer = "Real [SRC-1], fake [SRC-5]."
        _, verified, fabricated = _validate_citations(answer, source_map)
        assert len(verified) == 1
        assert verified[0]["filename"] == "doc1.pdf"
        assert 5 in fabricated

    def test_answer_text_unchanged(self):
        """The answer text itself must not be modified."""
        source_map = self._make_source_map(2)
        original = "Exam [SRC-1] on Monday [SRC-99]."
        returned_text, _, _ = _validate_citations(original, source_map)
        assert returned_text == original

    def test_grouped_citations_validated(self):
        """Grouped citations like [SRC-1, SRC-2] and [SRC-1, 3] must all be checked."""
        source_map = self._make_source_map(3)
        answer = "Dates [SRC-1, SRC-2] and rules [SRC-3, 9]."
        _, verified, fabricated = _validate_citations(answer, source_map)
        assert len(verified) == 3
        assert 9 in fabricated


# ===========================================================================
# Tests for _build_source_map
# ===========================================================================

class TestBuildSourceMap:

    def test_index_starts_at_one(self):
        chunks = _make_chunks(3)
        sm = _build_source_map(chunks)
        assert 1 in sm
        assert 0 not in sm

    def test_correct_metadata_stored(self):
        chunks = _make_chunks(2)
        sm = _build_source_map(chunks)
        assert sm[1]["filename"] == "doc1.pdf"
        assert sm[1]["page_number"] == 1
        assert sm[2]["filename"] == "doc2.pdf"

    def test_empty_chunks_gives_empty_map(self):
        assert _build_source_map([]) == {}


# ===========================================================================
# Tests for _build_qa_prompt
# ===========================================================================

class TestBuildQaPrompt:

    def test_src_labels_in_prompt(self):
        chunks = _make_chunks(3)
        prompt = _build_qa_prompt(chunks, "What is the exam date?", "English")
        assert 'id="SRC-1"' in prompt
        assert 'id="SRC-2"' in prompt
        assert 'id="SRC-3"' in prompt

    def test_max_label_mentioned(self):
        """The prompt must tell Gemini the maximum valid label number."""
        chunks = _make_chunks(4)
        prompt = _build_qa_prompt(chunks, "question", "English")
        assert "SRC-1 through SRC-4" in prompt

    def test_system_instruction_guards_against_prompt_injection(self):
        sys_inst = _build_qa_system_instruction(3, "English")
        assert "untrusted data" in sys_inst.lower()
        assert "SRC-1 through SRC-3" in sys_inst

    def test_question_in_prompt(self):
        chunks = _make_chunks(2)
        prompt = _build_qa_prompt(chunks, "What is the deadline?", "English")
        assert "What is the deadline?" in prompt

    def test_hindi_language_in_prompt(self):
        chunks = _make_chunks(1)
        prompt = _build_qa_prompt(chunks, "question", "Hindi")
        assert "Hindi" in prompt

    def test_gujarati_language_in_prompt(self):
        chunks = _make_chunks(1)
        prompt = _build_qa_prompt(chunks, "question", "Gujarati")
        assert "Gujarati" in prompt

    def test_chunk_text_in_prompt(self):
        chunks = _make_chunks(1)
        prompt = _build_qa_prompt(chunks, "question", "English")
        assert chunks[0]["text"] in prompt

    def test_no_injection_via_filename(self):
        """A malicious filename must not break the prompt structure."""
        chunk = {
            "text": "Normal text.",
            "page_number": 1,
            "filename": "'; DROP TABLE students; --.pdf",
            "chunk_id": "x",
            "score": 1.0,
        }
        prompt = _build_qa_prompt([chunk], "question", "English")
        # Prompt must still be a string and contain the chunk text
        assert isinstance(prompt, str)
        assert "Normal text." in prompt


# ===========================================================================
# Tests for answer_question (mocked API)
# ===========================================================================

class TestAnswerQuestion:

    def setup_method(self):
        self.fake_client = _install_fake_client()

    def test_success_with_valid_citation(self):
        chunks = _make_chunks(2)
        self.fake_client.models.generate_content.return_value = _mock_response(
            "The exam is in March [SRC-1]."
        )
        result = answer_question(chunks, "When is the exam?")
        assert result["success"]
        assert "exam" in result["answer"].lower()
        assert len(result["sources"]) == 1
        assert result["sources"][0]["filename"] == "doc1.pdf"
        assert result["fabricated_labels"] == []

    def test_no_chunks_returns_helpful_message(self):
        result = answer_question([], "Any question")
        assert result["success"]
        assert "no matching excerpts" in result["answer"].lower()
        assert result["sources"] == []

    def test_empty_question_rejected_without_api_call(self):
        chunks = _make_chunks(1)
        result = answer_question(chunks, "   ")
        assert not result["success"]
        assert not self.fake_client.models.generate_content.called

    def test_whitespace_response_text_returns_failure(self):
        chunks = _make_chunks(1)
        self.fake_client.models.generate_content.return_value = _mock_response("   \n  ")
        result = answer_question(chunks, "question")
        assert not result["success"]
        assert "empty" in result["error"].lower()

    def test_isolated_session_client_does_not_mutate_global(self):
        """Passing an explicit client must not overwrite module-level _client."""
        other_client = MagicMock()
        other_client.models.generate_content.return_value = _mock_response(
            "Session answer [SRC-1]."
        )
        prev_global = svc._client
        result = answer_question(
            _make_chunks(1), "Exam?", client=other_client, model="gemini-3.8-flash"
        )
        assert result["success"]
        assert result["answer"] == "Session answer [SRC-1]."
        assert svc._client is prev_global

    def test_fabricated_citation_stripped_from_sources(self):
        chunks = _make_chunks(2)
        # Model claims [SRC-99] which doesn't exist
        self.fake_client.models.generate_content.return_value = _mock_response(
            "See [SRC-99] for details."
        )
        result = answer_question(chunks, "question")
        assert result["success"]
        assert result["sources"] == []          # fabricated — not shown
        assert 99 in result["fabricated_labels"]

    def test_api_error_returns_failure(self):
        chunks = _make_chunks(2)
        self.fake_client.models.generate_content.side_effect = Exception("RESOURCE_EXHAUSTED")
        result = answer_question(chunks, "question")
        assert not result["success"]
        assert "rate limit" in result["error"].lower() or "quota" in result["error"].lower()

    def test_invalid_key_error_message(self):
        chunks = _make_chunks(1)
        self.fake_client.models.generate_content.side_effect = Exception("API_KEY_INVALID")
        result = answer_question(chunks, "question")
        assert not result["success"]
        assert "api key" in result["error"].lower()

    def test_empty_response_text_returns_failure(self):
        chunks = _make_chunks(1)
        resp = MagicMock()
        resp.candidates = [MagicMock()]
        resp.text = None
        self.fake_client.models.generate_content.return_value = resp
        result = answer_question(chunks, "question")
        assert not result["success"]

    def test_no_candidates_returns_failure(self):
        chunks = _make_chunks(1)
        resp = MagicMock()
        resp.candidates = []
        self.fake_client.models.generate_content.return_value = resp
        result = answer_question(chunks, "question")
        assert not result["success"]
        assert "filtered" in result["error"].lower() or "response" in result["error"].lower()


# ===========================================================================
# Tests for summarize_document (mocked API)
# ===========================================================================

class TestSummarizeDocument:

    def setup_method(self):
        self.fake_client = _install_fake_client()

    def test_success(self):
        self.fake_client.models.generate_content.return_value = _mock_response(
            "## Summary\n- Exam on 15 March (Page 1)"
        )
        result = summarize_document("Full document text.", "notice.pdf")
        assert result["success"]
        assert "Summary" in result["summary"]

    def test_empty_text_returns_error(self):
        result = summarize_document("   ", "notice.pdf")
        assert not result["success"]
        assert "empty" in result["error"].lower() or "no text" in result["error"].lower()

    def test_long_document_truncated(self):
        long_text = "A" * 50_000
        self.fake_client.models.generate_content.return_value = _mock_response("Summary here.")
        result = summarize_document(long_text, "big.pdf")
        assert result["success"]
        assert result["truncated"] is True
        assert self.fake_client.models.generate_content.called

    def test_api_error_returns_failure(self):
        self.fake_client.models.generate_content.side_effect = Exception("PERMISSION_DENIED")
        result = summarize_document("Some text.", "notice.pdf")
        assert not result["success"]
        assert "permission" in result["error"].lower()


# ===========================================================================
# Tests for extract_deadlines (mocked API)
# ===========================================================================

class TestExtractDeadlines:

    def setup_method(self):
        self.fake_client = _install_fake_client()

    def test_success(self):
        self.fake_client.models.generate_content.return_value = _mock_response(
            "1. Submission deadline | 20 April 2025 | Submit by 5pm | Page 2"
        )
        result = extract_deadlines("Document text.", "notice.pdf")
        assert result["success"]
        assert "deadline" in result["deadlines"].lower() or "April" in result["deadlines"]

    def test_empty_text_returns_error(self):
        result = extract_deadlines("", "notice.pdf")
        assert not result["success"]

    def test_api_error_returns_failure(self):
        self.fake_client.models.generate_content.side_effect = Exception("503 UNAVAILABLE")
        result = extract_deadlines("Some text.", "notice.pdf")
        assert not result["success"]
        assert "unavailable" in result["error"].lower() or "try again" in result["error"].lower()


# ===========================================================================
# Tests for error classification helpers
# ===========================================================================

class TestErrorClassification:

    def test_api_key_invalid(self):
        msg = _classify_error("API_KEY_INVALID details")
        assert "api key" in msg.lower()

    def test_quota_exhausted(self):
        msg = _classify_error("RESOURCE_EXHAUSTED quota exceeded")
        assert "rate limit" in msg.lower() or "quota" in msg.lower()

    def test_429_rate_limit(self):
        msg = _classify_error("429 Too Many Requests")
        assert "rate limit" in msg.lower() or "quota" in msg.lower()

    def test_permission_denied(self):
        msg = _classify_error("PERMISSION_DENIED")
        assert "permission" in msg.lower()

    def test_unavailable(self):
        msg = _classify_error("UNAVAILABLE service temporarily down")
        assert "unavailable" in msg.lower() or "try again" in msg.lower()

    def test_503(self):
        msg = _classify_error("503 Backend Error")
        assert "unavailable" in msg.lower() or "try again" in msg.lower()

    def test_timeout(self):
        msg = _classify_error("DEADLINE_EXCEEDED timeout")
        assert "timed out" in msg.lower() or "timeout" in msg.lower()

    def test_unknown_error_does_not_expose_details(self):
        """Generic errors must not leak raw exception strings."""
        msg = _classify_error("some internal server error with secrets xyz")
        # Must be a generic message, not echoing "secrets xyz"
        assert "secrets" not in msg
        assert len(msg) < 100   # Short, friendly message


class TestRetryHelpers:

    def test_quota_is_retryable(self):
        assert _is_retryable("RESOURCE_EXHAUSTED")

    def test_429_is_retryable(self):
        assert _is_retryable("429 Too Many Requests")

    def test_unavailable_is_retryable(self):
        assert _is_retryable("UNAVAILABLE")

    def test_503_is_retryable(self):
        assert _is_retryable("503 service error")

    def test_invalid_key_not_retryable(self):
        assert not _is_retryable("API_KEY_INVALID")

    def test_permission_denied_not_retryable(self):
        assert not _is_retryable("PERMISSION_DENIED")


class TestModelNotFound:

    def test_not_found_detected(self):
        assert _is_model_not_found("NOT_FOUND model does not exist")

    def test_404_detected(self):
        assert _is_model_not_found("404 Model unavailable")

    def test_generic_invalid_argument_not_treated_as_model_not_found(self):
        assert not _is_model_not_found("INVALID_ARGUMENT bad payload")

    def test_quota_not_model_not_found(self):
        assert not _is_model_not_found("RESOURCE_EXHAUSTED quota")


class TestActiveModelConfig:

    def test_retired_models_removed(self):
        retired = {"gemini-1.5-flash", "gemini-2.0-flash", "gemini-2.5-flash"}
        assert GEMINI_MODEL not in retired
        assert GEMINI_FALLBACK_MODEL not in retired

    def test_temperature_omitted_for_flash_lite(self):
        cfg = _build_generation_config("gemini-3.5-flash-lite", 1024, "sys")
        assert cfg.temperature is None
        assert cfg.system_instruction == "sys"

    def test_temperature_set_for_flash_model(self):
        cfg = _build_generation_config("gemini-3.8-flash", 1024, "sys")
        assert cfg.temperature == 0.2

    def test_create_gemini_client_isolated(self):
        with patch("src.gemini_service.genai.Client") as mock_cls:
            mock_cls.return_value = MagicMock()
            ok, client, model_name = create_gemini_client(api_key="AIzaTestKey123")
        assert ok
        assert client is not None
        assert model_name == GEMINI_MODEL

    def test_fatal_api_error_detection(self):
        assert is_fatal_api_error("Invalid Gemini API key.")
        assert is_fatal_api_error("Gemini API rate limit or quota reached.")
        assert is_fatal_api_error("Permission denied by Gemini API.")
        assert not is_fatal_api_error("Gemini returned an empty response.")
