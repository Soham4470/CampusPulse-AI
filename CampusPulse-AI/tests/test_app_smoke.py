"""
test_app_smoke.py
-----------------
Smoke and security tests for app.py using Streamlit's AppTest runner.
No real Gemini API calls are made.
"""

import os
import sys
import tomllib
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


class TestAppSmokeAndSecurity:

    def test_all_pages_render_without_exception(self):
        """Every sidebar page must render cleanly with no API key configured."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()
            assert not at.exception, f"Home page raised: {at.exception}"

            pages = [
                "Upload Documents",
                "Ask Questions",
                "Summaries",
                "Deadlines",
                "About",
                "Home",
            ]
            for page_name in pages:
                at.session_state["current_page"] = page_name
                at.run()
                assert not at.exception, f"Page '{page_name}' raised: {at.exception}"

    def test_gemini_error_is_html_escaped_on_all_guard_pages(self):
        """Malicious HTML in gemini_error must be escaped, never rendered raw."""
        payload = "<script>alert('xss')</script>"
        with patch(
            "src.gemini_service.create_gemini_client",
            return_value=(False, None, payload),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()
            at.session_state["pdf_results"] = [
                {
                    "filename": "notice.pdf",
                    "pages": [{
                        "page_number": 1,
                        "text": "The annual examination schedule notice has been released for all students.",
                        "ocr_used": False,
                    }],
                    "total_pages": 1,
                    "has_text": True,
                    "warnings": [],
                    "error": None,
                    "ocr_applied": False,
                }
            ]
            from src.retrieval import build_chunk_index
            at.session_state["chunk_index"] = build_chunk_index(at.session_state["pdf_results"])

            for page_name in ("Ask Questions", "Summaries", "Deadlines"):
                at.session_state["current_page"] = page_name
                at.run()
                assert not at.exception
                rendered = "\n".join(m.value for m in at.markdown)
                assert "<script>" not in rendered, f"Unescaped HTML on {page_name}"
                assert "&lt;script&gt;" in rendered, f"Escaped text missing on {page_name}"

    def test_active_navigation_switches_page(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()
            upload_btn = [b for b in at.sidebar.button if "Upload Documents" in b.label][0]
            upload_btn.click().run()
            assert at.session_state["current_page"] == "Upload Documents"
            assert not at.exception

    def test_streamlit_theme_config_valid_and_cohesive(self):
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            ".streamlit",
            "config.toml",
        )
        assert os.path.exists(config_path), ".streamlit/config.toml missing"
        with open(config_path, "rb") as f:
            cfg = tomllib.load(f)
        theme = cfg["theme"]
        assert theme["base"] == "light"
        assert theme["primaryColor"].lower() == "#1e3a5f"
        assert theme["sidebar"]["backgroundColor"].lower() == "#f6f7f9"

    def test_chat_bubbles_render_and_escape_html(self):
        with patch(
            "src.gemini_service.create_gemini_client",
            return_value=(True, object(), "gemini-3.5-flash-lite"),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()
            from src.retrieval import build_chunk_index
            pdfs = [{
                "filename": "exam.pdf",
                "pages": [{"page_number": 1, "text": "The annual examination begins on 15 March 2025.", "ocr_used": False}],
                "total_pages": 1,
                "has_text": True,
                "warnings": [],
                "error": None,
                "ocr_applied": False,
            }]
            at.session_state["pdf_results"] = pdfs
            at.session_state["chunk_index"] = build_chunk_index(pdfs)
            at.session_state["chat_history"] = [
                {"role": "user", "content": "<b>When is the exam?</b>", "sources": [], "fabricated": [], "is_error": False},
                {"role": "assistant", "content": "Exam starts 15 March <img src=x onerror=alert(1)>", "sources": [{"filename": "exam.pdf", "page_number": 1}], "fabricated": [9], "is_error": False},
                {"role": "assistant", "content": "Rate limit reached.", "sources": [], "fabricated": [], "is_error": True},
            ]
            at.session_state["current_page"] = "Ask Questions"
            at.run()
            assert not at.exception
            rendered = "\n".join(m.value for m in at.markdown)
            assert "<img src=x" not in rendered
            assert "&lt;b&gt;" in rendered
            assert "exam.pdf" in rendered
            assert "cp-bubble-err" in rendered
