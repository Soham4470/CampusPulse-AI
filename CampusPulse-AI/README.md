# CampusPulse AI — Intelligent Campus Assistant

> A college internship project that helps students understand college notices,
> circulars, academic PDFs, assignment instructions, and examination announcements
> using Google Gemini AI.

---

## 📋 Features

| Feature | Description |
|---|---|
| 📂 PDF Upload | Upload multiple college PDFs (up to 20 MB each) with magic-byte validation |
| 💬 Ask Questions | Chat with your documents — get answers with **validated** citations |
| 📋 Summaries | Generate concise, accurate document summaries with page references |
| 📅 Deadlines | Extract important dates and submission deadlines |
| 🌐 Multilingual | Answers in English, Hindi (हिंदी), or Gujarati (ગુજરાતી) |
| 🔍 OCR | Read scanned PDFs automatically when Tesseract is installed (optional) |

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| Web UI | Streamlit |
| AI Model | Google Gemini 3.5 Flash-Lite (fallback: Gemini 3.8 Flash; override via `GEMINI_MODEL`) |
| PDF Extraction | PyMuPDF (fitz) |
| OCR (optional) | Tesseract + pytesseract + Pillow |
| Retrieval | TF-IDF cosine similarity (NumPy) — Unicode & NFC-aware |
| Env variables | python-dotenv / Streamlit secrets |

---

## 📁 Folder Structure

```
CampusPulse-AI/
├── app.py                    ← Main Streamlit app (entry point)
├── requirements.txt          ← Python dependencies
├── README.md                 ← This file
├── .env.example              ← Template for your .env file
├── pytest.ini                ← Pytest configuration
├── src/
│   ├── __init__.py
│   ├── pdf_processor.py      ← PDF validation (%PDF-, page/size caps), extraction
│   ├── retrieval.py          ← Unicode/NFC-aware TF-IDF chunking and retrieval
│   ├── gemini_service.py     ← Session-isolated Gemini 3.x client & citation validation
│   └── ocr_processor.py      ← Optional OCR for scanned PDFs (requires Tesseract)
└── tests/
    ├── __init__.py
    ├── test_pdf_processor.py ← PDF validation, security hardening & integration tests
    ├── test_retrieval.py     ← TF-IDF, chunking regression & multilingual tests
    ├── test_gemini_service.py← Fully mocked Gemini API & citation tests
    └── test_app_smoke.py     ← Streamlit AppTest smoke & XSS-escaping tests
```

---

## 🚀 Setup and Installation (Windows PowerShell)

### Step 1 — Check Python is installed

```powershell
python --version
```

You need Python 3.11 or newer. Download it from https://python.org if needed.

### Step 2 — Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

> **If you get a permissions error**, run this first:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### Step 3 — Install dependencies

```powershell
pip install -r requirements.txt
```

---

## 🔑 Setting up your Gemini API Key

### Get a free API key

1. Go to [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Sign in with your Google account
3. Click **"Create API Key"**
4. Copy the key

### Create the `.env` file

```powershell
Copy-Item .env.example .env
```

Open `.env` in any text editor and replace the placeholder:

```
GEMINI_API_KEY=your_actual_key_here
```

> ⚠️ **Never commit the `.env` file to Git.** It is already listed in `.gitignore`.

---

## 🔍 OCR Setup (Optional — for Scanned PDFs)

OCR lets CampusPulse AI read scanned PDF pages (images of text). It is optional — the app works fully without it for text-based PDFs.

### Step 1 — Install Tesseract OCR

Download from: https://github.com/UB-Mannheim/tesseract/wiki

During installation:
- Check **Hindi (hin)** to enable Hindi OCR.
- Check **Gujarati (guj)** to enable Gujarati OCR.

After installation, add Tesseract to your PATH:
```
C:\Program Files\Tesseract-OCR
```

Verify:
```powershell
tesseract --version
```

### Step 2 — Install Python OCR packages

```powershell
pip install pytesseract
```

> Pillow is already installed as part of the main requirements.

### Step 3 — Restart the application

OCR activates automatically when Tesseract is detected.

---

## ▶️ Running the Application

```powershell
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

---

## 🧪 Running Tests

```powershell
python -m pytest tests/ -v
```

Expected: **144 tests passed** — no API key required (all Gemini tests are mocked).

---

## 🌐 Deploying to Streamlit Community Cloud

1. Push your project to a **public GitHub repository** (`.env` is in `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in.
3. Click **"New app"**, select your repository, set main file to `app.py`.
4. Under **"Advanced settings → Secrets"**, add:
   ```toml
   GEMINI_API_KEY = "your_actual_key_here"
   ```
5. Click **Deploy**.

> Note: OCR (Tesseract) is not available on Streamlit Community Cloud. The app will
> handle scanned PDFs gracefully with a clear message.

---

## 🔒 Privacy

- Uploaded documents are stored **only in your browser session** (Streamlit `session_state`) with per-session Gemini client isolation.
- They are **not saved to disk** and not shared with other users.
- When you use Ask, Summarise, or Deadlines, relevant document text is sent to **Google's Gemini API**.
- On the Gemini API free tier, Google may use submitted prompts and responses to improve its products.
- Do not upload confidential, personal, or sensitive documents.
- Data is cleared when the browser tab is closed or the app restarts.

---

## ⚠️ Known Limitations

| Limitation | Detail |
|---|---|
| **Scanned PDFs without OCR** | Pages with no extractable text require Tesseract OCR (optional). |
| **TF-IDF retrieval** | Keyword-based. "Submission deadline" and "last date to submit" may not match. |
| **Citations are retrieval-verified** | The UI shows only citations that reference actually-retrieved chunks. The model may still use phrasing not exactly matching source text. |
| **Session storage** | Documents clear when you close the tab or restart the app. |
| **Free-tier limits** | Gemini free tier has rate limits. The app retries automatically and shows a friendly error. |
| **File & batch limits** | Maximum 20 MB, 200 pages per PDF, 20 files per batch. |
| **Document truncation** | Summaries and deadline extraction analyse the first 30,000 characters per PDF (with UI warning when truncated). |
| **Concurrency** | Not load-tested for simultaneous users. |

---

## 🔧 Troubleshooting

| Issue | Solution |
|---|---|
| "Gemini AI is not connected" | Check your `.env` file contains a valid `GEMINI_API_KEY`. |
| "Rate limit reached" | Wait 60 seconds and try again. Free tier allows ~15 requests/minute. |
| "Scanned document" warning | Install Tesseract OCR (see OCR Setup section). |
| "Password-protected PDF" | Unlock the PDF first (open in a PDF reader and save without password). |
| App won't start | Run `python -m pytest tests/ -q` to check for import errors. |

---

## 🔮 Suggested Next Improvements

1. **Semantic retrieval** using `text-embedding-004` for better search quality.
2. **Document persistence** across sessions using SQLite.
3. **Feedback button** so students can flag incorrect answers.
4. **Batch deadline export** as a downloadable CSV.

---

## 🎓 Project Information

- **Project type:** College Internship MVP
- **AI Model:** Google Gemini 3.5 Flash-Lite (fallback: Gemini 3.8 Flash; override via `GEMINI_MODEL`)
- **Tests:** 144 automated tests (all Gemini API calls mocked; no live API key required)
- **License:** For educational use
