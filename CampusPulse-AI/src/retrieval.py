"""
retrieval.py
------------
Splits extracted PDF text into overlapping chunks and retrieves the most
relevant chunks for a given query using TF-IDF cosine similarity.

WHY TF-IDF instead of embeddings?
  Embedding every chunk at upload time adds one API call per chunk/batch,
  increasing latency and free-tier quota consumption. TF-IDF runs locally,
  needs no API key, and performs well for the keyword-heavy language found in
  college notices and circulars.

  Trade-off: TF-IDF is lexical (keyword-based), not semantic. For example,
  "submission deadline" and "last date to submit" may not match well unless
  both phrases appear in the same chunk. Cross-language queries (e.g. a Hindi
  question against an English PDF) also cannot match lexically.

Key public functions:
    build_chunk_index(pdf_results)                -> ChunkIndex
    retrieve_relevant_chunks(index, query, top_k) -> list[dict]
    get_document_full_text(pdf_results, filename) -> str
"""

import unicodedata
from collections import Counter
import numpy as np


# ---------------------------------------------------------------------------
# Chunking parameters
# ---------------------------------------------------------------------------

# Target chunk size in characters. College notices are dense, so 800 chars
# (~120 words) gives enough context per chunk.
CHUNK_SIZE = 800

# Overlap between consecutive chunks so that sentences cut at a boundary
# are still represented in the adjacent chunk.
CHUNK_OVERLAP = 150

# Minimum characters for a chunk to be indexed. Very short fragments add
# noise to retrieval without providing useful context.
MIN_CHUNK_LENGTH = 30


# ---------------------------------------------------------------------------
# Data structure returned by build_chunk_index
# ---------------------------------------------------------------------------

class ChunkIndex:
    """Holds all chunks and their TF-IDF vectors for fast retrieval."""

    def __init__(self, chunks: list, tfidf_matrix, vocabulary: dict, idf: np.ndarray):
        self.chunks = chunks                # list of chunk dicts
        self.tfidf_matrix = tfidf_matrix    # numpy array (n_chunks x vocab_size)
        self.vocabulary = vocabulary        # word -> column index
        self.idf = idf                      # idf weight per vocabulary word
        self.is_empty = len(chunks) == 0


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

def _split_into_chunks(text: str, page_number: int, filename: str) -> list:
    """
    Split a single page's text into overlapping fixed-size character chunks.

    Guarantees forward progress on every iteration (no infinite loops even when
    a sentence break appears early in a chunk) and stops cleanly at the end of
    the page (no duplicate trailing fragment chunks).

    Each chunk dict contains:
        "text"        : str  — the chunk content
        "page_number" : int  — 1-based page number this chunk came from
        "filename"    : str  — original PDF filename
        "chunk_id"    : str  — unique identifier for the chunk
    """
    chunks = []
    if not text:
        return chunks

    text_len = len(text)
    start = 0
    chunk_index = 0

    while start < text_len:
        end = min(start + CHUNK_SIZE, text_len)

        # Try to break at a sentence boundary in the latter half of the chunk
        # so chunks stay reasonably sized and forward progress is guaranteed.
        if end < text_len:
            min_break = start + max(CHUNK_SIZE // 2, CHUNK_OVERLAP + MIN_CHUNK_LENGTH)
            breakpoint_idx = text.rfind(". ", min_break, end)
            if breakpoint_idx == -1:
                breakpoint_idx = text.rfind("\n", min_break, end)
            if breakpoint_idx != -1:
                end = breakpoint_idx + 1  # include the period/newline

        chunk_text = text[start:end].strip()

        if len(chunk_text) >= MIN_CHUNK_LENGTH:
            chunks.append(
                {
                    "text": chunk_text,
                    "page_number": page_number,
                    "filename": filename,
                    "chunk_id": f"{filename}::p{page_number}::c{chunk_index}",
                }
            )
            chunk_index += 1

        # Reached the end of the page — stop immediately to avoid duplicating
        # the trailing overlap window as a standalone fragment.
        if end >= text_len:
            break

        # Advance with overlap, strictly guaranteeing forward progress.
        next_start = end - CHUNK_OVERLAP
        if next_start <= start:
            next_start = start + max(1, CHUNK_SIZE - CHUNK_OVERLAP)
        start = next_start

    return chunks


def build_chunks_from_pdf_results(pdf_results: list) -> list:
    """
    Convert a list of PDF extraction results into a flat list of chunk dicts.
    Only processes documents that have_text=True and no fatal error.
    """
    all_chunks = []
    for result in pdf_results:
        if result.get("error") or not result.get("has_text"):
            continue
        for page in result["pages"]:
            page_chunks = _split_into_chunks(
                page["text"],
                page["page_number"],
                result["filename"],
            )
            all_chunks.extend(page_chunks)
    return all_chunks


# ---------------------------------------------------------------------------
# TF-IDF vectorisation
# ---------------------------------------------------------------------------

# Unicode categories that form part of a word token.
# L* = letters (Lo, Ll, Lu, Lt, Lm)
# M* = combining marks — CRITICAL for Indian scripts:
#       Mc (Spacing Mark)  — vowel signs like ी ा ે ા
#       Mn (Nonspacing Mark) — viramas like ् ્ that join consonant clusters
#       Me (Enclosing Mark) — rare, included for completeness
# Nd = decimal digits (0-9 in any script)
_WORD_CATEGORIES = frozenset({
    "Ll", "Lu", "Lt", "Lm", "Lo",
    "Mn", "Mc", "Me",
    "Nd",
})


def _tokenize(text: str) -> list:
    """
    Unicode-aware tokenizer: NFC-normalize, lowercase, strip punctuation,
    split on whitespace.

    Preserves Hindi (Devanagari) and Gujarati script conjunct clusters by
    keeping Unicode combining marks (category Mc/Mn) alongside letters.
    NFC normalization ensures composed and decomposed forms of the same
    word produce identical tokens.
    """
    if not text:
        return []
    text = unicodedata.normalize("NFC", text).lower()

    cleaned = []
    for ch in text:
        if ch in " \t\n\r":
            cleaned.append(ch)
        elif unicodedata.category(ch) in _WORD_CATEGORIES:
            cleaned.append(ch)
        else:
            cleaned.append(" ")
    tokens = "".join(cleaned).split()
    return [t for t in tokens if len(t) > 1]


def _build_vocabulary(all_tokens_per_doc: list) -> dict:
    """Build a vocabulary (word -> index) from all document token lists."""
    vocab = {}
    for tokens in all_tokens_per_doc:
        for token in tokens:
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def _compute_tfidf(tokens: list, vocabulary: dict, idf: np.ndarray) -> np.ndarray:
    """Compute an L2-normalised TF-IDF vector for a list of tokens."""
    vec = np.zeros(len(vocabulary), dtype=np.float32)
    if not tokens:
        return vec

    counts = Counter(tokens)
    total = len(tokens)

    for word, count in counts.items():
        idx = vocabulary.get(word)
        if idx is not None:
            tf = count / total
            vec[idx] = tf * idf[idx]

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm

    return vec


def build_chunk_index(pdf_results: list) -> "ChunkIndex":
    """
    Build a TF-IDF retrieval index from PDF extraction results.

    Args:
        pdf_results: list returned by pdf_processor.process_multiple_pdfs()

    Returns:
        A ChunkIndex object ready for retrieve_relevant_chunks().
    """
    chunks = build_chunks_from_pdf_results(pdf_results)

    if not chunks:
        return ChunkIndex([], np.array([]), {}, np.array([]))

    tokenized_chunks = [_tokenize(chunk["text"]) for chunk in chunks]
    vocabulary = _build_vocabulary(tokenized_chunks)
    vocab_size = len(vocabulary)

    if vocab_size == 0:
        return ChunkIndex([], np.array([]), {}, np.array([]))

    n_chunks = len(chunks)

    # Smooth IDF: log((1 + n) / (1 + df)) + 1
    df = np.zeros(vocab_size, dtype=np.float32)
    for tokens in tokenized_chunks:
        for token in set(tokens):
            df[vocabulary[token]] += 1

    idf = (np.log((1.0 + n_chunks) / (1.0 + df)) + 1.0).astype(np.float32)

    tfidf_matrix = np.zeros((n_chunks, vocab_size), dtype=np.float32)
    for i, tokens in enumerate(tokenized_chunks):
        tfidf_matrix[i] = _compute_tfidf(tokens, vocabulary, idf)

    return ChunkIndex(chunks, tfidf_matrix, vocabulary, idf)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve_relevant_chunks(index: "ChunkIndex", query: str, top_k: int = 5) -> list:
    """
    Retrieve the top-k most relevant chunks for a user query.

    Args:
        index : ChunkIndex built by build_chunk_index()
        query : The user's question (plain text)
        top_k : Maximum number of chunks to return

    Returns:
        A list of chunk dicts (at most top_k items), sorted by relevance score
        descending. Each dict contains the original chunk fields plus a
        "score" key (float, 0-1).
    """
    if index is None or index.is_empty or top_k <= 0:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    query_vec = _compute_tfidf(query_tokens, index.vocabulary, index.idf)
    if not np.any(query_vec):
        return []

    scores = index.tfidf_matrix.dot(query_vec)
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        score = float(scores[idx])
        if score <= 0:
            break
        chunk = dict(index.chunks[idx])
        chunk["score"] = score
        results.append(chunk)

    return results


def get_document_full_text(pdf_results: list, filename: str) -> str:
    """
    Return the full concatenated text of a specific document by filename.
    Used for summarisation and deadline extraction.
    """
    for result in pdf_results:
        if result.get("filename") == filename and result.get("has_text"):
            page_texts = [
                f"[Page {page['page_number']}]\n{page['text']}"
                for page in result["pages"]
            ]
            return "\n\n".join(page_texts)
    return ""
