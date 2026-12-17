"""Retrieve RVITM facts from the supplied PDF and answer with Groq."""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastembed import TextEmbedding
from pypdf import PdfReader

load_dotenv()

PDF_PATH = Path(__file__).with_name("RVITM_College_Info_RAG.pdf")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHAT_MODEL = "openai/gpt-oss-120b"
DEFAULT_QUERY = "What courses does RVITM offer?"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120


@dataclass(frozen=True)
class TextChunk:
    page_number: int
    text: str


def extract_pdf_pages(pdf_path: Path = PDF_PATH) -> list[tuple[int, str]]:
    """Extract searchable text from each PDF page, retaining page numbers."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"College information PDF not found: {pdf_path}")

    pages: list[tuple[int, str]] = []
    for page_number, page in enumerate(PdfReader(str(pdf_path)).pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((page_number, text))

    if not pages:
        raise ValueError(f"No extractable text found in PDF: {pdf_path}")
    return pages


def chunk_text(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """Split text into bounded, overlapping windows at nearby word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1")

    normalized_text = re.sub(r"\s+", " ", text).strip()
    chunks: list[str] = []
    start = 0

    while start < len(normalized_text):
        hard_end = min(start + chunk_size, len(normalized_text))
        end = hard_end
        if hard_end < len(normalized_text):
            sentence_end = normalized_text.rfind(". ", start, hard_end)
            word_end = normalized_text.rfind(" ", start, hard_end)
            boundary = sentence_end + 1 if sentence_end >= 0 else word_end
            if boundary > start + chunk_size // 2:
                end = boundary

        chunk = normalized_text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(normalized_text):
            break
        next_start = max(start + 1, end - overlap)
        if next_start < len(normalized_text) and normalized_text[next_start - 1] != " ":
            next_word_boundary = normalized_text.find(" ", next_start, end)
            if next_word_boundary >= 0:
                next_start = next_word_boundary + 1
        start = next_start

    return chunks


def build_chunks(pages: list[tuple[int, str]]) -> list[TextChunk]:
    return [
        TextChunk(page_number=page_number, text=text_chunk)
        for page_number, page_text in pages
        for text_chunk in chunk_text(page_text)
    ]


def retrieve_chunks(
    query: str, chunks: list[TextChunk], top_k: int
) -> tuple[list[tuple[TextChunk, float]], int]:
    """Create semantic sentence embeddings and rank them by cosine similarity."""
    if not chunks:
        raise ValueError("Cannot retrieve from an empty collection of chunks")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    model = TextEmbedding(model_name=EMBEDDING_MODEL)
    chunk_vectors = np.asarray(list(model.embed(chunk.text for chunk in chunks)))
    query_vector = np.asarray(next(model.query_embed(query)))
    chunk_vectors /= np.linalg.norm(chunk_vectors, axis=1, keepdims=True)
    query_vector /= np.linalg.norm(query_vector)
    similarities = chunk_vectors @ query_vector
    ranked_indices = np.argsort(similarities)[::-1][: min(top_k, len(chunks))]
    results = [
        (chunks[int(index)], float(similarities[index])) for index in ranked_indices
    ]
    return results, int(chunk_vectors.shape[1])


def generate_answer(query: str, retrieved: list[tuple[TextChunk, float]]) -> str:
    """Ask the chat model to answer only from the retrieved PDF passages."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Set it to use answer generation, or run "
            "with --retrieve-only to inspect retrieval without an API key."
        )

    try:
        from groq import Groq
    except ImportError as exc:
        raise RuntimeError(
            "Missing Groq dependency. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    context = "\n\n".join(
        f"[Source: RVITM_College_Info_RAG.pdf, page {chunk.page_number}]\n{chunk.text}"
        for chunk, _ in retrieved
    )
    response = Groq(api_key=api_key).chat.completions.create(
        model=os.getenv("GROQ_MODEL", DEFAULT_CHAT_MODEL),
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question using only the supplied RVITM source "
                    "passages. If the passages do not contain the answer, say "
                    "that the provided college document does not specify it. "
                    "Cite factual claims with the source page, for example [Page 2]."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {query}\n\nRetrieved passages:\n{context}",
            },
        ],
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("The Groq chat model returned an empty answer")
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask questions about RVITM using retrieval-augmented generation."
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Question about RVITM (defaults to a sample courses question)",
    )
    parser.add_argument(
        "--top-k", type=int, default=3, help="Number of passages to retrieve"
    )
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="Show retrieved passages without calling the Groq chat API",
    )
    args = parser.parse_args()
    query = " ".join(args.query).strip() or DEFAULT_QUERY

    pages = extract_pdf_pages()
    chunks = build_chunks(pages)
    print(f"1. Extracted text from {len(pages)} PDF pages: {PDF_PATH.name}")
    print(
        f"2. Chunked into {len(chunks)} passages "
        f"(max {CHUNK_SIZE} characters, {CHUNK_OVERLAP}-character overlap)"
    )
    print(f"3. Embedding passages and query with {EMBEDDING_MODEL}...")

    retrieved, embedding_dimensions = retrieve_chunks(query, chunks, args.top_k)
    print(
        f"   Created {len(chunks)} dense semantic embeddings "
        f"({embedding_dimensions} dimensions each)."
    )
    print(f"4. Top {len(retrieved)} retrieved passages for: {query}")
    for rank, (chunk, score) in enumerate(retrieved, start=1):
        print(
            f"\n[{rank}] page {chunk.page_number} | "
            f"cosine similarity {score:.3f}\n{chunk.text}"
        )

    if args.retrieve_only:
        return

    print("\n5. Generated answer:")
    print(generate_answer(query, retrieved))


if __name__ == "__main__":
    main()
