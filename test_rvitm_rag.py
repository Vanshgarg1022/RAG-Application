import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rvitm_rag import (
    PDF_PATH,
    TextChunk,
    build_chunks,
    chunk_text,
    extract_pdf_pages,
    generate_answer,
    retrieve_chunks,
)


class ChunkTextTests(unittest.TestCase):
    def test_chunks_respect_size_and_preserve_overlap(self):
        text = " ".join(
            f"Sentence {index} has some useful college information."
            for index in range(30)
        )

        chunks = chunk_text(text, chunk_size=100, overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))
        self.assertTrue(
            any(
                set(chunks[index].split()) & set(chunks[index + 1].split())
                for index in range(len(chunks) - 1)
            )
        )
        normalized_text = " ".join(text.split())
        for chunk in chunks:
            start = normalized_text.find(chunk)
            self.assertGreaterEqual(start, 0)
            self.assertTrue(start == 0 or normalized_text[start - 1] == " ")

    def test_invalid_chunk_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("some text", chunk_size=10, overlap=10)


class CollegePdfTests(unittest.TestCase):
    def test_attached_pdf_extracts_and_chunks_college_information(self):
        pages = extract_pdf_pages(PDF_PATH)
        chunks = build_chunks(pages)
        all_text = " ".join(chunk.text for chunk in chunks)

        self.assertEqual(len(pages), 5)
        self.assertTrue(chunks)
        self.assertIn("Master of Computer Applications", all_text)
        self.assertTrue(all(1 <= chunk.page_number <= len(pages) for chunk in chunks))

    def test_semantic_retrieval_finds_programmes_from_a_paraphrased_query(self):
        chunks = build_chunks(extract_pdf_pages(PDF_PATH))

        results, dimensions = retrieve_chunks(
            "Which academic degrees can students study at RVITM?", chunks, 3
        )

        self.assertEqual(dimensions, 384)
        self.assertEqual(results[0][0].page_number, 2)


class AnswerGenerationTests(unittest.TestCase):
    @patch.dict(
        os.environ,
        {"GROQ_API_KEY": "test-key", "GROQ_MODEL": "test-chat-model"},
        clear=True,
    )
    @patch("groq.Groq")
    def test_answer_uses_retrieved_passages_and_configured_model(self, groq_class):
        client = groq_class.return_value
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="RVITM offers BE and MCA [Page 5].")
                )
            ]
        )

        answer = generate_answer(
            "What courses does RVITM offer?",
            [(TextChunk(page_number=5, text="BE and MCA are offered."), 0.8)],
        )

        self.assertEqual(answer, "RVITM offers BE and MCA [Page 5].")
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "test-chat-model")
        self.assertIn(
            "[Source: RVITM_College_Info_RAG.pdf, page 5]",
            request["messages"][1]["content"],
        )


if __name__ == "__main__":
    unittest.main()
