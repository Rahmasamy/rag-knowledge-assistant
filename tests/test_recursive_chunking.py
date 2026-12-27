
import unittest

from app.chunking.recursive import recursive_chunk_text

class TestRecursiveChunking(unittest.TestCase):

    def test_empty_text(self):
        self.assertEqual(recursive_chunk_text(""), [])

    def test_small_text(self):
        text = "RAG combines retrieval and generation."

        chunks = recursive_chunk_text(
            text,
            chunk_size=100
        )

        self.assertEqual(chunks, [text])

    def test_chunk_size_limit(self):
        text = (
            "First paragraph.\n\n"
            "Second paragraph.\n\n"
            "Third paragraph."
        )

        chunks = recursive_chunk_text(
            text,
            chunk_size=25
        )

        for chunk in chunks:
            self.assertLessEqual(len(chunk), 25)

    def test_preserves_original_content(self):
        text = (
            "Python is powerful. "
            "RAG uses retrieval. "
            "Embeddings represent meaning."
        )

        chunks = recursive_chunk_text(
            text,
            chunk_size=25
        )

        reconstructed = "".join(chunks)

        self.assertEqual(reconstructed, text)

    def test_invalid_chunk_size(self):
        with self.assertRaises(ValueError):
            recursive_chunk_text(
                "Some text",
                chunk_size=0
            )

if __name__ == "__main__":
    unittest.main()