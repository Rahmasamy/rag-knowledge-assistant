
import unittest

from app.chunking.fixed import chunk_text
from app.chunking.pipeline import chunk_documents


class TestFixedChunking(unittest.TestCase):

    def test_empty_text(self):
        result = chunk_text("")

        self.assertEqual(result, [])

    def test_text_smaller_than_chunk_size(self):
        result = chunk_text(
            "Python is awesome",
            chunk_size=10
        )

        self.assertEqual(len(result), 1)

    def test_pipeline_with_small_chunk_size(self):
        result = chunk_documents(
            [{"content": "one two three", "metadata": {}}],
            chunk_size=2
        )

        self.assertEqual(
            [chunk["content"] for chunk in result],
            ["one two", "two three"]
        )

    def test_correct_number_of_chunks(self):
        text = " ".join(str(i) for i in range(250))

        result = chunk_text(
            text,
            chunk_size=100,
            chunk_overlap=20
        )

        self.assertEqual(len(result), 3)

    def test_overlap_between_chunks(self):
        text = " ".join(str(i) for i in range(150))

        result = chunk_text(
            text,
            chunk_size=100,
            chunk_overlap=20
        )

        first_chunk = result[0].split()
        second_chunk = result[1].split()

        self.assertEqual(
            first_chunk[-20:],
            second_chunk[:20]
        )

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text(
                "Python is awesome",
                chunk_size=10,
                chunk_overlap=10
            )


if __name__ == "__main__":
    unittest.main()
