
import tempfile
import unittest

import numpy as np

from app.vector_store.chroma_store import ChromaVectorStore


class TestChromaVectorStore(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        self.store = ChromaVectorStore(
            persist_directory=self.temp_dir.name,
            collection_name="test_chunks"
        )

        self.chunks = [
            {
                "id": "chunk_1",
                "content": "Python is a programming language.",
                "metadata": {"source": "python.pdf", "page": 1}
            },
            {
                "id": "chunk_2",
                "content": "PostgreSQL is a relational database.",
                "metadata": {"source": "database.pdf", "page": 2}
            }
        ]

        self.embeddings = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0]
            ],
            dtype=np.float32
        )

        self.store.upsert(
            self.chunks,
            self.embeddings
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_upsert_stores_chunks(self):
        self.assertEqual(self.store.count(), 2)

    def test_search_returns_nearest_chunk(self):
        results = self.store.search(
            np.array([1.0, 0.0, 0.0]),
            top_k=1
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], "chunk_1")

    def test_metadata_filter(self):
        results = self.store.search(
            np.array([1.0, 0.0, 0.0]),
            top_k=5,
            metadata_filter={"source": "database.pdf"}
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], "chunk_2")

    def test_upsert_updates_existing_id(self):
        updated_chunks = [
            {
                "id": "chunk_1",
                "content": "Updated Python documentation.",
                "metadata": {"source": "python.pdf", "page": 1}
            }
        ]

        updated_embeddings = np.array(
            [[1.0, 0.0, 0.0]],
            dtype=np.float32
        )

        self.store.upsert(
            updated_chunks,
            updated_embeddings
        )

        self.assertEqual(self.store.count(), 2)

        results = self.store.search(
            np.array([1.0, 0.0, 0.0]),
            top_k=1
        )

        self.assertEqual(
            results[0]["content"],
            "Updated Python documentation."
        )

    def test_data_survives_reconnection(self):
        reopened_store = ChromaVectorStore(
            persist_directory=self.temp_dir.name,
            collection_name="test_chunks"
        )

        self.assertEqual(reopened_store.count(), 2)

        results = reopened_store.search(
            np.array([1.0, 0.0, 0.0]),
            top_k=1
        )

        self.assertEqual(results[0]["id"], "chunk_1")


if __name__ == "__main__":
    unittest.main()
