
from pathlib import Path

import chromadb
import numpy as np


class ChromaVectorStore:

    def __init__(
        self,
        persist_directory: str = "data/chroma",
        collection_name: str = "knowledge_chunks"
    ):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        # Connect to persistent ChromaDB.
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        # Create the collection if it doesn't exist.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    @staticmethod
    def _prepare_metadata(metadata: dict) -> dict:
        """
        Chroma metadata values should be scalar values.
        Supported here: str, int, float, bool.
        """
        prepared = {}

        for key, value in metadata.items():
            if value is None:
                continue

            if isinstance(value, (str, int, float, bool)):
                prepared[key] = value
            else:
                raise ValueError(
                    f"Unsupported metadata value for '{key}'"
                )

        return prepared

    def upsert(
        self,
        chunks: list[dict],
        embeddings: np.ndarray
    ) -> None:

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunks and embeddings count must match"
            )

        if not chunks:
            return

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:
            chunk_id = chunk.get("id")
            content = chunk.get("content")

            if not chunk_id:
                raise ValueError("Every chunk must have an id")

            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    f"Chunk '{chunk_id}' has empty content"
                )

            ids.append(str(chunk_id))
            documents.append(content)

            metadata = chunk.get("metadata", {})
            metadatas.append(
                self._prepare_metadata(metadata)
            )

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Embeddings must be a 2D matrix")

        if not np.all(np.isfinite(vectors)):
            raise ValueError("Embeddings contain invalid values")

        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Embeddings cannot contain zero vectors")

        # Insert new records or update existing records by ID.
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=vectors.tolist(),
            metadatas=metadatas
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        metadata_filter: dict | None = None
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        total_records = self.collection.count()

        if total_records == 0:
            return []

        query = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query.ndim != 1:
            raise ValueError(
                "Query embedding must be a 1D vector"
            )

        if not np.all(np.isfinite(query)):
            raise ValueError("Query embedding contains invalid values")

        if np.linalg.norm(query) == 0:
            raise ValueError("Query embedding cannot be a zero vector")

        query_arguments = {
            "query_embeddings": [query.tolist()],
            "n_results": min(top_k, total_records),
            "include": [
                "documents",
                "metadatas",
                "distances"
            ]
        }

        if metadata_filter:
            query_arguments["where"] = metadata_filter

        raw_results = self.collection.query(
            **query_arguments
        )

        results = []

        ids = raw_results["ids"][0]
        documents = raw_results["documents"][0]
        metadatas = raw_results["metadatas"][0]
        distances = raw_results["distances"][0]

        for chunk_id, content, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances
        ):
            results.append({
                "id": chunk_id,
                "content": content,
                "metadata": metadata,
                "score": 1.0 - distance
            })

        return results

    def delete_by_source(self, source: str) -> None:
        self.collection.delete(
            where={"source": source}
        )

    def count(self) -> int:
        return self.collection.count()
