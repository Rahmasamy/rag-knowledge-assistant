
import re
import numpy as np

from app.embeddings.encoder import EmbeddingEncoder


class SemanticChunker:

    def __init__(
        self,
        similarity_threshold: float = 0.5,
        max_chunk_chars: int = 1000
    ):

        if not -1 <= similarity_threshold <= 1:
            raise ValueError("Invalid similarity threshold")

        if max_chunk_chars <= 0:
            raise ValueError("max_chunk_chars must be positive")

        self.similarity_threshold = similarity_threshold
        self.max_chunk_chars = max_chunk_chars

        self.encoder = EmbeddingEncoder()

    def split_sentences(self, text: str) -> list[str]:

        text = text.strip()

        if not text:
            return []

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    def chunk(self, text: str) -> list[str]:

        sentences = self.split_sentences(text)

        if not sentences:
            return []

        if len(sentences) == 1:
            return sentences

        embeddings = self.encoder.encode(sentences)

        chunks = []

        current_chunk = [sentences[0]]

        for index in range(1, len(sentences)):

            previous_embedding = embeddings[index - 1]
            current_embedding = embeddings[index]

            similarity = float(
                np.dot(
                    previous_embedding,
                    current_embedding
                )
            )

            candidate = " ".join(
                current_chunk + [sentences[index]]
            )

            should_split = (
                similarity < self.similarity_threshold
                or len(candidate) > self.max_chunk_chars
            )

            if should_split:

                chunks.append(
                    " ".join(current_chunk)
                )

                current_chunk = [sentences[index]]

            else:

                current_chunk.append(sentences[index])

        if current_chunk:
            chunks.append(
                " ".join(current_chunk)
            )

        return chunks
