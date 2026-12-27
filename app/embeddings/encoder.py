
from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingEncoder:

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2"
    ):

        self.model_name = model_name

        self.model = SentenceTransformer(
            model_name
        )

    def encode(
        self,
        texts: list[str]
    ) -> np.ndarray:

        if not texts:
            return np.empty(
                (0, self.model.get_sentence_embedding_dimension()),
                dtype=np.float32
            )

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return embeddings

    @property
    def dimension(self) -> int:

        return self.model.get_sentence_embedding_dimension()

    @property
    def max_sequence_length(self) -> int:

        return self.model.max_seq_length
