
from app.chunking.semantic import SemanticChunker


def chunk_documents(
    documents: list[dict],
    similarity_threshold: float = 0.5
) -> list[dict]:

    chunker = SemanticChunker(
        similarity_threshold=similarity_threshold
    )

    all_chunks = []

    for document in documents:

        chunks = chunker.chunk(
            document["content"]
        )

        for index, chunk in enumerate(chunks):

            all_chunks.append({
                "content": chunk,
                "metadata": {
                    **document["metadata"],
                    "chunk_index": index
                }
            })

    return all_chunks
