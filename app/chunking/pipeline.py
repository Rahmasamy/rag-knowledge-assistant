
from typing import Optional

from app.chunking.fixed import chunk_text


def chunk_documents(
    documents: list[dict],
    chunk_size: int = 100,
    chunk_overlap: Optional[int] = None
) -> list[dict]:

    all_chunks = []

    for document in documents:

        content = document["content"]
        metadata = document["metadata"]

        chunks = chunk_text(
            text=content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        for chunk_index, chunk in enumerate(chunks):

            all_chunks.append({
                "content": chunk,
                "metadata": {
                    **metadata,
                    "chunk_index": chunk_index
                }
            })

    return all_chunks
