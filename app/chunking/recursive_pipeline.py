
from app.chunking.recursive import recursive_chunk_text

def chunk_documents(
    documents: list[dict],
    chunk_size: int = 500
) -> list[dict]:

    all_chunks = []

    for document in documents:

        content = document["content"]
        metadata = document["metadata"]

        chunks = recursive_chunk_text(
            text=content,
            chunk_size=chunk_size
        )

        for index, chunk in enumerate(chunks):

            all_chunks.append({
                "content": chunk,
                "metadata": {
                    **metadata,
                    "chunk_index": index
                }
            })

    return all_chunks