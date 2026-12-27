
import hashlib
from app.ingestion.pdf_loader import load_pdf
from app.chunking.pipeline import chunk_documents
from app.embeddings.encoder import EmbeddingEncoder
from app.vector_store.chroma_store import ChromaVectorStore


def generate_chunk_id(chunk: dict) -> str:
    metadata = chunk["metadata"]

    identity = (
        f'{metadata["source"]}:'
        f'{metadata["page"]}:'
        f'{metadata["chunk_index"]}'
    )

    return hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()


def main():
    # 1. Load PDF pages.
    documents = load_pdf("data/raw/sample.pdf")

    print("Loaded pages:", len(documents))

    # 2. Split documents into chunks.
    chunks = chunk_documents(
        documents,
        chunk_size=100,
        chunk_overlap=20
    )

    print("Generated chunks:", len(chunks))

    # Give every chunk a stable ID.
    for chunk in chunks:
        chunk["id"] = generate_chunk_id(chunk)

    # 3. Generate embeddings.
    encoder = EmbeddingEncoder()

    contents = [
        chunk["content"]
        for chunk in chunks
    ]

    embeddings = encoder.encode(contents)

    print("Embedding shape:", embeddings.shape)

    # 4. Connect to persistent ChromaDB.
    store = ChromaVectorStore()

    # 5. Store chunks and embeddings.
    store.upsert(chunks, embeddings)

    print("Stored records:", store.count())

    # 6. Search.
    query = "What is the main topic of this document?"

    query_embedding = encoder.encode([query])[0]

    results = store.search(
        query_embedding=query_embedding,
        top_k=5
    )

    print("\nQuery:", query)
    print("\nSearch results:")

    for result in results:
        print("-" * 60)
        print("ID:", result["id"])
        print("Similarity:", round(result["score"], 4))
        print("Content:", result["content"])
        print("Metadata:", result["metadata"])


if __name__ == "__main__":
    main()
