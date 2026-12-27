from app.chunking.recursive_pipeline import chunk_documents
from app.ingestion.pdf_loader import load_pdf


documents = load_pdf("data/raw/sample.pdf")

chunks = chunk_documents(
    documents,
    chunk_size=500
)

for chunk in chunks:

    print("\nMetadata:", chunk["metadata"])
    print("Content:", chunk["content"])
    print("-" * 50)