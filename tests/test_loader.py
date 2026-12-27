from app.ingestion.pdf_loader import load_pdf

documents = load_pdf("data/raw/sample.pdf")

for document in documents:

    print("Metadata:", document["metadata"])

    print("Content:")
    print(document["content"][:500])

    print("-" * 50)