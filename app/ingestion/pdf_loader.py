import pymupdf

def load_pdf(file_path: str) -> list[dict]:

    documents = []

    pdf = pymupdf.open(file_path)

    for page_number, page in enumerate(pdf):

        text = page.get_text()

        documents.append({
            "content": text,
            "metadata": {
                "source": file_path,
                "page": page_number + 1
            }
        })

    pdf.close()

    return documents