
from pathlib import Path
import pymupdf  # PyMuPDF


def load_documents(data_dir: str) -> list[dict]:
    """
    Read all PDF files from a directory.

    Returns one record per PDF page, including:
    - Extracted text
    - Source PDF filename
    - Page number
    - Total number of pages
    """

    folder = Path(data_dir)

    if not folder.exists():
        raise FileNotFoundError(
            f"PDF data folder not found: {folder}"
        )

    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found inside: {folder}"
        )

    documents = []

    for pdf_path in pdf_files:
        print(f"Reading: {pdf_path.name}")

        try:
            with pymupdf.open(pdf_path) as pdf:
                total_pages = len(pdf)

                for page_index, page in enumerate(pdf):
                    text = page.get_text("text")

                    # Remove unnecessary spaces while preserving
                    # line breaks and paragraph structure.
                    cleaned_text = "\n".join(
                        line.strip()
                        for line in text.splitlines()
                        if line.strip()
                    )

                    if not cleaned_text:
                        print(
                            f"Warning: No extractable text on "
                            f"page {page_index + 1} of {pdf_path.name}"
                        )
                        continue

                    documents.append({
                        "page_content": cleaned_text,
                        "metadata": {
                            "source": pdf_path.name,
                            "page": page_index + 1,
                            "total_pages": total_pages
                        }
                    })

        except Exception as error:
            raise RuntimeError(
                f"Could not read {pdf_path.name}: {error}"
            ) from error

    return documents
