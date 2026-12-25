
from pathlib import Path
from app.services.document_loader import load_documents


# Locate the data folder relative to this file.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

documents = load_documents(str(DATA_DIR))

print("\n========== PDF INGESTION RESULTS ==========")

print(f"Total pages extracted: {len(documents)}")

sources = set()

for document in documents:
    sources.add(document["metadata"]["source"])

print(f"Total PDF files processed: {len(sources)}")

print("\nPDF files:")
for source in sorted(sources):
    print(f"- {source}")

print("\n========== FIRST PAGE PREVIEW ==========")

if documents:
    first_document = documents[0]

    print("Source:", first_document["metadata"]["source"])
    print("Page:", first_document["metadata"]["page"])
    print("Extracted text:")
    print(first_document["page_content"][:1000])
