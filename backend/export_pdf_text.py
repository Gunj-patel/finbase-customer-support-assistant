
from pathlib import Path
import fitz

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "evaluation"
OUTPUT_FILE = OUTPUT_DIR / "pdf_reference.txt"

OUTPUT_DIR.mkdir(exist_ok=True)

pdf_files = sorted(DATA_DIR.glob("*.pdf"))

if not pdf_files:
    raise FileNotFoundError(
        f"No PDF files found in {DATA_DIR}"
    )

with open(OUTPUT_FILE, "w", encoding="utf-8") as output:
    for pdf_path in pdf_files:
        document = fitz.open(pdf_path)

        output.write("\n" + "=" * 80 + "\n")
        output.write(f"DOCUMENT: {pdf_path.name}\n")
        output.write("=" * 80 + "\n")

        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text")

            output.write(f"\n--- PAGE {page_number} ---\n")
            output.write(text)
            output.write("\n")

        document.close()

print(f"PDFs processed: {len(pdf_files)}")
print(f"Extracted text saved to: {OUTPUT_FILE}")
