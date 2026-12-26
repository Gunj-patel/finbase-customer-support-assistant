
import pymupdf
import pytest

from app.services.document_loader import load_documents


def create_test_pdf(path, pages):
    """Create a small temporary PDF for testing."""
    pdf = pymupdf.open()

    for text in pages:
        page = pdf.new_page()
        page.insert_text((72, 72), text)

    pdf.save(path)
    pdf.close()


def test_load_documents_extracts_pdf_text(tmp_path):
    pdf_path = tmp_path / "sample.pdf"

    create_test_pdf(
        pdf_path,
        ["FinBase fixed deposit information."]
    )

    documents = load_documents(str(tmp_path))

    assert len(documents) == 1
    assert "FinBase fixed deposit information" in documents[0]["page_content"]


def test_load_documents_preserves_metadata(tmp_path):
    pdf_path = tmp_path / "sample.pdf"

    create_test_pdf(
        pdf_path,
        ["Customer banking information."]
    )

    documents = load_documents(str(tmp_path))

    metadata = documents[0]["metadata"]

    assert metadata["source"] == "sample.pdf"
    assert metadata["page"] == 1
    assert metadata["total_pages"] == 1


def test_load_documents_extracts_multiple_pages(tmp_path):
    pdf_path = tmp_path / "sample.pdf"

    create_test_pdf(
        pdf_path,
        [
            "First page information.",
            "Second page information."
        ]
    )

    documents = load_documents(str(tmp_path))

    assert len(documents) == 2
    assert documents[0]["metadata"]["page"] == 1
    assert documents[1]["metadata"]["page"] == 2


def test_load_documents_raises_for_missing_directory(tmp_path):
    missing_dir = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        load_documents(str(missing_dir))


def test_load_documents_raises_when_no_pdfs_exist(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(str(tmp_path))
