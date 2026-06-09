from pathlib import Path
from pypdf import PdfReader
from docx import Document


def load_txt(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    text = text.strip()

    if not text:
        raise ValueError("File is empty")

    return text


def load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            pages.append(page_text)

    text = "\n\n".join(pages).strip()

    if not text:
        raise ValueError("PDF has no extractable text")

    return text


def load_docx(path: Path) -> str:
    document = Document(str(path))
    paragraphs = []

    for paragraph in document.paragraphs:
        paragraph_text = paragraph.text.strip()
        if paragraph_text:
            paragraphs.append(paragraph_text)

    text = "\n\n".join(paragraphs).strip()

    if not text:
        raise ValueError("DOCX document is empty")

    return text


def load_document(path: str | Path) -> str:
    path = Path(path)

    if path.suffix.lower() == ".txt":
        return load_txt(path)

    if path.suffix.lower() == ".pdf":
        return load_pdf(path)

    if path.suffix.lower() == ".docx":
        return load_docx(path)

    raise ValueError("Unsupported file type")