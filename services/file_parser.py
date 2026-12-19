from pathlib import Path
import docx
import pdfplumber


def extract_text_from_pdf(file_path: str) -> str:
    text_parts = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts).strip()


def extract_text_from_docx(file_path: str) -> str:
    doc = docx.Document(file_path)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs).strip()


def extract_resume_text(file_path: str) -> str:
    path = Path(file_path)
    suffix = path.suffix.lower()

    if not path.exists():
        raise FileNotFoundError(f"File nahi mili: {file_path}")
    if suffix == ".pdf":
        return extract_text_from_pdf(str(path))
    if suffix == ".docx":
        return extract_text_from_docx(str(path))
    if suffix == ".txt":
        return path.read_text(encoding="utf-8").strip()

    raise ValueError(f"Unsupported file format: {suffix}")


if __name__ == "__main__":
    print("file_parser.py ready.")