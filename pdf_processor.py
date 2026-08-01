import os
import pdfplumber
from docx import Document


def extract_text_from_pdf(filepath):
    """Extract all text from a PDF file, page by page."""
    text = ""
    with pdfplumber.open(filepath) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def extract_text_from_docx(filepath):
    """Extract all text from a Word document."""
    doc = Document(filepath)
    return "\n".join(para.text for para in doc.paragraphs)


def extract_text_from_txt(filepath):
    """Extract text from a plain text file."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text(filepath):
    """Dispatches to the right extractor based on file extension."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(filepath)
    elif ext == ".docx":
        return extract_text_from_docx(filepath)
    elif ext == ".txt":
        return extract_text_from_txt(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def chunk_text(text, chunk_size=500, overlap=50):
    """
    Splits text into overlapping word chunks.
    Overlap helps preserve context across chunk boundaries so an answer
    that spans two chunks isn't lost.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks
