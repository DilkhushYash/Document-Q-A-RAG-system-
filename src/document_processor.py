from pathlib import Path
import json
import re

import pymupdf  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Locate the project directory automatically
BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENTS_DIR = BASE_DIR / "data" / "documents"
RESULTS_DIR = BASE_DIR / "results"
CHUNKS_OUTPUT_PATH = RESULTS_DIR / "chunks_preview.jsonl"

# Chunking configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def normalize_text(text: str) -> str:
    """Fix line-wrapped / word-per-line PDF extraction while preserving paragraphs."""
    # Rejoin hyphenated words broken across lines (e.g., "recog-\nnition" -> "recognition")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    # Collapse excess blank lines into paragraph breaks
    paragraphs = re.split(r"\n\s*\n+", text)
    cleaned_paragraphs = []
    for para in paragraphs:
        joined = re.sub(r"\s*\n\s*", " ", para)
        joined = re.sub(r"[ \t]{2,}", " ", joined).strip()
        if joined:
            cleaned_paragraphs.append(joined)
    return "\n\n".join(cleaned_paragraphs)


def extract_document_bytes(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract normalized text sections with source/page metadata from PDF or TXT bytes."""
    suffix = Path(filename).suffix.lower()
    documents = []

    if suffix == ".pdf":
        with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf:
            for page_number, page in enumerate(pdf, start=1):
                blocks = page.get_text("blocks", sort=True)
                block_texts = []
                for block in blocks:
                    # block[6] == 0 indicates a text block (skip images)
                    if len(block) >= 7 and block[6] == 0:
                        cleaned = normalize_text(block[4])
                        if cleaned:
                            block_texts.append(cleaned)

                text = "\n\n".join(block_texts).strip()
                if not text:
                    text = normalize_text(page.get_text("text"))

                if text:
                    documents.append({
                        "text": text,
                        "source": filename,
                        "page": page_number,
                    })

    elif suffix == ".txt":
        raw_text = file_bytes.decode("utf-8-sig", errors="replace").strip()
        text = normalize_text(raw_text)
        if text:
            documents.append({
                "text": text,
                "source": filename,
                "page": None,
            })

    return documents


def load_documents() -> list[dict]:
    """Read PDF and TXT files from data/documents/ and preserve source metadata."""
    documents = []

    for file_path in sorted(DOCUMENTS_DIR.iterdir()):
        if not file_path.is_file():
            continue

        suffix = file_path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            print(f"Skipped unsupported file: {file_path.name}")
            continue

        extracted = extract_document_bytes(file_path.read_bytes(), file_path.name)
        documents.extend(extracted)
        print(f"Processed {suffix.lstrip('.').upper()}: {file_path.name}")

    return documents


def save_chunks(chunks: list[dict], output_path: Path | None = None) -> Path:
    """Persist generated chunks as JSONL in results/."""
    target = output_path or CHUNKS_OUTPUT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as output_file:
        for chunk in chunks:
            output_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return target


def load_uploaded_documents(
    uploaded_files,
    save_to_disk: bool = True,
) -> tuple[list[dict], list[str], list[str]]:
    """Extract text sections from multiple Streamlit UploadedFile objects.

    Optionally saves each valid file to data/documents/.
    Returns (documents, processed_filenames, skipped_filenames).
    """
    documents = []
    processed = []
    skipped = []

    if save_to_disk:
        DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    for uploaded_file in uploaded_files:
        filename = Path(uploaded_file.name).name
        suffix = Path(filename).suffix.lower()

        if suffix not in SUPPORTED_EXTENSIONS:
            skipped.append(filename)
            continue

        file_bytes = uploaded_file.getvalue()
        extracted = extract_document_bytes(file_bytes, filename)
        if not extracted:
            skipped.append(filename)
            continue

        if save_to_disk:
            (DOCUMENTS_DIR / filename).write_bytes(file_bytes)

        documents.extend(extracted)
        processed.append(filename)

    return documents, processed, skipped


def create_chunks(documents: list[dict]) -> list[dict]:
    """Split extracted text into smaller, overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []

    for document in documents:
        split_texts = splitter.split_text(document["text"])

        for chunk_text in split_texts:
            chunks.append({
                "text": chunk_text,
                "source": document["source"],
                "page": document["page"],
                "chunk_id": len(chunks),
            })

    return chunks


def main():
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    documents = load_documents()

    if not documents:
        print(
            "\nNo readable text found. Add a non-empty PDF "
            "or TXT file to data/documents/."
        )
        return

    chunks = create_chunks(documents)
    output_path = save_chunks(chunks)

    print("\n--- Processing Summary ---")
    print(f"Text sections extracted: {len(documents)}")
    print(f"Total chunks created: {len(chunks)}")
    print(f"Chunk size: {CHUNK_SIZE} characters")
    print(f"Chunk overlap: {CHUNK_OVERLAP} characters")
    print(f"Saved output: {output_path}")

    print("\n--- First Three Chunks ---")
    for chunk in chunks[:3]:
        print(f"\nChunk ID: {chunk['chunk_id']}")
        print(f"Source: {chunk['source']}")
        print(f"Page: {chunk['page']}")
        print(f"Text: {chunk['text']}")


if __name__ == "__main__":
    main()
