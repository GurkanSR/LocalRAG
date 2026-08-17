"""
Document Ingestion and Paragraph-Aware Chunking Module.

Supports plain text and common office formats:
.md, .txt, .rst, .pdf, .docx, .pptx, .csv, .html, .htm
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, List, Set

from config import DOCUMENTS_DIR, DEFAULT_CHUNK_MAX_PARAGRAPHS

SUPPORTED_EXTENSIONS: Set[str] = {
    ".md",
    ".txt",
    ".rst",
    ".pdf",
    ".docx",
    ".pptx",
    ".csv",
    ".html",
    ".htm",
}


@dataclass(frozen=True)
class DocumentItem:
    """Represents a document loaded from disk or built-in repository."""

    source_path: str
    source_name: str
    title: str
    raw_text: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.raw_text.encode("utf-8")).hexdigest()


def normalize_text(text: str) -> str:
    """Cleans up whitespaces and uniformizes newlines."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return "\n".join(line.rstrip() for line in cleaned.strip().splitlines()).strip()


def extract_title_from_markdown(text: str, fallback_title: str) -> str:
    """Extracts first H1 title from Markdown."""
    for line in text.splitlines():
        candidate = line.strip()
        if candidate.startswith("# "):
            return candidate[2:].strip()
    return fallback_title


def split_into_chunks(text: str, max_paragraphs_per_chunk: int = DEFAULT_CHUNK_MAX_PARAGRAPHS) -> List[str]:
    """Splits document text into paragraph-aware chunks."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return [text] if text.strip() else []

    chunks: List[str] = []
    current_chunk: List[str] = []

    for paragraph in paragraphs:
        current_chunk.append(paragraph)
        if len(current_chunk) >= max_paragraphs_per_chunk:
            chunks.append("\n\n".join(current_chunk))
            current_chunk = []

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return chunks


def read_text_safe(file_path: Path) -> str:
    """Reads file safely trying utf-8, cp1254, and latin-1."""
    raw = file_path.read_bytes()
    for encoding in ("utf-8", "cp1254", "iso-8859-9", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._chunks: List[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1
        elif tag in {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"}:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag in {"p", "div", "li", "h1", "h2", "h3", "h4", "tr"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data.strip():
            self._chunks.append(data)

    def get_text(self) -> str:
        return "".join(self._chunks)


def extract_text_from_pdf(file_path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    pages: List[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(page_text.strip())
    return "\n\n".join(pages)


def extract_text_from_docx(file_path: Path) -> str:
    from docx import Document

    document = Document(str(file_path))
    parts: List[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in document.tables:
        rows: List[str] = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            parts.append("\n".join(rows))

    return "\n\n".join(parts)


def extract_text_from_pptx(file_path: Path) -> str:
    from pptx import Presentation

    presentation = Presentation(str(file_path))
    slides: List[str] = []

    for index, slide in enumerate(presentation.slides, start=1):
        texts: List[str] = []
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                shape_text = str(shape.text).strip()
                if shape_text:
                    texts.append(shape_text)
        if texts:
            slides.append(f"Slayt {index}\n" + "\n".join(texts))

    return "\n\n".join(slides)


def extract_text_from_csv(file_path: Path) -> str:
    raw = read_text_safe(file_path)
    sample = raw[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel

    reader = csv.reader(io.StringIO(raw), dialect)
    rows = list(reader)
    if not rows:
        return ""

    header = [h.strip() for h in rows[0]]
    lines: List[str] = []
    for row in rows[1:]:
        pairs = []
        for idx, value in enumerate(row):
            key = header[idx] if idx < len(header) and header[idx] else f"kolon_{idx + 1}"
            value = value.strip()
            if value:
                pairs.append(f"{key}: {value}")
        if pairs:
            lines.append(" | ".join(pairs))
    return "\n\n".join(lines)


def extract_text_from_html(file_path: Path) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(read_text_safe(file_path))
    return parser.get_text()


def extract_document_text(file_path: Path) -> str:
    """Routes a file to the correct extractor based on extension."""
    suffix = file_path.suffix.lower()

    if suffix in {".md", ".txt", ".rst"}:
        return read_text_safe(file_path)
    if suffix == ".pdf":
        return extract_text_from_pdf(file_path)
    if suffix == ".docx":
        return extract_text_from_docx(file_path)
    if suffix == ".pptx":
        return extract_text_from_pptx(file_path)
    if suffix == ".csv":
        return extract_text_from_csv(file_path)
    if suffix in {".html", ".htm"}:
        return extract_text_from_html(file_path)

    raise ValueError(f"Desteklenmeyen dosya formatı: {suffix}")


def builtin_demo_documents() -> List[DocumentItem]:
    """Standard demo documents for offline bootstrapping."""
    return [
        DocumentItem(
            source_path="builtin/rag-introduction.md",
            source_name="rag-introduction.md",
            title="RAG Nedir?",
            raw_text=normalize_text(
                """
# RAG Nedir?
RAG (Retrieval-Augmented Generation), LLM'in yalnızca statik ezberine dayanmayıp, 
harici ve dinamik bir bilgi tabanından en alakalı metin parçalarını çekerek yanıt üretmesini sağlayan mimaridir.
Bu yaklaşım, modelin uydurma (hallucination) yapmasını önler ve tamamen yerel belgelerle çalışmayı mümkün kılar.
"""
            ),
        ),
        DocumentItem(
            source_path="builtin/chunking.md",
            source_name="chunking.md",
            title="Chunking Mantığı",
            raw_text=normalize_text(
                """
# Chunking Mantığı
Chunking, uzun belgeleri anlam bütünlüğü bozulmadan küçük metin bloklarına ayırma işlemidir.
Çok küçük chunk'lar bağlamı koparırken, çok büyük chunk'lar embedding kalitesini ve semantik odaklanmayı düşürür.
Genellikle 1-3 paragraflık dengeli bloklar tercih edilir.
"""
            ),
        ),
        DocumentItem(
            source_path="builtin/in-process-edge.md",
            source_name="in-process-edge.md",
            title="In-Process Yerel Model Mimarisi",
            raw_text=normalize_text(
                """
# In-Process Yerel Model Mimarisi
In-process (gömülü) model mimarisi, LLM ve Embedding modellerinin harici bir HTTP servisi (Ollama, LM Studio vb.) 
olmadan doğrudan Python çalışma zamanında (Foundry Local, ONNX GenAI veya PyTorch) bellek ve GPU üzerinde çalıştırılmasıdır.
Bu yöntem sıfır ağ gecikmesi, tam veri gizliliği ve tek bir bağımsız Python paketi olarak dağıtılabilirlik avantajı sunar.
"""
            ),
        ),
        DocumentItem(
            source_path="builtin/sqlite.md",
            source_name="sqlite.md",
            title="SQLite Neden Kullanılır?",
            raw_text=normalize_text(
                """
# SQLite Neden Kullanılır?
SQLite, tek dosyalı ve sunucusuz bir veritabanıdır. Kurulumu yoktur, taşınması kolaydır ve prototipler için idealdir.
Bu projede hem metin parçalarını hem de binary embedding vektörlerini saklamak için kullanılır.
"""
            ),
        ),
    ]


def seed_demo_documents_to_disk(target_dir: Path = DOCUMENTS_DIR) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for doc in builtin_demo_documents():
        file_path = target_dir / doc.source_name
        if not file_path.exists():
            file_path.write_text(doc.raw_text + "\n", encoding="utf-8")


def load_documents_from_directory(target_dir: Path = DOCUMENTS_DIR) -> List[DocumentItem]:
    if not target_dir.exists():
        return []

    documents: List[DocumentItem] = []
    errors: List[str] = []

    for file_path in sorted(target_dir.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            raw_content = extract_document_text(file_path).strip()
        except Exception as exc:
            errors.append(f"{file_path.name}: {exc}")
            continue

        if not raw_content:
            continue

        fallback_title = file_path.stem.replace("-", " ").replace("_", " ").title()
        title = extract_title_from_markdown(raw_content, fallback_title)

        documents.append(
            DocumentItem(
                source_path=str(file_path.resolve()),
                source_name=file_path.name,
                title=title,
                raw_text=normalize_text(raw_content),
            )
        )

    if errors:
        # Keep ingestion resilient; print once for CLI/Streamlit visibility.
        print("Uyarı: bazı dosyalar okunamadı:")
        for item in errors:
            print(f"  - {item}")

    return documents


def get_all_documents(target_dir: Path = DOCUMENTS_DIR) -> List[DocumentItem]:
    docs = load_documents_from_directory(target_dir)
    if docs:
        return docs
    return builtin_demo_documents()


def supported_extensions_list() -> Iterable[str]:
    return sorted(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS)
