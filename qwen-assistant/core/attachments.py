"""Multimodal attachment processing: images (vision) + documents (PDF, TXT, MD, CSV, JSON, code)."""

from __future__ import annotations

import base64
import io
import os
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps
from pypdf import PdfReader

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".tsv",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".log",
    ".py",
    ".pyi",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".vue",
    ".html",
    ".css",
    ".scss",
    ".xml",
    ".sql",
    ".sh",
    ".bash",
    ".bat",
    ".ps1",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".cs",
    ".rb",
    ".php",
    ".swift",
}
PDF_EXTENSIONS = {".pdf"}

MAX_FILES = 6
MAX_IMAGES = 4
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_SIDE = 1024
MAX_DOC_CHARS_PER_FILE = 40000
MAX_TOTAL_DOC_CHARS = 80000


class AttachmentError(ValueError):
    """Raised when an uploaded attachment is unsupported or oversized."""


@dataclass
class PreparedAttachments:
    images_b64: list[str] = field(default_factory=list)
    image_names: list[str] = field(default_factory=list)
    document_blocks: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def document_context(self) -> str:
        if not self.document_blocks:
            return ""
        parts = []
        for name, text in self.document_blocks:
            parts.append(f"=== 附件檔案：{name} ===\n{text}\n=== 附件結束 ===")
        return "\n\n".join(parts)

    def summary(self) -> str:
        bits = []
        if self.image_names:
            bits.append(f"🖼️ 圖片 {len(self.image_names)} 張（{', '.join(self.image_names)}）")
        if self.document_blocks:
            bits.append(f"📄 文件 {len(self.document_blocks)} 份（{', '.join(n for n, _ in self.document_blocks)}）")
        return "｜".join(bits)


def _sniff_image_magic(head: bytes) -> bool:
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if head.startswith(b"\xff\xd8\xff"):
        return True
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return True
    if head.startswith((b"GIF87a", b"GIF89a", b"BM")):
        return True
    return False


def encode_image_jpeg_b64(path: str | Path, max_side: int = MAX_IMAGE_SIDE, quality: int = 85) -> str:
    """Load an image, normalize orientation & RGB, resize to fit `max_side`, return base64 JPEG."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        elif img.mode == "L":
            img = img.convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / float(longest)
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def extract_pdf_text(path: str | Path, max_chars: int = MAX_DOC_CHARS_PER_FILE) -> tuple[str, bool]:
    """Extract text from a PDF file up to `max_chars`. Returns `(text, truncated)`."""
    reader = PdfReader(str(path))
    chunks: list[str] = []
    total = 0
    truncated = False
    for idx, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        block = f"[第 {idx} 頁]\n{text}"
        if total + len(block) > max_chars:
            remaining = max(0, max_chars - total)
            if remaining > 60:
                chunks.append(block[:remaining] + "\n…（內容過長已截斷）")
            truncated = True
            break
        chunks.append(block)
        total += len(block) + 2
    if not chunks:
        return "（此 PDF 無法直接擷取文字，可能是掃描檔；建議轉成圖片附加以使用視覺 OCR）", False
    return "\n\n".join(chunks), truncated


def read_text_attachment(path: str | Path, max_chars: int = MAX_DOC_CHARS_PER_FILE) -> tuple[str, bool]:
    raw = Path(path).read_bytes()
    text = None
    for enc in ("utf-8", "utf-8-sig", "cp950", "big5", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("utf-8", errors="replace")
    if len(text) > max_chars:
        return text[:max_chars] + "\n…（內容過長已截斷）", True
    return text, False


def prepare_attachments(paths: list[str | Path] | None) -> PreparedAttachments:
    """Classify and encode mixed uploaded images & documents cleanly."""
    result = PreparedAttachments()
    if not paths:
        return result

    normalized = [Path(p) for p in paths if p]
    if len(normalized) > MAX_FILES:
        raise AttachmentError(f"一次最多附加 {MAX_FILES} 個檔案（目前選了 {len(normalized)} 個）。")

    total_doc_chars = 0
    for path in normalized:
        if not path.is_file():
            result.warnings.append(f"找不到檔案：{path.name}")
            continue
        size = os.path.getsize(path)
        if size > MAX_FILE_BYTES:
            raise AttachmentError(f"檔案 `{path.name}` 超過 {MAX_FILE_BYTES // (1024 * 1024)} MB 上限。")

        ext = path.suffix.lower()
        with open(path, "rb") as fh:
            head = fh.read(16)

        if ext in IMAGE_EXTENSIONS or _sniff_image_magic(head):
            if len(result.images_b64) >= MAX_IMAGES:
                result.warnings.append(f"圖片最多 {MAX_IMAGES} 張，已略過 `{path.name}`。")
                continue
            try:
                result.images_b64.append(encode_image_jpeg_b64(path))
                result.image_names.append(path.name)
            except Exception as exc:
                result.warnings.append(f"圖片 `{path.name}` 讀取失敗：{exc}")
            continue

        if ext in PDF_EXTENSIONS:
            budget = min(MAX_DOC_CHARS_PER_FILE, max(0, MAX_TOTAL_DOC_CHARS - total_doc_chars))
            if budget < 200:
                result.warnings.append(f"文件總字數已達上限，略過 `{path.name}`。")
                continue
            try:
                text, trunc = extract_pdf_text(path, max_chars=budget)
                result.document_blocks.append((path.name, text))
                total_doc_chars += len(text)
                if trunc:
                    result.warnings.append(f"`{path.name}` 內容較長，已擷取前段供分析。")
            except Exception as exc:
                result.warnings.append(f"PDF `{path.name}` 解析失敗：{exc}")
            continue

        if ext in TEXT_EXTENSIONS:
            budget = min(MAX_DOC_CHARS_PER_FILE, max(0, MAX_TOTAL_DOC_CHARS - total_doc_chars))
            if budget < 200:
                result.warnings.append(f"文件總字數已達上限，略過 `{path.name}`。")
                continue
            text, trunc = read_text_attachment(path, max_chars=budget)
            result.document_blocks.append((path.name, text))
            total_doc_chars += len(text)
            if trunc:
                result.warnings.append(f"`{path.name}` 內容較長，已擷取前段供分析。")
            continue

        result.warnings.append(f"不支援的檔案格式：`{path.name}`（支援圖片、PDF、TXT/MD/CSV/JSON/程式碼）")

    return result
