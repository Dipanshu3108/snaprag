"""File parsing and chunking with xberg."""

from __future__ import annotations

import asyncio
import re
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import config, embedding
from .errors import ParsingError

_TOKENIZER_NAME = "snaprag-bge-small-en-v1.5"
_HEADING_LINE = re.compile(r"#{1,6}\s")
_IMAGE_LINK = re.compile(r"!\[[^\]]*\]\([^)]*\)\s*")
_TABLE_SEPARATOR = re.compile(r"\|[\s:|-]+\|")

_register_lock = threading.Lock()
_registered = False


@dataclass(frozen=True)
class Chunk:
    text: str
    heading: str | None = None
    page: int | None = None  # the page the text starts on
    page_end: int | None = None  # the page it ends on


@dataclass(frozen=True)
class ParsedDocument:
    chunks: list[Chunk]
    warnings: tuple[str, ...] = ()


class _BundledTokenizer:
    """Lets xberg count tokens with the bundled tokenizer. By name alone, xberg would download one."""

    def name(self) -> str:
        return _TOKENIZER_NAME

    def version(self) -> str:
        return "1"

    def initialize(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def count_tokens(self, text: str) -> int:
        return embedding.count_tokens(text)


def _register_tokenizer() -> None:
    global _registered
    import xberg

    with _register_lock:
        if _registered:
            return
        try:
            xberg.register_tokenizer_backend(_BundledTokenizer())
        except RuntimeError as exc:
            if "already registered" not in str(exc):
                raise
        _registered = True


def _run(make_coroutine: Callable[[], Any]) -> Any:
    """Run a coroutine from sync code, including inside a running event loop such as Jupyter's."""

    async def main() -> Any:
        return await make_coroutine()

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(main())
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(main())).result()


def _extract(path: Path, ocr_images: bool) -> Any:
    import xberg

    _register_tokenizer()
    image_options: dict[str, Any] = {}
    if ocr_images:  # also read pictures inside documents. Scans and image files are read either way.
        image_options = {
            "ocr_embedded_images": True,
            "pdf_options": xberg.PdfConfig(ocr_inline_images=True),
            "images": xberg.ImageExtractionConfig(extract_images=True),
        }
    settings = xberg.ExtractionConfig(
        output_format="markdown",
        use_cache=False,
        **image_options,
        chunking=xberg.ChunkingConfig(
            chunker_type="markdown",
            max_characters=config.CHUNK_TOKENS,  # a token count, because of `sizing`
            overlap=config.CHUNK_OVERLAP,
            table_chunking="repeat_header",
            sizing=xberg.ChunkSizing.tokenizer(model=_TOKENIZER_NAME),
        ),
    )
    source = xberg.ExtractInput(kind="uri", uri=str(path))
    return _run(lambda: xberg.extract(source, settings))


def is_pdf(path: Path) -> bool:
    return path.suffix.lower() == ".pdf"


def parse(path: Path, ocr_images: bool = False) -> ParsedDocument:
    try:
        result = _extract(path, ocr_images)
    except Exception as exc:
        raise ParsingError(f"{type(exc).__name__}: {exc}") from exc

    if result.errors:
        raise ParsingError("; ".join(str(getattr(e, "message", e)) for e in result.errors))
    if not result.results:
        raise ParsingError("The parser returned no document.")
    return _to_parsed(result.results[0], has_pages=is_pdf(path), ocr_images=ocr_images)


def _to_parsed(document: Any, has_pages: bool, ocr_images: bool = False) -> ParsedDocument:
    warnings = document.processing_warnings or []
    messages = tuple(f"{w.source}: {w.message}" for w in warnings)
    # xberg reports a failed chunking step only as a warning, with no chunks and no exception.
    if any(w.source == "chunking" for w in warnings):
        raise ParsingError("Chunking failed. " + "; ".join(messages))
    if not (document.content or "").strip():
        detail = f" {'; '.join(messages)}" if messages else ""
        raise ParsingError(f"No text could be extracted.{detail}")

    chunks = []
    for raw in document.chunks or []:
        # Extracting images leaves links to them in the text, which are only noise in a search index.
        text = _IMAGE_LINK.sub("", raw.content) if ocr_images else raw.content
        if not text.strip():
            continue
        chunks.append(
            Chunk(
                text=text,
                heading=" > ".join(raw.metadata.heading_path) or None,
                # Other formats report a page number even though they have no real pages.
                page=raw.metadata.first_page if has_pages else None,
                page_end=raw.metadata.last_page if has_pages else None,
            )
        )
    if not chunks:
        raise ParsingError("Text was extracted but no chunks were produced.")
    return ParsedDocument(merge_heading_only(chunks), messages)


def _is_heading_only(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return bool(lines) and all(_HEADING_LINE.match(line) for line in lines)


def _join(headings: str, text: str) -> str:
    """Prefix text with headings, without repeating any that overlap already put there."""
    if text.lstrip().startswith(headings.strip()):
        return text
    return f"{headings.rstrip()}\n\n{text}"


def merge_heading_only(chunks: list[Chunk]) -> list[Chunk]:
    """Move chunks that hold nothing but headings into the text that follows them."""
    merged: list[Chunk] = []
    pending: list[Chunk] = []
    for chunk in chunks:
        if _is_heading_only(chunk.text):
            pending.append(chunk)
            continue
        if pending:
            headings = "\n\n".join(item.text.strip() for item in pending)
            chunk = replace(chunk, text=_join(headings, chunk.text), page=pending[0].page)
            pending = []
        merged.append(chunk)
    if pending:  # headings at the very end of the document
        tail = "\n\n".join(item.text.strip() for item in pending)
        if merged:
            merged[-1] = replace(
                merged[-1], text=f"{merged[-1].text.rstrip()}\n\n{tail}", page_end=pending[-1].page_end
            )
        else:
            merged.append(replace(pending[-1], text=tail, page=pending[0].page))
    return merged


def _table_header(text: str) -> str:
    lines = text.splitlines()
    if len(lines) > 2 and lines[0].startswith("|") and _TABLE_SEPARATOR.fullmatch(lines[1].strip()):
        return f"{lines[0]}\n{lines[1]}\n"
    return ""


def _split_once(text: str, fits: Callable[[str], bool]) -> int:
    """Length of the longest prefix that fits, cut at a line break or space where possible."""
    low, high = 1, len(text) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if fits(text[:middle]):
            low = middle
        else:
            high = middle - 1
    for separator in ("\n", " "):
        cut = text.rfind(separator, 0, low + 1)
        if cut > low // 2:
            return cut + 1
    return low


def fit_to_limit(chunk: Chunk, header: str) -> list[Chunk]:
    """Split a chunk until each piece, with its embedded prefix, fits the model's token limit."""

    def fits(text: str) -> bool:
        full = embedding.embedding_text(header, chunk.heading, text)
        return embedding.count_tokens(full) <= config.MAX_EMBED_TOKENS

    if fits(chunk.text):
        return [chunk]

    table_header = _table_header(chunk.text)
    if table_header and not fits(table_header + "x" * 8):
        table_header = ""  # the column names alone are too long to repeat
    pieces: list[Chunk] = []
    rest = chunk.text[len(table_header) :]
    while rest:
        if fits(table_header + rest):
            pieces.append(replace(chunk, text=table_header + rest))
            break
        cut = _split_once(rest, lambda part: fits(table_header + part))
        piece = rest[:cut].rstrip()
        if piece:
            pieces.append(replace(chunk, text=table_header + piece))
        rest = rest[cut:].lstrip("\n ")
    return pieces
