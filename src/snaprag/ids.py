"""File IDs, content hashes and chunk IDs."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import unicodedata
from pathlib import Path
from typing import Any

_MAX_WORD = 40


def generate_file_id(path: Path) -> str:
    """First word of the file name in lowercase, an underscore and 12 random digits."""
    ascii_name = unicodedata.normalize("NFKD", path.stem).encode("ascii", "ignore").decode()
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", ascii_name)  # AnnualReport -> Annual Report
    words = re.findall(r"[A-Za-z0-9]+", spaced)
    word = words[0].lower()[:_MAX_WORD] if words else "file"
    return f"{word}_{secrets.randbelow(10**12):012d}"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(content_hash: str, metadata: dict[str, Any], settings: dict[str, Any]) -> str:
    """Changes when the file content, the user metadata or the index settings change."""
    payload = json.dumps([content_hash, metadata, settings], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def chunk_id(file_id: str, file_fingerprint: str, index: int) -> str:
    owner = hashlib.sha256(file_id.encode("utf-8")).hexdigest()[:24]
    return f"{owner}-{file_fingerprint[:24]}-{index}"
