"""Validation of user input and the filters sent to the database."""

from __future__ import annotations

import ipaddress
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

from .errors import InvalidArgumentError, MetadataError

# Keys the package writes on every chunk. Users cannot set them in metadata.
RESERVED_KEYS = frozenset(
    {"file_id", "file_name", "source_path", "chunk_index", "chunk_count", "fingerprint", "heading", "page", "page_end"}
)

_SCALARS = (str, int, float, bool)
_INT_MIN, _INT_MAX = -(2**63), 2**63 - 1
_COLLECTION_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]")


def user_metadata(record: Mapping[str, Any]) -> dict[str, Any]:
    """The user's own metadata in a stored chunk record."""
    return {key: value for key, value in record.items() if key not in RESERVED_KEYS}


def metadata_text(metadata: Mapping[str, Any]) -> str:
    """User metadata as lines of text, which is how it is searched."""
    lines = []
    for key in sorted(metadata):
        value = metadata[key]
        shown = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
        lines.append(f"{key}: {shown}")
    return "\n".join(lines)


def _check_scalar(key: str, value: Any) -> None:
    if type(value) not in _SCALARS:
        raise MetadataError(
            f"metadata[{key!r}] has unsupported type {type(value).__name__}. "
            "Use str, int, float, bool, or a non-empty list of one of these types."
        )
    # The database silently turns oversized integers into floats.
    if type(value) is int and not _INT_MIN <= value <= _INT_MAX:
        raise MetadataError(f"metadata[{key!r}] is outside the 64-bit integer range. Store it as a string.")
    if type(value) is float and not math.isfinite(value):
        raise MetadataError(f"metadata[{key!r}] must be a finite number.")


def validate_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise MetadataError("metadata must be a dictionary.")
    clean: dict[str, Any] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or not key.strip():
            raise MetadataError("metadata keys must be non-empty strings.")
        if key in RESERVED_KEYS or key.startswith(("$", "#", "chroma:")):
            raise MetadataError(f"metadata key {key!r} is reserved.")
        if isinstance(value, list):
            if not value:
                raise MetadataError(f"metadata[{key!r}] is an empty list. Remove the key instead.")
            for item in value:
                _check_scalar(key, item)
            if len({type(item) for item in value}) > 1:
                raise MetadataError(f"metadata[{key!r}] mixes types. All list items must have the same type.")
            clean[key] = list(value)
        else:
            _check_scalar(key, value)
            clean[key] = value
    return clean


def validate_collection_name(name: str) -> str:
    valid = isinstance(name, str) and _COLLECTION_NAME.fullmatch(name) and ".." not in name
    if valid:
        try:
            ipaddress.IPv4Address(name)
            valid = False
        except ValueError:
            pass
    if not valid:
        raise InvalidArgumentError(
            f"Invalid collection name {name!r}. Use 3 to 512 characters from a-z, A-Z, 0-9, '.', '_' and '-', "
            "starting and ending with a letter or digit, without '..', and not an IP address."
        )
    return name


def validate_file_id(file_id: str) -> str:
    if not isinstance(file_id, str) or not file_id.strip() or len(file_id) > 256 or not file_id.isprintable():
        raise InvalidArgumentError("file_id must be a non-empty printable string of at most 256 characters.")
    return file_id


def normalize_file_ids(file_id: str | Iterable[str] | None) -> list[str] | None:
    """None means every file. An empty list is rejected so it can never widen a search."""
    if file_id is None:
        return None
    if isinstance(file_id, str):
        return [validate_file_id(file_id)]
    ids = [validate_file_id(item) for item in file_id]
    if not ids:
        raise InvalidArgumentError("file_id is an empty list. Pass None to search every file.")
    return list(dict.fromkeys(ids))


def build_where(file_ids: list[str] | None, metadata_filter: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Combine file IDs and a user filter. All conditions must match.

    In a user filter, a plain value means equality, a list means "any of these",
    and a dictionary is passed through as an operator, for example {"$gte": 2024}.
    """
    clauses: list[dict[str, Any]] = []
    if file_ids is not None:
        clauses.append({"file_id": {"$in": file_ids}})
    if metadata_filter is not None:
        if not isinstance(metadata_filter, Mapping):
            raise MetadataError("metadata_filter must be a dictionary.")
        for key, value in metadata_filter.items():
            if not isinstance(key, str) or not key or key.startswith("$"):
                raise MetadataError("metadata_filter keys must be metadata field names.")
            if isinstance(value, list):
                if not value:
                    raise MetadataError(f"metadata_filter[{key!r}] is an empty list.")
                clauses.append({key: {"$in": value}})
            else:
                clauses.append({key: value})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}
