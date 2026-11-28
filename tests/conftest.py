"""Every test runs with downloads blocked and an empty model cache, so offline use stays proven."""

import os
import socket
import tempfile

# Set before xberg or huggingface_hub are imported. xberg is native code, so a dead proxy blocks it.
_empty_cache = tempfile.mkdtemp(prefix="snaprag-test-hf-")
os.environ["HF_HOME"] = _empty_cache
os.environ["HF_ENDPOINT"] = "http://127.0.0.1:9"
for _name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
    os.environ[_name] = "http://127.0.0.1:9"
os.environ.pop("NO_PROXY", None)

import pytest

from snaprag import SnapRAG


def _blocked(*args, **kwargs):
    raise OSError("network is blocked during tests")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


@pytest.fixture
def rag(tmp_path):
    return SnapRAG(tmp_path / "db")


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    return folder


def filler(topic: str, sentences: int = 60) -> str:
    return " ".join(f"{topic} rule number {i} is reviewed by a manager every month." for i in range(sentences))


def make_pdf(pages: list[str]) -> bytes:
    """A minimal text PDF with one line of text per page."""
    count = len(pages)
    font = 3 + 2 * count
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(count))
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", f"<< /Type /Pages /Kids [{kids}] /Count {count} >>"]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 60 700 Td ({text}) Tj ET"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * i} 0 R "
            f"/Resources << /Font << /F1 {font} 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    return out
