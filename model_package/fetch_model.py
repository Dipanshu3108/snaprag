"""Download the pinned model files and verify their checksums. Maintainer tool, not used at runtime."""

import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "Qdrant/bge-small-en-v1.5-onnx-Q"
REVISION = "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
SHA256 = {
    "config.json": "13582bcf2effc85b7bf3d3f5532e686bc1c9ce86bb009d10f0ec33cbe92299dd",
    "model_optimized.onnx": "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431",
    "special_tokens_map.json": "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a",
    "tokenizer_config.json": "0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}
TARGET = Path(__file__).parent / "src" / "snaprag_model" / "files"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, expected in SHA256.items():
        path = TARGET / name
        if path.is_file() and _digest(path) == expected:
            print(f"ok          {name}")
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        partial = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, partial)
        if _digest(partial) != expected:
            partial.unlink()
            print(f"BAD HASH    {name}")
            failed = True
            continue
        partial.replace(path)
        print(f"downloaded  {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
