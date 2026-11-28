"""Location and facts about the bundled embedding model."""

from pathlib import Path

MODEL_NAME = "BAAI/bge-small-en-v1.5"
SOURCE_REPO = "Qdrant/bge-small-en-v1.5-onnx-Q"
REVISION = "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
DIMENSION = 384
MAX_TOKENS = 512  # includes the two special tokens
MODEL_DIR = Path(__file__).resolve().parent / "files"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
