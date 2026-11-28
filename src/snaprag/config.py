"""Package defaults."""

DEFAULT_DB_DIR = ".snaprag"
DEFAULT_COLLECTION = "default"
DEFAULT_TOP_K = 20

SEARCH_MODES = ("hybrid", "vector")
DEFAULT_SEARCH_MODE = "hybrid"
# Hybrid search takes at least this many chunks from each search before combining them.
HYBRID_CANDIDATES = 20
# Reciprocal rank fusion: a chunk scores 1 / (RRF_K + rank) in each search that finds it.
RRF_K = 60

# Chunk sizes are measured in tokens of the bundled model.
CHUNK_TOKENS = 400
CHUNK_OVERLAP = 50

# The model reads 512 tokens, 2 of which are special tokens. Anything beyond is silently dropped.
MAX_EMBED_TOKENS = 510
MAX_METADATA_TOKENS = 200
MAX_HEADING_TOKENS = 60

# Bump when a change here should make previously indexed files be indexed again.
INDEX_VERSION = 1
