"""Index a file or folder, then search it.

    python quickstart.py <file-or-folder> "<question>"
"""

import sys
from pathlib import Path

from snaprag import index, retrieve

target, question = Path(sys.argv[1]), sys.argv[2]

result = index(folder_path=target) if target.is_dir() else index(target)
print(f"indexed {len(result.indexed)}, skipped {len(result.skipped)}, failed {len(result.failed)}")
for failure in result.failed:
    print(f"  failed: {failure.path}: {failure.error}")

for number, hit in enumerate(retrieve(question, top_k=3) if result.file_ids else [], 1):
    pages = ""
    if hit.page is not None:
        pages = f"p.{hit.page}" if hit.page_end in (None, hit.page) else f"pp.{hit.page}-{hit.page_end}"
    print(f"\n{number}. [similarity {hit.similarity:.3f}] {hit.file_name} {pages} ({hit.file_id}) {hit.heading or ''}")
    print(hit.text[:300])
