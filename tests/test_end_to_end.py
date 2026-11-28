import asyncio
import re
import subprocess
import sys

import pytest
from conftest import filler, make_pdf

import snaprag
from snaprag import (
    CollectionMismatchError,
    CollectionNotFoundError,
    DatabaseNotFoundError,
    InvalidArgumentError,
    MetadataError,
    SnapRAG,
    config,
    embedding,
    parsing,
    store,
)


def write(folder, name, text):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def handbook(folder, name="handbook.md", leave="Leave"):
    return write(
        folder,
        name,
        f"# Handbook\n\n## {leave} Policy\n\n{filler(leave)}\n\n## Expenses\n\n{filler('Expense')}\n",
    )


def stored(rag, file_id, collection="default"):
    """(id, metadata) for every stored chunk of a file."""
    return rag._store.collection(collection).find({"file_id": file_id})


# --- quick start ---------------------------------------------------------------------------------


def test_file_path_is_enough(tmp_path, docs, monkeypatch):
    path = handbook(docs)
    monkeypatch.chdir(tmp_path)

    result = snaprag.index(str(path))

    assert result.ok
    [item] = result.indexed
    assert re.fullmatch(r"handbook_\d{12}", item.file_id)
    assert result.file_ids == [item.file_id]
    assert (tmp_path / ".snaprag" / ".gitignore").read_text() == "*\n"

    hits = snaprag.retrieve("Who reviews the leave rules?")
    assert hits
    assert hits[0].file_id == item.file_id
    assert hits[0].file_name == "handbook.md"
    assert hits[0].metadata == {}
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert -1.0 <= hits[0].score <= 1.0001


def test_search_ranks_the_relevant_file_first(rag, docs):
    write(docs, "cooking.txt", "Simmer the tomato sauce slowly and add fresh basil before serving the pasta.")
    write(docs, "network.txt", "Restart the router when the office wireless network drops the connection.")
    rag.index(folder_path=docs)
    assert rag.retrieve("my wifi keeps disconnecting")[0].file_name == "network.txt"
    assert rag.retrieve("how do I make dinner")[0].file_name == "cooking.txt"


def test_headings_are_stored_and_no_chunk_is_only_a_heading(rag, docs):
    rag.index(handbook(docs))
    hits = rag.retrieve("expenses", top_k=100)
    assert any(h.heading == "Handbook > Expenses" for h in hits)
    assert not any(parsing._is_heading_only(h.text) for h in hits)


def test_pdf_has_page_numbers(rag, docs):
    path = docs / "report.pdf"
    path.write_bytes(make_pdf(["Vacation days carry over to next year", "Servers are patched every Tuesday"]))
    assert rag.index(path).ok
    assert rag.retrieve("when are servers patched", top_k=1)[0].page in (1, 2)
    assert all(h.page is not None for h in rag.retrieve("anything"))


def test_top_k(rag, docs):
    rag.index(handbook(docs))
    assert len(rag.retrieve("leave", top_k=2)) == 2


def test_works_inside_a_running_event_loop(rag, docs):
    path = handbook(docs)

    async def main():
        return rag.index(path), rag.retrieve("leave")

    result, hits = asyncio.run(main())
    assert result.ok and hits


# --- re-indexing ---------------------------------------------------------------------------------


def test_unchanged_file_is_skipped(rag, docs):
    path = handbook(docs)
    first = rag.index(path)
    before = stored(rag, first.file_ids[0])

    second = rag.index(path)

    assert not second.indexed
    assert [s.reason for s in second.skipped] == ["unchanged"]
    assert second.file_ids == first.file_ids
    assert stored(rag, first.file_ids[0]) == before


def test_changed_file_keeps_its_id_and_leaves_no_old_chunks(rag, docs):
    path = handbook(docs)
    file_id = rag.index(path).file_ids[0]
    write(docs, "handbook.md", "# Handbook\n\nOnly one short paragraph about parking remains.")

    result = rag.index(path)

    assert result.file_ids == [file_id]
    assert result.indexed[0].replaced
    assert len(stored(rag, file_id)) == result.indexed[0].chunks == 1
    assert "parking" in rag.retrieve("leave", top_k=50)[0].text


def test_changed_metadata_is_not_skipped(rag, docs):
    path = handbook(docs)
    file_id = rag.index(path, metadata={"team": "hr", "old": True}).file_ids[0]

    result = rag.index(path, metadata={"team": "finance"})

    assert result.indexed[0].replaced and result.file_ids == [file_id]
    assert {tuple(sorted(h.metadata.items())) for h in rag.retrieve("leave", top_k=100)} == {(("team", "finance"),)}


def test_new_file_id_for_a_known_file_replaces_the_old_one(rag, docs):
    path = handbook(docs)
    old = rag.index(path).file_ids[0]
    rag.index(path, file_id="handbook-v2")
    assert [f.file_id for f in rag.list_files()] == ["handbook-v2"]
    assert not stored(rag, old)


def test_file_id_of_another_file_is_refused(rag, docs):
    rag.index(handbook(docs, "a.md"), file_id="shared")
    before = stored(rag, "shared")

    result = rag.index(handbook(docs, "b.md", leave="Parking"), file_id="shared")

    assert "already belongs to" in result.failed[0].error
    assert stored(rag, "shared") == before


def test_incomplete_copy_is_repaired(rag, docs):
    path = handbook(docs)
    first = rag.index(path)
    file_id, total = first.file_ids[0], first.indexed[0].chunks
    assert total > 1
    rag._store.collection("default").delete([stored(rag, file_id)[0][0]])

    result = rag.index(path)

    assert result.indexed and len(stored(rag, file_id)) == total


# --- old data survives failures ------------------------------------------------------------------


def test_silent_chunking_failure_keeps_old_chunks(rag, docs, monkeypatch):
    path = handbook(docs)
    file_id = rag.index(path).file_ids[0]
    before = stored(rag, file_id)
    handbook(docs, leave="Parking")
    # A real xberg failure: an unknown tokenizer cannot be downloaded, and xberg only warns.
    monkeypatch.setattr(parsing, "_TOKENIZER_NAME", "snaprag-tests/no-such-tokenizer")

    result = rag.index(path)

    assert "Chunking failed" in result.failed[0].error
    assert stored(rag, file_id) == before


@pytest.mark.parametrize("content", [b"", b"   \n\n  "])
def test_emptied_file_keeps_old_chunks(rag, docs, content):
    path = handbook(docs)
    file_id = rag.index(path).file_ids[0]
    before = stored(rag, file_id)
    path.write_bytes(content)

    result = rag.index(path)

    assert result.failed and not result.indexed
    assert stored(rag, file_id) == before


def test_failed_write_keeps_old_chunks_and_removes_partial_ones(rag, docs, monkeypatch):
    path = handbook(docs)
    file_id = rag.index(path).file_ids[0]
    before = stored(rag, file_id)
    handbook(docs, leave="Parking")
    original = store.Collection.upsert

    def fail_halfway(self, ids, embeddings, documents, metadatas):
        original(self, ids[:2], embeddings[:2], documents[:2], metadatas[:2])
        raise RuntimeError("disk full")

    monkeypatch.setattr(store.Collection, "upsert", fail_halfway)

    result = rag.index(path)

    assert "disk full" in result.failed[0].error
    assert stored(rag, file_id) == before


def test_writes_larger_than_one_batch(rag, docs, monkeypatch):
    original = store.Collection.__init__
    monkeypatch.setattr(store.Collection, "__init__", lambda self, raw, size, keywords: original(self, raw, 2, keywords))
    path = handbook(docs)
    result = rag.index(path)
    assert result.indexed[0].chunks > 2
    assert len(stored(rag, result.file_ids[0])) == result.indexed[0].chunks
    assert rag.delete(result.file_ids[0]) == result.indexed[0].chunks


def test_nothing_embedded_exceeds_the_model_limit(rag, docs, monkeypatch):
    header = "| " + " | ".join(f"column number {i}" for i in range(12)) + " |"
    table = "\n".join(["# Budget", "", header, "|" + " --- |" * 12]
                      + ["| " + " | ".join(f"value {r} {c}" for c in range(12)) + " |" for r in range(60)])
    write(docs, "wide.md", table)
    handbook(docs)
    seen = []
    original = embedding.embed_documents
    monkeypatch.setattr(embedding, "embed_documents", lambda texts: seen.extend(texts) or original(texts))

    assert rag.index(folder_path=docs, metadata={"notes": "quarterly planning " * 80}).ok

    assert seen
    assert max(embedding.count_tokens(text) for text in seen) <= config.MAX_EMBED_TOKENS


# --- folders -------------------------------------------------------------------------------------


def test_folder_reports_each_file_and_survives_bad_ones(rag, docs):
    handbook(docs)
    write(docs, "nested/notes.txt", filler("Security", 10))
    (docs / "corrupt.pdf").write_bytes(b"%PDF-1.7\n not really a pdf")
    write(docs, "empty.txt", "")
    write(docs, ".hidden.txt", "hidden")
    write(docs, ".git/config.txt", "hidden")
    write(docs, "~$handbook.docx", "office lock file")

    result = rag.index(folder_path=docs, metadata={"source": "wiki"})

    assert sorted(f.path.rsplit("docs", 1)[1].replace("\\", "/") for f in result.indexed) == [
        "/handbook.md",
        "/nested/notes.txt",
    ]
    assert sorted(f.path.rsplit("docs", 1)[1][1:] for f in result.failed) == ["corrupt.pdf", "empty.txt"]
    assert not result.ok
    assert {f.metadata["source"] for f in rag.list_files()} == {"wiki"}


def test_folder_can_be_non_recursive(rag, docs):
    handbook(docs)
    write(docs, "nested/notes.txt", filler("Security", 10))
    assert len(rag.index(folder_path=docs, recursive=False).indexed) == 1


def test_database_inside_the_folder_is_not_indexed(docs):
    handbook(docs)
    rag = SnapRAG(docs / "database")
    assert len(rag.index(folder_path=docs).indexed) == 1
    assert len(rag.index(folder_path=docs).skipped) == 1


# --- filtering and management --------------------------------------------------------------------


def test_filters(rag, docs):
    a = rag.index(handbook(docs, "a.md"), metadata={"team": "hr", "year": 2024}).file_ids[0]
    b = rag.index(handbook(docs, "b.md"), metadata={"team": "it", "year": 2025}).file_ids[0]
    c = rag.index(handbook(docs, "c.md"), metadata={"team": "it", "year": 2023}).file_ids[0]

    def found(**kwargs):
        return {h.file_id for h in rag.retrieve("leave", top_k=100, **kwargs)}

    assert found() == {a, b, c}
    assert found(file_id=a) == {a}
    assert found(file_id=[a, b]) == {a, b}
    assert found(metadata_filter={"team": "it"}) == {b, c}
    assert found(metadata_filter={"year": [2023, 2024]}) == {a, c}
    assert found(metadata_filter={"year": {"$gte": 2024}}) == {a, b}
    assert found(file_id=[a, b], metadata_filter={"team": "it"}) == {b}
    assert found(file_id="unknown") == set()


def test_list_and_delete(rag, docs):
    a = rag.index(handbook(docs, "a.md")).file_ids[0]
    b = rag.index(handbook(docs, "b.md")).file_ids[0]
    files = rag.list_files()
    assert [(f.file_id, f.file_name) for f in files] == [(a, "a.md"), (b, "b.md")]

    assert rag.delete(a) == files[0].chunks
    assert rag.delete(a) == 0
    assert [f.file_id for f in rag.list_files()] == [b]


def test_collections_are_separate(rag, docs):
    path = handbook(docs)
    one = rag.index(path, collection_name="first").file_ids[0]
    two = rag.index(path, collection_name="second").file_ids[0]
    assert one != two
    assert {h.file_id for h in rag.retrieve("leave", collection_name="first")} == {one}


def test_collection_built_with_other_settings_is_refused(rag, docs, monkeypatch):
    path = handbook(docs)
    rag.index(path)
    monkeypatch.setattr(config, "CHUNK_TOKENS", 300)
    for action in (lambda: rag.index(path), lambda: rag.retrieve("leave")):
        with pytest.raises(CollectionMismatchError):
            action()


# --- arguments and side effects ------------------------------------------------------------------


def test_bad_arguments_raise_before_anything_is_created(rag, docs):
    path = handbook(docs)
    cases = [
        (InvalidArgumentError, lambda: rag.index()),
        (InvalidArgumentError, lambda: rag.index(path, folder_path=docs)),
        (InvalidArgumentError, lambda: rag.index(folder_path=docs, file_id="x")),
        (InvalidArgumentError, lambda: rag.index(path, file_id=" ")),
        (InvalidArgumentError, lambda: rag.index(path, collection_name="a b")),
        (MetadataError, lambda: rag.index(path, metadata={"x": None})),
        (MetadataError, lambda: rag.index(path, metadata={"x": "word " * 300})),
        (FileNotFoundError, lambda: rag.index(docs / "missing.pdf")),
        (NotADirectoryError, lambda: rag.index(folder_path=path)),
        (InvalidArgumentError, lambda: rag.retrieve("  ")),
        (InvalidArgumentError, lambda: rag.retrieve("q", top_k=0)),
        (InvalidArgumentError, lambda: rag.retrieve("q", file_id=[])),
    ]
    for error, action in cases:
        with pytest.raises(error):
            action()
    assert not rag.db_path.exists()


def test_reading_a_missing_database_creates_nothing(rag):
    for action in (lambda: rag.retrieve("q"), lambda: rag.list_files(), lambda: rag.delete("x")):
        with pytest.raises(DatabaseNotFoundError, match=re.escape(str(rag.db_path))):
            action()
    assert not rag.db_path.exists()


def test_missing_collection(rag, docs):
    rag.index(handbook(docs))
    with pytest.raises(CollectionNotFoundError):
        rag.retrieve("q", collection_name="other")


def test_existing_folder_does_not_get_a_gitignore(tmp_path, docs):
    target = tmp_path / "project"
    write(target, "keep.txt", "user file")
    SnapRAG(target).index(handbook(docs))
    assert not (target / ".gitignore").exists()


def test_import_creates_nothing(tmp_path):
    code = "import snaprag, sys; print(sorted(m for m in ('xberg','chromadb','fastembed') if m in sys.modules))"
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
    assert list(tmp_path.iterdir()) == []
