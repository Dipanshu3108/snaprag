import re

import pytest
from conftest import make_pdf

from snaprag import MetadataError, indexing
from snaprag.parsing import Chunk, fit_to_limit, merge_heading_only


def numbered_pages(count, sentences):
    """Pages whose every sentence names its page, so the true page of any text is known."""
    return [
        " ".join(f"Marker PG{page:02}X sentence {i} covers routine office matters." for i in range(sentences))
        for page in range(1, count + 1)
    ]


def pages_named_in(text):
    return {int(number) for number in re.findall(r"PG(\d\d)X", text)}


def chunks_of(rag):
    return sorted(rag.retrieve("office matters", top_k=1000), key=lambda hit: hit.chunk_index)


def test_one_chunk_over_several_pages_reports_all_of_them(rag, docs):
    path = docs / "slides.pdf"
    path.write_bytes(make_pdf(numbered_pages(3, 2)))
    assert rag.index(path).ok

    [hit] = chunks_of(rag)

    assert pages_named_in(hit.text) == {1, 2, 3}
    assert (hit.page, hit.page_end) == (1, 3)


@pytest.mark.parametrize("sentences", [4, 17, 45])
def test_every_range_matches_the_pages_of_its_text(rag, docs, sentences):
    path = docs / "report.pdf"
    path.write_bytes(make_pdf(numbered_pages(12, sentences)))
    assert rag.index(path).ok

    hits = chunks_of(rag)

    assert len(hits) > 1
    for hit in hits:
        named = pages_named_in(hit.text)
        assert (hit.page, hit.page_end) == (min(named), max(named))
    assert set().union(*(pages_named_in(hit.text) for hit in hits)) == set(range(1, 13))


def test_both_search_modes_return_the_range(rag, docs):
    path = docs / "slides.pdf"
    path.write_bytes(make_pdf(numbered_pages(3, 2)))
    rag.index(path)
    for mode in ("hybrid", "vector"):
        [hit] = rag.retrieve("PG02X", mode=mode)
        assert (hit.page, hit.page_end) == (1, 3)


def test_files_without_pages_have_no_range(rag, docs):
    path = docs / "notes.md"
    path.write_text("# Notes\n\nRoutine office matters.", encoding="utf-8")
    rag.index(path)
    [hit] = chunks_of(rag)
    assert hit.page is None and hit.page_end is None and hit.metadata == {}


def test_merged_headings_widen_the_range():
    merged = merge_heading_only(
        [Chunk("# A", page=1, page_end=1), Chunk("Text.", page=2, page_end=3), Chunk("# B", page=4, page_end=4)]
    )
    assert [(c.page, c.page_end) for c in merged] == [(1, 4)]


def test_document_of_headings_on_several_pages_keeps_the_range():
    [only] = merge_heading_only([Chunk("# A", page=1, page_end=1), Chunk("# B", page=2, page_end=2)])
    assert (only.page, only.page_end) == (1, 2)


def test_split_pieces_keep_the_range():
    pieces = fit_to_limit(Chunk("word " * 1200, page=2, page_end=5), "")
    assert len(pieces) > 1
    assert all((p.page, p.page_end) == (2, 5) for p in pieces)


def test_page_end_cannot_be_set_by_the_user(rag, docs):
    path = docs / "a.txt"
    path.write_text("Routine office matters.", encoding="utf-8")
    with pytest.raises(MetadataError):
        rag.index(path, metadata={"page_end": 3})


def test_pdfs_indexed_before_ranges_are_indexed_again_but_other_files_are_not(rag, docs, monkeypatch):
    (docs / "report.pdf").write_bytes(make_pdf(numbered_pages(3, 2)))
    (docs / "notes.txt").write_text("Routine office matters.", encoding="utf-8")
    current = indexing._index_settings

    def before_ranges(ocr_images, is_pdf):
        return current(ocr_images, is_pdf=False)

    monkeypatch.setattr(indexing, "_index_settings", before_ranges)
    first = rag.index(folder_path=docs)
    monkeypatch.setattr(indexing, "_index_settings", current)

    second = rag.index(folder_path=docs)

    assert [f.path.endswith("report.pdf") for f in second.indexed] == [True]
    assert [f.path.endswith("notes.txt") for f in second.skipped] == [True]
    assert sorted(second.file_ids) == sorted(first.file_ids)


def test_record_stored_without_a_range_still_reads(rag, docs):
    path = docs / "report.pdf"
    path.write_bytes(make_pdf(numbered_pages(3, 2)))
    file_id = rag.index(path).file_ids[0]
    collection = rag._store.collection("default")
    [(chunk_id, _)] = collection.find({"file_id": file_id})
    collection._raw.update(ids=[chunk_id], metadatas=[{"page_end": None}])  # None removes the key

    [hit] = rag.retrieve("office matters")

    assert hit.page == 1 and hit.page_end is None
