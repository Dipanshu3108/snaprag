import io

import pytest
from conftest import filler
from PIL import Image, ImageDraw, ImageFont

import snaprag
from snaprag import InvalidArgumentError, config, keyword, store
from snaprag.indexing import _index_settings
from snaprag.keyword import KeywordIndex
from snaprag.retrieval import fuse


def write(folder, name, text):
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def keyword_ids(rag, collection="default"):
    return KeywordIndex(rag.db_path / keyword.FILE_NAME, collection).chunk_ids()


def chroma_ids(rag, collection="default"):
    return set(rag._store.collection(collection)._raw.get(include=[])["ids"])


def tickets(docs, count=30):
    """Files that mean nearly the same and differ mainly by a code."""
    for number in range(count):
        write(docs, f"ticket{number:02}.txt", f"Support ticket QX-{7300 + number * 7}: the customer asked for help.")


# --- the keyword index ---------------------------------------------------------------------------


def test_keyword_index_adds_replaces_and_removes(tmp_path):
    index = KeywordIndex(tmp_path / "k.sqlite3", "docs")
    index.add([("a", "red apples"), ("b", "green pears")])
    index.add([("a", "yellow bananas")])
    assert index.count() == 2
    assert index.search("apples", 5) == []
    assert index.search("bananas", 5) == ["a"]
    index.remove(["a", "unknown"])
    assert index.chunk_ids() == {"b"}


def test_keyword_search_ranking_limit_and_filter(tmp_path):
    index = KeywordIndex(tmp_path / "k.sqlite3", "docs")
    index.add([("one", "alpha"), ("two", "alpha beta"), ("three", "gamma"), ("four", "delta"), ("five", "epsilon")])
    assert index.search("alpha beta", 5) == ["two", "one"]
    assert index.search("alpha beta", 1) == ["two"]
    assert index.search("alpha beta", 5, allowed={"one", "three"}) == ["one"]
    assert index.search("alpha", 5, allowed=set()) == []


@pytest.mark.parametrize("query", ["AND OR NOT NEAR", '"unclosed', "a* (b) : ^c -d", "?!...", "", "word " * 5000])
def test_keyword_search_accepts_any_text(tmp_path, query):
    index = KeywordIndex(tmp_path / "k.sqlite3", "docs")
    index.add([("a", "plain text")])
    assert index.search(query, 5) == []


def test_common_words_count_only_when_there_is_nothing_else(tmp_path):
    index = KeywordIndex(tmp_path / "k.sqlite3", "docs")
    index.add([("a", "what is the plan"), ("b", "invoice"), ("c", "other"), ("d", "another")])
    assert index.search("what is the invoice", 5) == ["b"]
    assert index.search("what is the", 5) == ["a"]


def test_keyword_search_ignores_case_and_accents_and_splits_codes(tmp_path):
    index = KeywordIndex(tmp_path / "k.sqlite3", "docs")
    index.add([("a", "Café invoice 32355/OP/RG/26-27"), ("b", "unrelated"), ("c", "other")])
    for query in ("CAFE", "32355/op/rg/26-27", "32355"):
        assert index.search(query, 5) == ["a"]


def test_collection_names_that_differ_only_in_case_stay_apart(tmp_path):
    lower = KeywordIndex(tmp_path / "k.sqlite3", "docs")
    upper = KeywordIndex(tmp_path / "k.sqlite3", "Docs")
    lower.add([("a", "alpha")])
    assert upper.count() == 0


def test_rank_fusion():
    ranked = fuse([["a", "b", "c"], ["c", "d"]])
    assert [key for key, _ in ranked] == ["c", "a", "b", "d"]
    assert ranked[0][1] == pytest.approx(1 / 63 + 1 / 61)


# --- hybrid search -------------------------------------------------------------------------------


def test_hybrid_finds_an_exact_code(rag, docs):
    tickets(docs)
    assert rag.index(folder_path=docs).ok
    for number in (3, 11, 24):
        hits = rag.retrieve(f"QX-{7300 + number * 7}", top_k=3)
        assert hits[0].file_name == f"ticket{number:02}.txt"


def test_scores_and_similarity_in_both_modes(rag, docs):
    tickets(docs)
    rag.index(folder_path=docs)

    vector = rag.retrieve("customer help", top_k=100, mode="vector")
    hybrid = rag.retrieve("customer help", top_k=100)

    assert all(h.score == h.similarity for h in vector)
    assert [h.score for h in hybrid] == sorted((h.score for h in hybrid), reverse=True)
    assert max(h.score for h in hybrid) <= 2 / (config.RRF_K + 1)
    similarity = {h.file_name: h.similarity for h in vector}
    assert all(h.similarity == pytest.approx(similarity[h.file_name], abs=1e-4) for h in hybrid)


def test_chunk_found_only_by_keyword_has_its_similarity(rag, docs, monkeypatch):
    tickets(docs)
    rag.index(folder_path=docs)
    similarity = {h.file_name: h.similarity for h in rag.retrieve("QX-7377", top_k=100, mode="vector")}
    wanted = next(f.file_id for f in rag.list_files() if f.file_name == "ticket11.txt")
    monkeypatch.setattr(store.Collection, "query", lambda self, vector, top_k, where: [])

    [hit] = rag.retrieve("QX-7377", file_id=wanted)

    assert hit.file_name == "ticket11.txt"
    assert hit.similarity == pytest.approx(similarity["ticket11.txt"], abs=1e-4)


def test_filters_apply_to_keyword_matches(rag, docs):
    a = rag.index(write(docs, "a.txt", "The zebra enclosure opens at nine."), metadata={"team": "zoo"}).file_ids[0]
    b = rag.index(write(docs, "b.txt", "Payroll runs on the last Friday."), metadata={"team": "hr"}).file_ids[0]
    assert {h.file_id for h in rag.retrieve("zebra", file_id=b)} == {b}
    assert {h.file_id for h in rag.retrieve("zebra", metadata_filter={"team": "hr"})} == {b}
    assert rag.retrieve("zebra", file_id="unknown") == []
    assert rag.retrieve("zebra")[0].file_id == a


def test_metadata_is_searchable_by_keyword(rag, docs):
    rag.index(write(docs, "a.txt", "Opening hours are listed here."), metadata={"project": "kestrel"})
    rag.index(write(docs, "b.txt", "Opening hours are listed here too."), metadata={"project": "osprey"})
    collection = rag._store.collection("default")
    [found] = collection.keyword_search("osprey", 5, None)
    assert collection.get([found])[found][1]["file_name"] == "b.txt"


def test_keyword_index_follows_replacing_and_deleting(rag, docs):
    path = write(docs, "a.md", f"# Notes\n\n{filler('Walrus')}")
    file_id = rag.index(path).file_ids[0]
    rag.index(write(docs, "b.txt", "Payroll runs on Friday."))
    assert keyword_ids(rag) == chroma_ids(rag)

    write(docs, "a.md", "# Notes\n\nOnly penguins remain.")
    rag.index(path)

    assert keyword_ids(rag) == chroma_ids(rag)
    assert rag._store.collection("default").keyword_search("walrus", 20, None) == []
    rag.delete(file_id)
    assert keyword_ids(rag) == chroma_ids(rag)
    assert len(keyword_ids(rag)) == 1


def test_missing_keyword_index_is_built_by_the_first_search(rag, docs):
    """A database indexed before keyword search existed has no keyword file."""
    tickets(docs, 10)
    rag.index(folder_path=docs)
    (rag.db_path / keyword.FILE_NAME).unlink()

    hits = rag.retrieve("QX-7349", top_k=1)

    assert hits[0].file_name == "ticket07.txt"
    assert keyword_ids(rag) == chroma_ids(rag)


def test_out_of_step_keyword_index_is_repaired(rag, docs):
    tickets(docs, 10)
    rag.index(folder_path=docs)
    index = KeywordIndex(rag.db_path / keyword.FILE_NAME, "default")
    index.remove(sorted(index.chunk_ids())[:4])
    index.add([("left-over", "QX-7349")])

    assert rag.retrieve("QX-7349", top_k=1)[0].file_name == "ticket07.txt"
    assert keyword_ids(rag) == chroma_ids(rag)


def test_vector_mode_does_not_need_the_keyword_index(rag, docs):
    rag.index(write(docs, "a.txt", "Payroll runs on Friday."))
    (rag.db_path / keyword.FILE_NAME).unlink()
    assert rag.retrieve("salary day", mode="vector")
    assert not (rag.db_path / keyword.FILE_NAME).exists()


def test_keyword_file_is_not_left_open(rag, docs):
    rag.index(write(docs, "a.txt", "Payroll runs on Friday."))
    rag.retrieve("payroll")
    (rag.db_path / keyword.FILE_NAME).unlink()  # fails on Windows if a connection is still open


def test_module_functions_accept_the_new_arguments(tmp_path, docs):
    path = write(docs, "a.txt", "Payroll runs on Friday.")
    assert snaprag.index(path, ocr_images=False, db_path=tmp_path / "db").ok
    assert snaprag.retrieve("payroll", mode="vector", db_path=tmp_path / "db")


def test_bad_new_arguments(rag, docs):
    path = write(docs, "a.txt", "Payroll runs on Friday.")
    for action in (
        lambda: rag.retrieve("q", mode="keyword"),
        lambda: rag.retrieve("q", mode=None),
        lambda: rag.index(path, ocr_images="no"),
    ):
        with pytest.raises(InvalidArgumentError):
            action()
    assert not rag.db_path.exists()


# --- image OCR -----------------------------------------------------------------------------------


def pdf_with_picture(text: str, words_in_picture: str) -> bytes:
    """A one-page PDF with a line of real text and a picture of other words."""
    picture = Image.new("RGB", (1400, 300), "white")
    ImageDraw.Draw(picture).text((60, 100), words_in_picture, fill="black", font=ImageFont.load_default(size=72))
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG", quality=95)
    jpeg = buffer.getvalue()
    stream = f"BT /F1 12 Tf 60 700 Td ({text}) Tj ET q 490 0 0 105 60 450 cm /Im1 Do Q".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> /XObject << /Im1 6 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /XObject /Subtype /Image /Width 1400 /Height 300 /ColorSpace /DeviceRGB "
        b"/BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n%s\nendstream" % (len(jpeg), jpeg),
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, start)


def all_text(rag):
    return " ".join(h.text for h in rag.retrieve("revenue", top_k=100)).upper()


def test_pictures_are_read_only_when_asked_and_switching_reindexes(rag, docs):
    path = docs / "slide.pdf"
    path.write_bytes(pdf_with_picture("Quarterly summary of the business follows below.", "REVENUE ZEBRA 48213"))

    off = rag.index(path)
    assert off.ok and "QUARTERLY" in all_text(rag) and "ZEBRA" not in all_text(rag)
    assert rag.index(path).skipped

    on = rag.index(path, ocr_images=True)
    assert on.indexed and on.indexed[0].replaced and on.file_ids == off.file_ids
    text = all_text(rag)
    assert "QUARTERLY" in text and "ZEBRA" in text and "48213" in text
    assert "![" not in text
    assert rag.index(path, ocr_images=True).skipped

    assert rag.index(path).indexed
    assert "ZEBRA" not in all_text(rag)


def test_fingerprint_without_image_ocr_is_unchanged():
    assert "ocr_images" not in _index_settings(False, is_pdf=False)
    assert _index_settings(True, is_pdf=False)["ocr_images"] is True
