import re
from pathlib import Path

import pytest

from snaprag import config, embedding
from snaprag.errors import InvalidArgumentError, MetadataError
from snaprag.ids import generate_file_id
from snaprag.metadata import build_where, normalize_file_ids, validate_collection_name, validate_metadata
from snaprag.parsing import Chunk, fit_to_limit, merge_heading_only


@pytest.mark.parametrize(
    ("name", "word"),
    [
        ("Annual Report 2024.pdf", "annual"),
        ("AnnualReport.pdf", "annual"),
        ("hr_policy-v2.docx", "hr"),
        ("Résumé.pdf", "resume"),
        ("2024 budget.xlsx", "2024"),
        ("日本語.txt", "file"),
        ("___.md", "file"),
        ("a" * 100 + ".txt", "a" * 40),
    ],
)
def test_generated_file_id(name, word):
    assert re.fullmatch(rf"{word}_\d{{12}}", generate_file_id(Path(name)))


def test_generated_file_ids_differ():
    assert len({generate_file_id(Path("a.txt")) for _ in range(50)}) == 50


def test_valid_metadata():
    data = {"team": "hr", "year": 2024, "score": 1.5, "draft": False, "tags": ["a", "b"]}
    assert validate_metadata(data) == data


@pytest.mark.parametrize(
    "bad",
    [
        {"x": None},
        {"x": {"nested": 1}},
        {"x": []},
        {"x": ["a", 1]},
        {"x": [True, 1]},
        {"x": 2**70},
        {"x": float("nan")},
        {"x": object()},
        {"file_id": "mine"},
        {"page": 3},
        {"$x": 1},
        {"chroma:document": "x"},
        {"": 1},
        {1: "x"},
        ["not", "a", "dict"],
    ],
)
def test_invalid_metadata(bad):
    with pytest.raises(MetadataError):
        validate_metadata(bad)


@pytest.mark.parametrize("name", ["abc", "default", "My-Docs_2.v1", "x" * 512])
def test_valid_collection_names(name):
    assert validate_collection_name(name) == name


@pytest.mark.parametrize("name", ["", "ab", "my docs", "_abc", "abc_", "a..b", "192.168.0.1", "données", "x" * 513])
def test_invalid_collection_names(name):
    with pytest.raises(InvalidArgumentError):
        validate_collection_name(name)


def test_file_id_filtering_input():
    assert normalize_file_ids(None) is None
    assert normalize_file_ids("a") == ["a"]
    assert normalize_file_ids(["a", "b", "a"]) == ["a", "b"]
    for bad in ([], "", [""], [None]):
        with pytest.raises(InvalidArgumentError):
            normalize_file_ids(bad)


def test_build_where():
    assert build_where(None, None) is None
    assert build_where(None, {}) is None
    assert build_where(["a"], None) == {"file_id": {"$in": ["a"]}}
    assert build_where(None, {"year": {"$gte": 2024}}) == {"year": {"$gte": 2024}}
    assert build_where(["a"], {"team": "hr", "year": [2024, 2025]}) == {
        "$and": [{"file_id": {"$in": ["a"]}}, {"team": "hr"}, {"year": {"$in": [2024, 2025]}}]
    }
    for bad in ({"$or": []}, {"x": []}):
        with pytest.raises(MetadataError):
            build_where(None, bad)


def test_heading_only_chunks_join_the_following_text():
    chunks = [
        Chunk("# Handbook", "Handbook"),
        Chunk("## Leave", "Handbook > Leave"),
        Chunk("Leave text.", "Handbook > Leave"),
        Chunk("More text.", "Handbook > Leave"),
        Chunk("## Appendix", "Handbook > Appendix"),
    ]
    merged = merge_heading_only(chunks)
    assert [c.text for c in merged] == [
        "# Handbook\n\n## Leave\n\nLeave text.",
        "More text.\n\n## Appendix",
    ]
    assert merged[0].heading == "Handbook > Leave"


def test_heading_already_present_through_overlap_is_not_repeated():
    merged = merge_heading_only([Chunk("## Leave"), Chunk("## Leave\n\nText.")])
    assert [c.text for c in merged] == ["## Leave\n\nText."]


def test_document_with_only_headings_is_kept():
    assert [c.text for c in merge_heading_only([Chunk("# A"), Chunk("## B")])] == ["# A\n\n## B"]


def _full_tokens(header, chunk):
    return embedding.count_tokens(embedding.embedding_text(header, chunk.heading, chunk.text))


def test_oversize_chunk_is_split_without_losing_words():
    words = [f"word{i}" for i in range(900)]
    header = embedding.metadata_header({"department": "human resources", "tags": ["policy", "leave"]})
    pieces = fit_to_limit(Chunk(" ".join(words), "Handbook > Leave", 2), header)
    assert len(pieces) > 1
    assert all(_full_tokens(header, p) <= config.MAX_EMBED_TOKENS for p in pieces)
    assert " ".join(p.text for p in pieces).split() == words
    assert all(p.page == 2 and p.heading == "Handbook > Leave" for p in pieces)


def test_split_table_repeats_its_header():
    top = "| team | amount |\n| --- | --- |\n"
    rows = [f"| team{i} | {i * 100} |" for i in range(200)]
    pieces = fit_to_limit(Chunk(top + "\n".join(rows)), "")
    assert len(pieces) > 1
    assert all(p.text.startswith(top) for p in pieces)
    assert all(_full_tokens("", p) <= config.MAX_EMBED_TOKENS for p in pieces)
    assert [line for p in pieces for line in p.text.splitlines()[2:]] == rows


def test_text_without_spaces_is_still_split():
    pieces = fit_to_limit(Chunk("漢" * 2000), "")
    assert all(_full_tokens("", p) <= config.MAX_EMBED_TOKENS for p in pieces)
    assert "".join(p.text for p in pieces) == "漢" * 2000


def test_long_heading_is_shortened():
    chunk = Chunk("short text", " > ".join(["a very long heading"] * 200))
    assert fit_to_limit(chunk, "") == [chunk]


def test_oversize_metadata_is_rejected():
    with pytest.raises(MetadataError):
        embedding.metadata_header({"notes": "word " * 300})
