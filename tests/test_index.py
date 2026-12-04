import chromadb
import numpy as np
import pytest

from kid_assistant.index import (
    build_index,
    chunk_ids,
    chunk_metadata,
    collection_name,
    isin_filter,
    search,
)


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


CHUNKS = [
    {"kid_id": "a", "page": 1, "section": None, "isin": "A1", "text": "a one"},
    {"kid_id": "a", "page": 2, "section": None, "isin": "A1", "text": "a two"},
    {"kid_id": "b", "page": 1, "section": "costs", "isin": "B1", "text": "b one"},
]
VECTORS = np.array([unit([1, 0, 0]), unit([1, 1, 0]), unit([0, 1, 0])])
QUERY = unit([1, 0.1, 0])


@pytest.fixture
def collection(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    return build_index(client, "test__m__noheader", CHUNKS, VECTORS, "m", "d1")


@pytest.mark.parametrize(
    ("chunker", "model", "header", "expected"),
    [
        ("page", "embeddinggemma", False, "page__embeddinggemma__noheader"),
        (
            "section",
            "qwen3-embedding:0.6b",
            True,
            "section__qwen3-embedding-0.6b__header",
        ),
    ],
)
def test_collection_name(chunker, model, header, expected):
    assert collection_name(chunker, model, header) == expected


def test_collection_name_is_accepted_by_chroma(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    client.create_collection(collection_name("page", "qwen3-embedding:0.6b", False))


def test_chunk_metadata_drops_text_and_none():
    assert chunk_metadata(CHUNKS[0]) == {"kid_id": "a", "page": 1, "isin": "A1"}
    assert chunk_metadata(CHUNKS[2])["section"] == "costs"


def test_chunk_metadata_rejects_a_list_and_names_the_key():
    with pytest.raises(TypeError, match="'pages'"):
        chunk_metadata({"kid_id": "a", "pages": [1, 2], "text": "x"})


@pytest.mark.parametrize(
    ("isins", "expected"),
    [
        (None, None),
        ([], None),
        (["A1"], {"isin": "A1"}),
        (["A1", "B1"], {"isin": {"$in": ["A1", "B1"]}}),
    ],
)
def test_isin_filter(isins, expected):
    assert isin_filter(isins) == expected


def test_chunk_ids_count_within_each_kid():
    assert chunk_ids(CHUNKS) == ["a:000", "a:001", "b:000"]


def test_build_index_rejects_mismatched_lengths(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    with pytest.raises(ValueError, match="3 chunks but 2 vectors"):
        build_index(client, "test__m__noheader", CHUNKS, VECTORS[:2], "m", "d1")


def test_rebuild_replaces_instead_of_adding(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    build_index(client, "test__m__noheader", CHUNKS, VECTORS, "m", "d1")
    collection = build_index(
        client, "test__m__noheader", CHUNKS[:2], VECTORS[:2], "m", "d2"
    )
    assert collection.count() == 2
    assert collection.metadata == {"model": "m", "digest": "d2"}


def test_search_ranks_and_scores_like_numpy(collection):
    expected = VECTORS @ QUERY
    assert np.argsort(-expected).tolist() == [0, 1, 2]  # precondition: hand order
    ranked = search(collection, QUERY, "m")
    assert [chunk_id for chunk_id, _ in ranked] == ["a:000", "a:001", "b:000"]
    assert [score for _, score in ranked] == pytest.approx(expected.tolist(), abs=1e-5)


def test_search_with_isin_filter_returns_only_that_kid(collection):
    ranked = search(collection, QUERY, "m", isins=["B1"])
    assert [chunk_id for chunk_id, _ in ranked] == ["b:000"]


def test_search_with_unknown_isin_warns_and_returns_nothing(collection):
    with pytest.warns(UserWarning, match="no chunk matched"):
        assert search(collection, QUERY, "m", isins=["ZZ"]) == []


def test_search_with_another_model_raises(collection):
    with pytest.raises(ValueError, match="index built with 'm'"):
        search(collection, QUERY, "other")


def test_search_rejects_a_2d_query(collection):
    with pytest.raises(ValueError, match="1-D"):
        search(collection, QUERY.reshape(1, -1), "m")
