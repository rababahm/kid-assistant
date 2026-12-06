"""The kid command: search output in ranking order, errors before any model call."""

import chromadb
import numpy as np
import pytest

from kid_assistant import cli
from kid_assistant.index import build_index


def chunk(kid_id, page, isin, fund, text):
    return {
        "kid_id": kid_id,
        "page": page,
        "section": "costs",
        "isin": isin,
        "fund": fund,
        "share_class": "A",
        "text": text,
    }


CHUNKS = [
    chunk("a", 1, "A1", "Fund Alpha", "alpha page one"),
    chunk("a", 2, "A1", "Fund Alpha", "alpha page two"),
    chunk("b", 3, "B1", "Fund Beta", "beta page three"),
]
VECTORS = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])


@pytest.fixture
def client(tmp_path):
    return chromadb.PersistentClient(path=str(tmp_path))


@pytest.fixture
def built(client, monkeypatch):
    """An index under the command's collection name; the query embeds to [0, 1]."""
    build_index(client, cli.COLLECTION, CHUNKS, VECTORS, cli.MODEL, "digest-1")
    monkeypatch.setattr(cli, "model_digest", lambda model: "digest-1")
    monkeypatch.setattr(cli, "embed", lambda texts, kind, model: np.array([[0.0, 1.0]]))
    return client


def test_top_chunks_follow_the_ranking_not_the_insertion_order(client):
    collection = build_index(client, "top_chunks", CHUNKS, VECTORS, "m", "d")
    ranked = [("b:000", 0.9), ("a:001", 0.5), ("a:000", 0.1)]
    hits = cli.top_chunks(collection, ranked, k=3)
    assert [(h["kid_id"], h["page"], h["score"]) for h in hits] == [
        ("b", 3, 0.9),
        ("a", 2, 0.5),
        ("a", 1, 0.1),
    ]
    assert hits[0]["text"] == "beta page three"


def test_top_chunks_keeps_only_k(client):
    collection = build_index(client, "top_chunks", CHUNKS, VECTORS, "m", "d")
    ranked = [("b:000", 0.9), ("a:001", 0.5), ("a:000", 0.1)]
    assert len(cli.top_chunks(collection, ranked, k=2)) == 2
    assert cli.top_chunks(collection, [], k=2) == []


def test_format_hit_names_fund_class_page_and_score():
    hit = {**CHUNKS[2], "score": 0.71234}
    first, second = cli.format_hit(1, hit).splitlines()
    assert first == "1  0.712  Fund Beta A  p3  costs"
    assert second.strip() == "beta page three"


def test_search_prints_best_first(built, capsys):
    cli.main(["search", "anything", "-k", "2"], client=built)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("1  1.000  Fund Beta A  p3")
    assert lines[2].startswith("2  0.800  Fund Alpha A  p2")
    assert len(lines) == 4


def test_search_isin_filter_keeps_one_fund(built, capsys):
    cli.main(["search", "anything", "--isin", "A1"], client=built)
    out = capsys.readouterr().out
    assert "Fund Beta" not in out
    assert out.count("Fund Alpha") == 2


def test_search_without_index_exits_2_before_embedding(client, monkeypatch, capsys):
    def no_call(*args, **kwargs):
        raise AssertionError("the model must not be called")

    monkeypatch.setattr(cli, "embed", no_call)
    monkeypatch.setattr(cli, "model_digest", no_call)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["search", "anything"], client=client)
    assert exit_info.value.code == 2
    assert "run `kid index` first" in capsys.readouterr().err


def test_search_with_a_changed_model_exits_2(built, monkeypatch, capsys):
    monkeypatch.setattr(cli, "model_digest", lambda model: "digest-2")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["search", "anything"], client=built)
    assert exit_info.value.code == 2
    assert "changed since the index was built" in capsys.readouterr().err


def test_k_below_one_is_a_usage_error(client):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["search", "anything", "-k", "0"], client=client)
    assert exit_info.value.code == 2


def test_collection_is_the_chosen_configuration():
    assert cli.COLLECTION == "fixed__embeddinggemma__header"
    assert cli.SPLITS == ("dev", "test")
