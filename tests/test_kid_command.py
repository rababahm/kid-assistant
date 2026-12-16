"""The kid command: search and ask output, traces, errors before any model call."""

import json
from types import SimpleNamespace

import chromadb
import numpy as np
import pytest

from kid_assistant import cli
from kid_assistant.answer import REFUSAL
from kid_assistant.ask import SYSTEM_SHA256
from kid_assistant.index import build_index, top_chunks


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
    hits = top_chunks(collection, ranked, k=3)
    assert [(h["kid_id"], h["page"], h["score"]) for h in hits] == [
        ("b", 3, 0.9),
        ("a", 2, 0.5),
        ("a", 1, 0.1),
    ]
    assert hits[0]["text"] == "beta page three"


def test_top_chunks_keeps_only_k(client):
    collection = build_index(client, "top_chunks", CHUNKS, VECTORS, "m", "d")
    ranked = [("b:000", 0.9), ("a:001", 0.5), ("a:000", 0.1)]
    assert len(top_chunks(collection, ranked, k=2)) == 2
    assert top_chunks(collection, [], k=2) == []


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


class FakeChat:
    """Returns one fixed reply and records every call."""

    def __init__(self, content):
        self.content = content
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            message=SimpleNamespace(content=self.content),
            prompt_eval_count=900,
            eval_count=40,
        )


CITED = json.dumps(
    {
        "citations": [{"block": 1, "quote": "beta page three"}],
        "found": True,
        "answer": "Beta, page three.",
    }
)


@pytest.fixture
def asking(built, monkeypatch, tmp_path):
    """The built index plus everything `kid ask` reads besides it, faked."""
    monkeypatch.setattr(cli, "load_aliases", lambda a, m: {"fund alpha": ("A1",)})
    monkeypatch.setattr(cli, "indexed_isins", lambda m, s: frozenset({"A1", "B1"}))
    monkeypatch.setattr(cli, "ollama_version", lambda: "0.0-test")
    monkeypatch.setattr(cli, "git_commit", lambda: "abc1234")
    monkeypatch.setattr(cli, "TRACE_FILE", tmp_path / "traces" / "ask.jsonl")
    return built


def trace_lines():
    return cli.TRACE_FILE.read_text(encoding="utf-8").splitlines()


def test_ask_prints_the_answer_and_its_citation(asking, monkeypatch, capsys):
    monkeypatch.setattr("ollama.chat", FakeChat(CITED))
    cli.main(["ask", "anything"], client=asking)
    out = capsys.readouterr().out.splitlines()
    assert out == ["Beta, page three.", '  Fund Beta A, page 3: "beta page three"']


def test_ask_appends_one_trace_line_per_call(asking, monkeypatch):
    monkeypatch.setattr("ollama.chat", FakeChat(CITED))
    cli.main(["ask", "anything"], client=asking)
    cli.main(["ask", "anything else", "-k", "1"], client=asking)
    first, second = (json.loads(line) for line in trace_lines())
    assert first["question"] == "anything"
    assert [(r["kid_id"], r["page"]) for r in first["retrieved"]] == [
        ("b", 3),
        ("a", 2),
        ("a", 1),
    ]
    assert first["retrieved"][0]["score"] == pytest.approx(1.0)
    assert first["raw"] == CITED
    assert first["checked"]["citations"][0]["page"] == 3
    assert first["config"]["system_sha256"] == SYSTEM_SHA256
    assert first["config"]["ollama_version"] == "0.0-test"
    assert first["config"]["embedding_digest"] == "digest-1"
    assert (first["config"]["k"], second["config"]["k"]) == (5, 1)
    assert len(second["retrieved"]) == 1


def test_ask_unknown_isin_refuses_without_the_model(asking, monkeypatch, capsys):
    def no_call(*args, **kwargs):
        raise AssertionError("the model must not be called")

    monkeypatch.setattr("ollama.chat", no_call)
    monkeypatch.setattr(cli, "embed", no_call)
    cli.main(["ask", "Costs of XS1234567890?"], client=asking)
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [REFUSAL]
    assert "ISIN not in the index: XS1234567890" in captured.err
    (line,) = trace_lines()
    assert json.loads(line)["detection"]["unknown_isins"] == ["XS1234567890"]


def test_ask_dropped_citation_goes_to_stderr(asking, monkeypatch, capsys):
    invented = json.dumps(
        {"citations": [{"block": 1, "quote": "invented"}], "found": True, "answer": "x"}
    )
    monkeypatch.setattr("ollama.chat", FakeChat(invented))
    cli.main(["ask", "anything"], client=asking)
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [REFUSAL]
    assert 'dropped [1] quote not in block: "invented"' in captured.err


def test_ask_without_index_exits_2_before_any_model_call(client, monkeypatch, capsys):
    def no_call(*args, **kwargs):
        raise AssertionError("the model must not be called")

    monkeypatch.setattr(cli, "embed", no_call)
    monkeypatch.setattr(cli, "model_digest", no_call)
    monkeypatch.setattr("ollama.chat", no_call)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["ask", "anything"], client=client)
    assert exit_info.value.code == 2
    assert "run `kid index` first" in capsys.readouterr().err


def test_ask_k_below_one_is_a_usage_error(client):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["ask", "anything", "-k", "0"], client=client)
    assert exit_info.value.code == 2


def test_ollama_version_is_none_when_the_server_is_unreachable(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")
    assert cli.ollama_version() is None
