"""config.toml: the committed file holds the measured choice; bad files are refused."""

from typing import get_args

import pytest
from pydantic import ValidationError

from kid_assistant.chunk import CHUNKERS
from kid_assistant.config import Retrieval, load_config

GOOD = """
[retrieval]
embedding_model = "embeddinggemma"
chunker = "fixed"
header = true
k = 5

[rerank]
enabled = false
"""


def test_committed_config_is_the_measured_choice():
    config, sha = load_config()
    r = config.retrieval
    assert (r.embedding_model, r.chunker, r.header, r.k) == (
        "embeddinggemma",
        "fixed",
        True,
        5,
    )
    assert config.rerank.enabled is False
    assert len(sha) == 64


def test_allowed_chunkers_are_the_code_chunkers():
    allowed = set(get_args(Retrieval.model_fields["chunker"].annotation))
    assert allowed == set(CHUNKERS)


@pytest.mark.parametrize(
    "bad",
    [
        GOOD.replace("chunker =", "chunkr ="),
        GOOD.replace('"fixed"', '"fixd"'),
        GOOD.replace("k = 5", "k = 0"),
    ],
    ids=["misspelt_key", "unknown_chunker", "k_zero"],
)
def test_bad_config_is_refused(tmp_path, bad):
    path = tmp_path / "config.toml"
    path.write_text(bad)
    with pytest.raises(ValidationError):
        load_config(path)


def test_sha_changes_with_the_file(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(GOOD)
    _, first = load_config(path)
    path.write_text(GOOD.replace("k = 5", "k = 6"))
    _, second = load_config(path)
    assert first != second
