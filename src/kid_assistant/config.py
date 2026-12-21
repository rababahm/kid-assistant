"""The product configuration: config.toml, parsed and checked.

Unknown keys are refused (extra="forbid"), so a misspelt setting stops the
program instead of being ignored.
"""

import hashlib
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CONFIG_FILE = Path("config.toml")


class Retrieval(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    embedding_model: str
    chunker: Literal["page", "section", "fixed"]
    header: bool
    k: int = Field(ge=1)


class Rerank(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    retrieval: Retrieval
    rerank: Rerank


def load_config(path: Path = CONFIG_FILE) -> tuple[Config, str]:
    """The checked configuration and the sha256 of the file as read."""
    data = path.read_bytes()
    config = Config.model_validate(tomllib.loads(data.decode("utf-8")))
    return config, hashlib.sha256(data).hexdigest()
