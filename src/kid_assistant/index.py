"""Store chunk vectors in Chroma, rank them for a query vector, fetch the best.

Vectors are computed outside (embed.py) and passed in, as for top_k, so the
same vectors can be checked against NumPy and tests need no Ollama.
The Chroma client is passed in too: PersistentClient(path=INDEX_DIR) in use,
PersistentClient(path=tmp_path) in tests.
"""

import re
import warnings
from collections import Counter

import chromadb
import numpy as np

INDEX_DIR = "index"
ISIN_KEY = "isin"
METADATA_TYPES = (str, int, float, bool)


def collection_name(chunker: str, model: str, header: bool) -> str:
    """One collection per configuration, e.g. page__embeddinggemma__noheader.

    Chroma names allow only [a-zA-Z0-9._-], so ':' in a model tag becomes '-'.
    """
    tag = re.sub(r"[^a-zA-Z0-9._-]", "-", model)
    return f"{chunker}__{tag}__{'header' if header else 'noheader'}"


def chunk_metadata(chunk: dict) -> dict:
    """Every field except the text; None values left out (Chroma rejects them)."""
    meta = {}
    for key, value in chunk.items():
        if key == "text" or value is None:
            continue
        if not isinstance(value, METADATA_TYPES):
            raise TypeError(f"metadata {key!r} has type {type(value).__name__}")
        meta[key] = value
    return meta


def isin_filter(isins: list[str] | None) -> dict | None:
    """The only place the where clause and its key name are written."""
    if not isins:
        return None
    if len(isins) == 1:
        return {ISIN_KEY: isins[0]}
    return {ISIN_KEY: {"$in": list(isins)}}


def chunk_ids(chunks: list[dict]) -> list[str]:
    """kid_id plus the chunk's position within its KID: unique by construction."""
    seen = Counter()
    ids = []
    for chunk in chunks:
        ids.append(f"{chunk['kid_id']}:{seen[chunk['kid_id']]:03d}")
        seen[chunk["kid_id"]] += 1
    return ids


def build_index(
    client,
    name: str,
    chunks: list[dict],
    vectors: np.ndarray,
    model: str,
    digest: str,
):
    """Delete the collection if it exists, create it again, add every chunk."""
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    if not chunks:
        raise ValueError("no chunks to index")
    try:
        client.delete_collection(name)
    except chromadb.errors.NotFoundError:
        pass  # first build: nothing to delete
    collection = client.create_collection(
        name=name,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"model": model, "digest": digest},
    )
    collection.add(
        ids=chunk_ids(chunks),
        embeddings=vectors,
        metadatas=[chunk_metadata(c) for c in chunks],
        documents=[c["text"] for c in chunks],
    )
    return collection


def search(
    collection,
    query_vec: np.ndarray,
    model: str,
    isins: list[str] | None = None,
) -> list[tuple[str, float]]:
    """Every matching chunk as (id, cosine similarity), best first."""
    stored = collection.metadata["model"]
    if model != stored:
        raise ValueError(f"query model {model!r} but index built with {stored!r}")
    if query_vec.ndim != 1:
        raise ValueError(f"query must be 1-D, got shape {query_vec.shape}")
    res = collection.query(
        query_embeddings=query_vec.reshape(1, -1),
        n_results=collection.count(),
        where=isin_filter(isins),
        include=["distances"],
    )
    ranked = [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]
    if not ranked:
        warnings.warn(f"no chunk matched the filter {isin_filter(isins)}")
    return ranked


def top_chunks(collection, ranked: list[tuple[str, float]], k: int) -> list[dict]:
    """The first k ranked ids with their metadata and text, in ranking order.

    collection.get does not promise any order, so results are re-ordered by id.
    """
    best = ranked[:k]
    if not best:
        return []
    got = collection.get(
        ids=[chunk_id for chunk_id, _ in best], include=["metadatas", "documents"]
    )
    by_id = {
        chunk_id: {**meta, "text": text}
        for chunk_id, meta, text in zip(
            got["ids"], got["metadatas"], got["documents"], strict=True
        )
    }
    return [{**by_id[chunk_id], "score": score} for chunk_id, score in best]
