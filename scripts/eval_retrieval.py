"""Score retrieval on the answerable dev questions and write a run file.

Usage: uv run [--group rerank] python scripts/eval_retrieval.py --run <name>
       [--model <embedding model>] [--chunker page|section|fixed] [--header]
       [--distractors test] [--detect] [--retriever dense|bm25|hybrid] [--rerank]

Questions are dev only: there is no option to load test questions.
KIDs are dev only by default; --distractors test adds the 12 test KIDs to the
index as distractors (rule in docs/experiments.md, "Step 2: retrieval on the
20-KID index"). Test KIDs never hold gold pages for dev questions.

Each result stores the top 5 distinct pages ("top5") and, in the same order,
each page's score ("top5_scores"): the score of its best chunk, which is its
first occurrence in the ranking. "wrong_fund_chunks5" counts, among the first 5
chunks of the ranking (what the generator sees), those whose kid_id is not in the
question's gold. A page-level count would be at least 2 by construction, since
every KID has 3 pages.

--detect runs kid_assistant.funds.detect on each question: if it finds share
classes, only their chunks are ranked; an unknown ISIN gives an empty ranking
(a miss); nothing found ranks every chunk, as without --detect.

--retriever: dense (cosine, the default), bm25 (bm25s over the same texts the
embedding model sees, built in memory) or hybrid (reciprocal rank fusion of the
two, k = 60; the dense ranking is passed first, so an exact fusion tie keeps the
dense order). The fund filter applies before ranking in all three. Comparison
questions cannot be covered by one page, so their hit@1 is 0 by construction; the
summary also reports hit@1, hit@5 and MRR on the other ("single-fund") questions.

--rerank (dense only; needs the optional `rerank` dependency group) rescores the
first RERANK_DEPTH chunks of the dense ranking with a cross-encoder, on the same
texts the embedding model sees, and puts them first in their new order; the
chunks after them keep their dense order. Reranker scores (logits) and cosines
are on different scales, so with --rerank "top5_scores" holds reranker scores
only, and None for a page first seen after the reranked chunks. The model runs
on the CPU (the step 4 container cannot use the Apple GPU). The run file records
the model revision, seconds per question, the longest (question, chunk) pair in
tokens against the model's limit, and the peak memory of this process before
and after loading the model (ru_maxrss: a peak, so an upper bound).
"""

import argparse
import json
import resource
import subprocess
import sys
from collections import defaultdict
from datetime import UTC, datetime
from importlib.metadata import version
from math import sqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from kid_assistant.chunk import (
    CHUNKERS,
    FIXED_OVERLAP,
    FIXED_SIZE,
    chunk_kids,
    load_kids,
    sha256,
    with_header,
)
from kid_assistant.embed import DEFAULT_MODEL, embed, model_digest
from kid_assistant.funds import ALIASES, Detection, detect, indexed_isins, load_aliases
from kid_assistant.fusion import RRF_K, rrf
from kid_assistant.lexical import (
    BM25_B,
    BM25_K1,
    BM25_METHOD,
    bm25_scores,
    build_bm25,
)
from kid_assistant.metrics import dedupe, hit_at_k, recall_at_k, reciprocal_rank
from kid_assistant.rerank import (
    RERANK_DEPTH,
    RERANK_DEVICE,
    RERANK_MODEL,
    load_predict,
    rerank,
)
from kid_assistant.retrieve import top_k

MANIFEST = Path("data/manifest.csv")
QUESTIONS = Path("questions/dev.jsonl")
RUNS = Path("results/retrieval")
RETRIEVERS = ("dense", "bm25", "hybrid")


def load_questions(path: Path) -> list[dict]:
    """Answerable dev questions only; stops if any line is not in the dev split."""
    questions = [json.loads(line) for line in path.read_text().splitlines() if line]
    not_dev = [q["id"] for q in questions if q["split"] != "dev"]
    if not_dev:
        sys.exit(f"{path} has non-dev questions: {not_dev}")
    return [q for q in questions if q["answerable"]]


def gold_of(question: dict) -> list[tuple[str, int]]:
    return [(e["kid_id"], e["page"]) for e in question["evidence"]]


def check_gold_exists(questions: list[dict], chunks: list[dict]) -> None:
    """Stop if a gold page is missing from the chunks: it could never be retrieved."""
    available = {(c["kid_id"], c["page"]) for c in chunks}
    missing = {
        q["id"]: [g for g in gold_of(q) if g not in available]
        for q in questions
        if any(g not in available for g in gold_of(q))
    }
    if missing:
        sys.exit(f"gold pages not among the chunks: {missing}")


def page_scores(
    ranked: list[tuple[str, int]], scores: np.ndarray
) -> dict[tuple[str, int], float]:
    """Score of each page = score of its first (best) chunk in the ranking."""
    if np.any(np.diff(scores) > 0):
        raise ValueError("scores are not in ranking order")
    best: dict[tuple[str, int], float] = {}
    for page, s in zip(ranked, scores, strict=True):
        best.setdefault(page, float(s))
    return best


def candidate_rows(chunks: list[dict], detection: Detection | None) -> list[int]:
    """Rows to rank: all, only the detected share classes, or none (unknown ISIN)."""
    if detection is None:
        return list(range(len(chunks)))
    if detection.unknown_isins:
        return []
    if not detection.isins:
        return list(range(len(chunks)))
    wanted = set(detection.isins)
    return [i for i, c in enumerate(chunks) if c["isin"] in wanted]


def rank_rows(
    rows: list[int],
    retriever: str,
    query: np.ndarray,
    doc_matrix: np.ndarray,
    bm25_row: np.ndarray | None,
) -> tuple[list[int], np.ndarray]:
    """Rank the candidate rows; return chunk indices and scores, best first."""
    if not rows:
        return [], np.array([])
    if retriever in ("dense", "hybrid"):
        sub, dense_scores = top_k(query, doc_matrix[rows], k=len(rows))
        dense_idx = [rows[j] for j in sub]
        if retriever == "dense":
            return dense_idx, dense_scores
    if bm25_row is None:
        raise ValueError(f"retriever {retriever!r} needs BM25 scores")
    row_scores = bm25_row[rows]
    order = np.argsort(-row_scores, kind="stable")
    bm25_idx = [rows[j] for j in order]
    if retriever == "bm25":
        return bm25_idx, row_scores[order]
    fused, fused_scores = rrf([dense_idx, bm25_idx])
    return fused, np.array(fused_scores)


def score(
    questions: list[dict],
    chunks: list[dict],
    doc_matrix: np.ndarray,
    query_matrix: np.ndarray,
    detections: list[Detection] | None = None,
    retriever: str = "dense",
    bm25_matrix: np.ndarray | None = None,
    texts: list[str] | None = None,
    rerank_fn=None,
    pair_tokens_fn=None,
) -> list[dict]:
    """Rank the candidate chunks for every question and compute the metrics."""
    if retriever not in RETRIEVERS:
        raise ValueError(f"unknown retriever {retriever!r}")
    if rerank_fn is not None and (retriever != "dense" or texts is None):
        raise ValueError("reranking needs the dense retriever and the chunk texts")
    if detections is None:
        detections = [None] * len(questions)
    results = []
    for n, (question, query, detection) in enumerate(
        zip(questions, query_matrix, detections, strict=True)
    ):
        rows = candidate_rows(chunks, detection)
        bm25_row = None if bm25_matrix is None else bm25_matrix[n]
        idx, scores = rank_rows(rows, retriever, query, doc_matrix, bm25_row)
        rerank_info = {"rerank_seconds": None, "n_reranked": 0, "max_pair_tokens": None}
        if rerank_fn is not None and idx:
            head = idx[:RERANK_DEPTH]
            head_texts = [texts[i] for i in head]
            start = perf_counter()
            order, scores = rerank(question["question"], head_texts, rerank_fn)
            rerank_info["rerank_seconds"] = perf_counter() - start
            rerank_info["n_reranked"] = len(head)
            idx = [head[j] for j in order] + idx[RERANK_DEPTH:]
            if pair_tokens_fn is not None:
                rerank_info["max_pair_tokens"] = max(
                    pair_tokens_fn(question["question"], t) for t in head_texts
                )
        ranked = [(chunks[i]["kid_id"], chunks[i]["page"]) for i in idx]
        # With --rerank, scores covers only the reranked head of the ranking.
        best = page_scores(ranked[: len(scores)], scores)
        top5 = dedupe(ranked)[:5]
        gold = gold_of(question)
        gold_kids = {kid_id for kid_id, _ in gold}
        match = question.get("evidence_match", "each_kid")
        result = {
            "id": question["id"],
            "type": question["type"],
            "fund_named_by": question["fund_named_by"],
            "hit@1": hit_at_k(ranked, gold, 1, match),
            "hit@5": hit_at_k(ranked, gold, 5, match),
            "rr": reciprocal_rank(ranked, gold, match),
            "recall@5": recall_at_k(ranked, gold, 5, match),
            "top5": top5,
            "top5_scores": [best.get(p) for p in top5],
            "wrong_fund_chunks5": sum(
                kid_id not in gold_kids for kid_id, _ in ranked[:5]
            ),
        }
        if detection is not None:
            result["detected_isins"] = list(detection.isins)
            result["unknown_isins"] = list(detection.unknown_isins)
            result["matched"] = list(detection.matched)
            result["n_candidates"] = len(rows)
        if rerank_fn is not None:
            result.update(rerank_info)
        results.append(result)
    return results


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def summarise(results: list[dict]) -> dict:
    n = len(results)
    summary = {"n": n}
    for key in ("hit@1", "hit@5"):
        count = sum(r[key] for r in results)
        low, high = wilson(count, n)
        summary[key] = {"count": count, "rate": count / n, "wilson95": [low, high]}
    summary["mrr"] = sum(r["rr"] for r in results) / n
    summary["recall@5"] = sum(r["recall@5"] for r in results) / n
    summary["wrong_fund_chunks5_questions"] = sum(
        r["wrong_fund_chunks5"] > 0 for r in results
    )
    single = [r for r in results if r["type"] != "comparison"]
    summary["single_fund"] = {
        "n": len(single),
        "hit@1": sum(r["hit@1"] for r in single),
        "hit@5": sum(r["hit@5"] for r in single),
        "mrr": sum(r["rr"] for r in single) / len(single) if single else None,
    }
    groups = defaultdict(list)
    for r in results:
        groups[r["fund_named_by"]].append(r)
    summary["by_fund_named_by"] = {
        name: {
            "n": len(rs),
            "hit@1": sum(r["hit@1"] for r in rs),
            "hit@5": sum(r["hit@5"] for r in rs),
        }
        for name, rs in sorted(groups.items())
    }
    return summary


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far, in MB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes vs KB


def hf_revision(model: str) -> str | None:
    """Commit hash of the cached Hugging Face model (refs/main), or None."""
    from huggingface_hub.constants import HF_HUB_CACHE

    ref = Path(HF_HUB_CACHE) / f"models--{model.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def git_state() -> dict:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return {"commit": commit, "dirty": bool(dirty)}


def print_report(results: list[dict], summary: dict) -> None:
    for r in results:
        top1 = "{} p{}".format(*r["top5"][0]) if r["top5"] else "none"
        scores = r["top5_scores"]
        s0 = scores[0] if scores else None
        s1 = scores[1] if len(scores) > 1 else None
        score = "-" if s0 is None else f"{s0:.3f}"
        margin = "-" if s0 is None or s1 is None else f"{s0 - s1:.3f}"
        filtered = "filtered" if r.get("detected_isins") else ""
        print(
            f"{r['id']}  {r['fund_named_by']:<10} hit@1 {int(r['hit@1'])}  "
            f"hit@5 {int(r['hit@5'])}  rr {r['rr']:.2f}  top1 {top1}  "
            f"score {score}  margin {margin}  wrong {r['wrong_fund_chunks5']}  "
            f"{filtered}"
        )
    n = summary["n"]
    for key in ("hit@1", "hit@5"):
        s = summary[key]
        low, high = s["wilson95"]
        print(f"{key}: {s['count']}/{n}  (95% Wilson {low:.0%} to {high:.0%})")
    print(f"MRR: {summary['mrr']:.3f}   recall@5: {summary['recall@5']:.3f}")
    single = summary["single_fund"]
    if single["n"]:
        print(
            f"single-fund questions: n={single['n']}  hit@1 {single['hit@1']}  "
            f"hit@5 {single['hit@5']}  MRR {single['mrr']:.3f}"
        )
    print(
        f"questions with a wrong-fund chunk in the top 5 chunks: "
        f"{summary['wrong_fund_chunks5_questions']}/{n}"
    )
    for name, g in summary["by_fund_named_by"].items():
        print(
            f"  named by {name:<10} n={g['n']}  hit@1 {g['hit@1']}  hit@5 {g['hit@5']}"
        )
    rr = summary.get("rerank")
    if rr:
        print(
            f"rerank: median {rr['median_seconds']:.3f} s/question, "
            f"max {rr['max_seconds']:.3f} s, load {rr['load_seconds']:.1f} s, "
            f"longest pair {rr['max_pair_tokens']}/{rr['model_max_tokens']} tokens, "
            f"peak memory {rr['peak_rss_mb_before']:.0f} MB before load, "
            f"{rr['peak_rss_mb_loaded']:.0f} MB after, "
            f"{rr['peak_rss_mb_end']:.0f} MB at end"
        )
        if rr["max_pair_tokens"] > rr["model_max_tokens"]:
            print("warning: some pairs are longer than the model's limit (truncated)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="name of the run file")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="embedding model")
    parser.add_argument("--chunker", choices=sorted(CHUNKERS), default="page")
    parser.add_argument(
        "--header", action="store_true", help="embed fund, ISIN, section before text"
    )
    parser.add_argument(
        "--distractors",
        choices=["test"],
        default=None,
        help="also index the KIDs of this split, as distractors only",
    )
    parser.add_argument(
        "--detect",
        action="store_true",
        help="filter on the share classes detected in the question",
    )
    parser.add_argument("--retriever", choices=RETRIEVERS, default="dense")
    parser.add_argument(
        "--rerank",
        action="store_true",
        help=f"rerank the top {RERANK_DEPTH} chunks with {RERANK_MODEL} (dense only)",
    )
    args = parser.parse_args()
    if args.rerank and args.retriever != "dense":
        parser.error("--rerank works with --retriever dense only")

    run_path = RUNS / f"{args.run}.json"
    if run_path.exists():
        sys.exit(f"{run_path} exists; choose a new run name")
    git = git_state()
    if git["dirty"]:
        print("warning: uncommitted changes; the run file records dirty=true")

    questions = load_questions(QUESTIONS)
    splits = ["dev"] + ([args.distractors] if args.distractors else [])
    kids = [kid for split in splits for kid in load_kids(MANIFEST, split=split)]
    chunks = chunk_kids(kids, args.chunker)
    check_gold_exists(questions, chunks)
    digest = model_digest(args.model)

    texts = [with_header(c) if args.header else c["text"] for c in chunks]
    doc_matrix = embed(texts, "document", model=args.model)
    query_matrix = embed([q["question"] for q in questions], "query", model=args.model)
    detections = None
    if args.detect:
        aliases = load_aliases(ALIASES, MANIFEST)
        known = indexed_isins(MANIFEST, splits)
        detections = [detect(q["question"], aliases, known) for q in questions]
    bm25_matrix = None
    if args.retriever != "dense":
        bm25 = build_bm25(texts)
        bm25_matrix = np.vstack([bm25_scores(bm25, q["question"]) for q in questions])

    rerank_fn = None
    pair_tokens = None
    if args.rerank:
        rss_before = peak_rss_mb()
        start = perf_counter()
        rerank_fn = load_predict(RERANK_MODEL)
        rerank_fn([("warm-up", "warm-up")])  # the first call pays one-off set-up costs
        load_seconds = perf_counter() - start
        rss_loaded = peak_rss_mb()
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL)

        def pair_tokens(question: str, text: str) -> int:
            return len(tokenizer(question, text)["input_ids"])

    results = score(
        questions,
        chunks,
        doc_matrix,
        query_matrix,
        detections,
        args.retriever,
        bm25_matrix,
        texts=texts,
        rerank_fn=rerank_fn,
        pair_tokens_fn=pair_tokens,
    )
    summary = summarise(results)
    if args.rerank:
        timed = [r for r in results if r["rerank_seconds"] is not None]
        seconds = [r["rerank_seconds"] for r in timed]
        summary["rerank"] = {
            "questions_reranked": len(timed),
            "median_seconds": float(np.median(seconds)),
            "max_seconds": max(seconds),
            "load_seconds": load_seconds,
            "max_pair_tokens": max(r["max_pair_tokens"] for r in timed),
            "model_max_tokens": tokenizer.model_max_length,
            "peak_rss_mb_before": rss_before,
            "peak_rss_mb_loaded": rss_loaded,
            "peak_rss_mb_end": peak_rss_mb(),
        }
    print(
        f"retriever {args.retriever}, chunker {args.chunker}, "
        f"header {args.header}, detect {args.detect}, rerank {args.rerank}, "
        f"splits {'+'.join(splits)}, {len(kids)} KIDs, {len(chunks)} chunks"
    )
    print_report(results, summary)

    RUNS.mkdir(parents=True, exist_ok=True)
    config = {
        "embedding_model": args.model,
        "model_digest": digest,
        "chunker": args.chunker,
        "header": args.header,
        "indexed_splits": splits,
        "n_kids": len(kids),
        "n_chunks": len(chunks),
        "questions_sha256": sha256(QUESTIONS),
        "manifest_sha256": sha256(MANIFEST),
    }
    if args.chunker == "fixed":
        config["fixed_size"] = FIXED_SIZE
        config["fixed_overlap"] = FIXED_OVERLAP
    config["detect"] = args.detect
    config["retriever"] = args.retriever
    if args.retriever != "dense":
        config["bm25"] = {
            "bm25s_version": version("bm25s"),
            "k1": BM25_K1,
            "b": BM25_B,
            "method": BM25_METHOD,
            "indexed_text": "header and chunk" if args.header else "chunk",
        }
    if args.retriever == "hybrid":
        config["rrf_k"] = RRF_K
    if args.detect:
        config["aliases_sha256"] = sha256(ALIASES)
    if args.rerank:
        config["rerank"] = {
            "model": RERANK_MODEL,
            "revision": hf_revision(RERANK_MODEL),
            "depth": RERANK_DEPTH,
            "device": RERANK_DEVICE,
            "input_text": "header and chunk" if args.header else "chunk",
            "sentence_transformers_version": version("sentence-transformers"),
            "torch_version": version("torch"),
        }
    run = {
        "run": args.run,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": git,
        "config": config,
        "summary": summary,
        "results": results,
    }
    run_path.write_text(json.dumps(run, indent=2) + "\n")
    print(f"wrote {run_path}")


if __name__ == "__main__":
    main()
