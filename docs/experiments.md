# Experiments

## Step 1: extraction, error analysis on the 8 dev KIDs (week 2, build task 6)

Model `qwen3.5:4b` (`7f3251fa6878`), temperature 0, seed 42, `num_ctx` 8192, `think=False`,
`presence_penalty` 0. 8 dev KIDs, 11 fields each: 88 values and 88 pages per run.
One change per run; every field scored on every run. Misses listed by `scripts/list_misses.py`
from the committed run files in `results/runs/`.

### Runs

| Run | Change | Values | Pages | Commit |
|---|---|---|---|---|
| baseline | schema of 23 Nov | 85/88 | 88/88 | `98b2812` |
| change_a_cost_descriptions | entry/exit: record the seller's maximum | 86/88 | 88/88 | `e88aacf` |
| change_b_fund_name | fund_name includes the share class | 88/88 | 87/88 | `55e4546` |
| change_c_risk_page | risk page: where "N out of 7" is printed | 88/88 | 88/88 | `778ba14` |
| retry_loop | one retry with the validation error | 88/88 | 88/88 | `7337a58` |
| grounding_check | value must be printed on its cited page, one retry | 88/88 | 88/88 | `bfab099` |
| x_tolerance_2 | pdfplumber `x_tolerance=2` | 88/88 | 88/88 | `05192a7` |

### Failures

6 miss rows, 4 distinct failures (two failures persisted across two runs).

| # | KID, field | Symptom | Cause | In runs | Fixed by |
|---|---|---|---|---|---|
| 1 | Carmignac Investissement, `fund_name` | share class dropped | schema description did not ask for the share class | baseline, A | B |
| 2 | Invesco EQQQ, `fund_name` | share class dropped; `(the "Fund")` copied in | as 1 | baseline, A | B |
| 3 | Carmignac Patrimoine, `entry_cost_pct` | 0 instead of 4.0 | schema description did not ask for the seller's "up to 4.00%"; "we do not charge" read as 0 | baseline | A |
| 4 | Invesco EQQQ, `risk_indicator` | right value, page 2 instead of 1 | side effect of change B (a different field); page 2 does not print the sentence | B | C |

Counts by cause: schema description 3; side effect of a change to another field 1;
parser lost it 0; invented value 0; wrong row 0.

### Findings

- All three baseline failures were specification errors: the gold conventions required
  something the schema descriptions did not ask for. The model followed its instructions.
- A change to one field's description moved another field's page (failure 4). This is why
  every field is scored on every change.
- Retry, grounding and `x_tolerance=2` changed nothing on dev: dev was already at 88/88.
  They are guards for cases dev does not contain.
- Dev is saturated (88/88, 95% Wilson interval 96 to 100%) and can no longer measure changes.
  A saturated score also hides fragility: on 23 Nov the Pictet I USD management fee flipped
  between 0.22 and 0.26 after a small description change, and no run here shows it.

### Decision: parser fallback

Trigger (set 20 Nov): Pictet KIDs (shaded tables) clearly worse, or misses tagged "parser
lost it". Result: 0 misses on the three Pictet dev KIDs in all 7 runs; 0 misses tagged
"parser lost it". Trigger not met, so no fallback is built. To watch on the test set:
Pictet TR Atlas uses the same shaded layout.

## Step 2: retrieval baseline (1 Dec 2026)

Run file: `results/retrieval/page_embeddinggemma_v1.json` (script `scripts/eval_retrieval.py`, commit `dbc3377`).
Set-up: one chunk per page, 24 pages of the 8 dev KIDs, `embeddinggemma`, no fund filter, all pages ranked. 20 answerable dev questions; metric conventions in `src/kid_assistant/metrics.py`.

| Metric | Value | 95% Wilson |
|---|---|---|
| hit@1 | 9/20 | 26 to 66% |
| hit@5 | 17/20 | 64 to 95% |
| MRR | 0.630 | |
| recall@5 | 0.850 | |

By how the fund is named (hit@1, hit@5): ISIN 0/5, 3/5; name 2/6, 5/6; short name 3/5, 5/5; none 4/4, 4/4.

The 11 hit@1 misses, by the top-ranked page:
- Wrong fund, named by ISIN: dev-001, 009, 013, 014 (4).
- Wrong fund, share class or same provider: dev-005 (Gold I for P), dev-008 (Patrimoine for Investissement) (2).
- Wrong fund, right topic: dev-011 (Invesco scenarios for iShares World) (1).
- Right fund, page 1 instead of the answer page: dev-007, 012, 016 (3).
- Right fund, costs page instead of scenarios page: dev-010 (1).

Findings:
1. 7 of 11 misses are the wrong fund, including all ISIN misses and 2 of the 3 hit@5 failures (dev-013, 014). No embedding model or chunker can fix these; fund detection with a metadata filter can. Consistent with the embedding comparison of 27 Nov and the five questions of 30 Nov.
2. 3 misses are page 1 winning for the right fund (entity dominance: page 1 is the only page printing the fund's identity). dev-012's gold pages first appear at rank 9.
3. With 20 questions the intervals are wide; chunker comparisons will be read question by question on the same 20, not from totals alone.

## Step 2: chunkers, first comparison (3 Dec 2026)

**Chunkers** (`src/kid_assistant/chunk.py`, tests in `tests/test_chunk.py`):
- `page`: one chunk per page (the baseline).
- `section`: split at the nine mandated KID headings, matched at the start of a line from a fixed list in regulation order. A heading starts a new section only if it comes later in the order than the current one, so headings repeated inside tables (Pictet's "WHAT ARE THE COSTS?" column header on p3) are ignored. All nine headings found, in order, on all 8 dev KIDs (in-sample: the markers were written while looking at these KIDs).
- `fixed`: whole lines packed up to 800 characters, overlap up to 200, never across a page; labelled with the section of the first line.

**Chunk format across page breaks: split at the break, same section key (option C).** Counted first: 6 of 16 page breaks on the dev KIDs fall inside a section (costs on 5 KIDs, risks on Invesco). Rejected: one chunk citing the first page (wrong page for facts on the next page); one chunk with two pages (one ranked item would cover two pages, so chunkers could no longer be compared on the same metric). Cost of C: the second half of a split section loses its heading; the context header is meant to repair that and is measured in the grid. Fallback: if section chunks with the header lose to page chunks on cost questions, revisit in week 5.

**Regression:** moving page loading into `chunk.py` and adding `--chunker` and `--header` reproduced the baseline exactly three times (run files `page_embeddinggemma_v1_refactor`, `_refactor2`, `_refactor3`: identical summary and per-question results).

**Runs** (embeddinggemma, no header, 20 answerable dev questions). No predictions were written before these runs.

| Chunker | Chunks | hit@1 | hit@5 | MRR | Gained vs page | Lost vs page |
|---|---|---|---|---|---|---|
| page | 24 | 9/20 | 17/20 | 0.630 | | |
| section | 78 | 9/20 | 17/20 | 0.622 | dev-010 | dev-002 |
| fixed | 194 | 10/20 | 17/20 | 0.663 | dev-001, 008, 010 | dev-002, 006 |

**Findings**
1. Chunking is not the lever on this set: paired differences are 1 against 1 (section) and 3 against 2 (fixed), within noise at n = 20.
2. One real chunking effect: dev-010 (scenarios) is found once scenarios and costs are separate chunks.
3. dev-002 with section chunks: Carmignac Patrimoine's costs table on p3 is a bare table (no heading, no fund name), and page 1 wins. This is option C's measured cost.
4. Wrong-fund misses are reshuffled, not fixed: near-duplicate chunks of sibling funds score almost equally (fixed: Gold P now beats Gold I on dev-006).
5. No chunker fixes the page-1 pull (dev-007, 012, 016); dev-012, 013, 014 miss the top 5 in all three. Cause: the fund's name and ISIN are printed only in the product section on page 1, so the identifier part of the question can only match that chunk. Re-chunking concentrates the identifier, it does not move it. Fixes: the context header (copy the identity onto every chunk) or the fund filter (select the fund first, embed the question without the identifier).

**Predictions for the header runs (written 3 Dec, before running):**
- dev-007 (Gold P, named by ISIN) will not be fixed at hit@1, but its top 1 changes from Gold P's product chunk to the answer section of Gold P or Gold I: the page-1 pull goes, the share-class confusion stays.
- dev-016 (Pictet money market, no sibling share class in dev) will be fixed.

**Decision:** none yet. Embedding model and chunker are chosen from the grid with the header (Friday).


## Step 2: Chroma against NumPy (4 Dec 2026)

Chroma 1.5.9, cosine space, embeddinggemma, no header, 24 dev questions
(answerable and unanswerable: agreement needs no gold), chunkers page,
section, fixed. Same query and document vectors for both methods.

**Rule (written before the run).** For each question and chunker, map each
method's chunk ranking to (kid_id, page), remove duplicate pages keeping the
first, take the first 5 distinct pages. Identical lists: agree. A difference
that swaps two pages whose scores differ by less than 1e-5: tie swap
(allowed). Page scores must also match within 1e-5 (Chroma stores float32;
seen 1e-6 on 4 Dec). Anything else: unexplained, read case by case.

**Prediction (written before the run).** Page chunks 24/24 identical (no
identical pages across funds). Section and fixed chunks: 0 to 2 tie swaps
each, from text identical in Gold I and Gold P (identical vectors, exact
ties; NumPy keeps index order, Chroma has no tie rule). Unexplained: 0 (at
most 194 chunks, HNSW ef_search 100).

**Result.** `scripts/check_chroma.py`, exit 0: page 24/24 identical
(24 chunks), section 24/24 (78 chunks), fixed 24/24 (194 chunks). No tie
swap, nothing unexplained. Either no exact tie reached a top 5, or Chroma
orders exact ties by insertion; not documented, so the tolerance rule stays.
Chroma is a drop-in replacement for NumPy `top_k` on this set; from here the
grid can run on either.

Facts about Chroma 1.5.9 found by hand (`kid-scratch/chroma_first.py`):
scores match NumPy to about 1e-6 (float32 storage); `None` metadata is
rejected with a TypeError that does not name the key (index.py drops None
keys); `add` with existing ids is ignored silently (rebuild = delete and
recreate; `upsert` would leave orphans); a filter removes candidates but never
changes scores; `n_results` larger than the matches returns what exists; a
misspelt metadata key returns zero results with no error (one `isin_filter`
function, warning on an empty result); `get` is flat, has no distances, and
its order is not guaranteed; `:` is not allowed in a collection name.
