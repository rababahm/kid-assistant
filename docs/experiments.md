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

## Step 2: the grid, with the context header (4 Dec 2026)

20 answerable dev questions, 8 dev KIDs. Header: "Fund: <fund> <share class> |
ISIN: <isin> | Section: <title>" prepended to each chunk before embedding only.
Reduced grid: the header won 7 to 0 for embeddinggemma on page chunks, so the
no-header cells for nomic and qwen3-embedding were not run; the two other
models were run only in the best embeddinggemma configuration, to check
whether a different model loses there.

| Model | Chunker | Header | hit@1 | hit@5 | MRR | ISIN hit@1 | Run file commit |
|---|---|---|---|---|---|---|---|
| embeddinggemma | page | no | 9/20 | 17/20 | 0.630 | 0/5 | `b79bebb` |
| embeddinggemma | section | no | 9/20 | 17/20 | 0.622 | | `ec0baac` |
| embeddinggemma | fixed | no | 10/20 | 17/20 | 0.663 | | `0e1ccdd` |
| embeddinggemma | page | yes | 16/20 | 20/20 | 0.892 | 4/5 | `78c0fc3` |
| embeddinggemma | section | yes | 16/20 | 20/20 | 0.892 | 4/5 | `823c1a9` |
| embeddinggemma | fixed | yes | 20/20 | 20/20 | 1.000 | 5/5 | `c9e50e7` |
| nomic-embed-text | fixed | yes | 15/20 | 20/20 | 0.842 | 2/5 | `eeaf40e` |
| qwen3-embedding:0.6b | fixed | yes | 13/20 | 19/20 | 0.787 | 1/5 | `1b614d3` |

**Paired comparisons (hit@1, gained / lost).** Header on page chunks: +7 / -0
(sign test p about 0.016). Fixed+header against the no-header page baseline:
+11 / -0 (p about 0.001). Section+header against page+header: +4 / -4, with
no question in common among the misses (dev-008, 012, 014, 016 against
dev-005, 010, 013, 020): equal totals, different errors. Fixed+header against
page+header +4 / -0, against section+header +4 / -0. nomic against
embeddinggemma (fixed+header) +0 / -5 (p about 0.06); qwen3-embedding +0 / -7
(p about 0.016).

**Predictions against results.** dev-007 (written 3 Dec: not fixed by the
header) was fixed on page chunks: the ISIN in the header matches the ISIN in
the question exactly, which the share-class name never did. dev-016 (written
3 Dec: fixed) still missed on page chunks (page 1 keeps an extra copy of the
name) but was fixed on section and fixed chunks.

**Findings.** The header is the largest lever measured so far. Small chunks
gain most from it: the header is a larger share of each chunk's text and the
name printed on page 1 no longer weighs on a whole page. Model differences
concentrate on ISIN questions (embeddinggemma 5/5, nomic 2/5, qwen 1/5); on
questions that name the fund, nomic equals embeddinggemma (6/6), consistent
with its 10/10 on the name-only questions of 27 Nov. Hypothesis, not tested:
the models tokenise ISIN strings differently.

**Limits.** In-sample: the header was designed after reading these misses and
the dev questions mostly name the fund as the header does; 800/200 was set
once, not tuned. Saturated: at 20/20 this set can show that another
configuration is worse, never that it is better. 8 KIDs in the index; the
20-KID index (task 7) adds same-provider siblings and is the harder check.


## Step 2: retrieval on the 20-KID index (task 7)

**Rule, written before the run (6 Dec 2026)**

- Index: chunks of all 20 English KIDs (8 dev, 12 test). French KIDs excluded.
- Questions: the 24 dev questions only; metrics on the 20 answerable ones, as in every earlier run. No test question exists yet.
- The 12 test KIDs are distractors only. Their chunks may appear in rankings and miss lists. No change to chunker, header, embedding model or settings is made because of test-KID content alone. A fix prompted by a test KID is kept only if it is also justified on dev, and it is disclosed here (same policy as `x_tolerance=2`).
- Order of runs: fixed+header with embeddinggemma first. Page+header and section+header only if fixed+header falls below 20/20.
- Run file: records which splits were indexed, in addition to the manifest hash already recorded.
- No-fund questions checked against the 12 test KIDs before the run (`find_text.py`, keywords nasdaq, physical, month, treasury, government; tool first checked on Invesco, case-insensitive): no test KID answers dev-003, 018, 019 or 020. Hits were replication wording ("physical acquisition of securities", Vanguard x4, VanEck), "monthly" scenario updates and a notice period (SPDR, VanEck, Atlas), and broad government debt (Vanguard Global Aggregate "maturities greater than one year", LO, Mirabaud Flexible). Closest distractors: VanEck Gold Miners for dev-018, Vanguard Global Aggregate for dev-020. Limit: a paraphrase using none of these words would be missed.
- Prediction (fixed+header, hit@1 of 20): 16, because the new KIDs add close siblings for four dev questions: dev-019 (LO money market, "1 week" against "1 month"), dev-016 (LO Short-Term Money Market, near-identical name and bankruptcy wording), dev-004 and dev-011 (SPDR MSCI World Small Cap and Vanguard FTSE All-World against the iShares MSCI World). ISIN and Carmignac questions expected to hold. Expected misses from a per-question risk sum: 4.35.
- Status: a development result. The questions are dev, and the configuration was chosen on them.

**Result (run `fixed_embeddinggemma_header_20kids_v1`, commit `5686366`; code `49bd23d`, `122bacf`)**

- 20 KIDs, 483 fixed chunks with header, embeddinggemma: hit@1 20/20 (95% Wilson 84 to 100%), hit@5 20/20, MRR 1.000. Prediction 16: wrong; none of the four flagged questions failed.
- Infrastructure: the first attempt failed before any result (Ollama `/tokenize` EOF on one request of 483 texts). Every text embeds alone; 194 texts in one request always worked; root cause not found. `embed()` now sends batches of 64 and checks the vector count per batch. Regression reruns on 8 KIDs identical after each change (`ba58aff`, `d8f6d22`).
- Per the rule, page+header and section+header were not run.
- Near misses (test-KID pages in the top 5; ranks only, run files hold no scores): 12 of 20 questions (prediction "around 10", not a single number). By how the fund is named: ISIN 5/5, none 3/4, name 2/6, short name 2/5. A test KID at rank 2 on five questions, all the right section of the wrong fund: dev-001 (LO money market p2, holding period), dev-004 (SPDR MSCI World Small Cap p1, objective), dev-013 (Vanguard Global Aggregate p2, risk), dev-014 (Vanguard EUR Corporate p3, costs), dev-019 (iShares SMI p3, holding period).
- Flagged siblings: dev-016 and dev-017 had no test KID in the top 5; dev-011 SPDR at rank 3; dev-019's closest rival was iShares SMI, not LO (rank 4).
- Ties: dev chunks are indexed before test chunks, so an exact tie would go to dev; no exact tie is expected between chunks with different headers.
- Conclusion: the configuration chosen on 8 KIDs holds on 20. Margins are thinnest on ISIN questions, which supports the ISIN filter of week 4 task 4. Still in-sample and saturated: this set cannot rank configurations above 20/20.

## Step 2: answers with citations (week 4, tasks 1 to 3, 9 Dec 2026)

**Set-up.** `scripts/try_answer.py` (commits `591bcf6`, `c528ec3`). Retrieval: the
product index (`fixed__embeddinggemma__header`, 20 KIDs), top 5 chunks, no fund
filter. Generation: `qwen3.5:4b` with the extraction options (temperature 0, seed 42,
`num_ctx` 8192, `presence_penalty` 0, `think=False`). Prompt: fixed rules in the
system message; one `<document index="n">` block per chunk, with a `<source>` line
(fund, share class, ISIN, page, from the manifest) and the chunk text; the question
last. 24 dev questions (20 answerable, 4 unanswerable), one run each. Answers judged
by eye against `reference_answer`; no judge yet. The output files are in the scratch
folder, not committed.

### Order test (dev-005)

Gold P (correct, USD 642) and Gold I (USD 627) tables both in the context.
Prediction: the answer gives both values. Wrong: USD 642 citing the P block, with P
first and with I first (`--swap`). In the swapped run a second citation pointed to
block 4 (Gold P, page 3, the entry-costs chunk) with a quote that is not in that
block.

### Task 1: free-text answers

- Answerable: the right fact 20/20. Two answers add an error around it: dev-002 reads
  "Up to 400 EUR" (the cost on the KID's example investment) as a cap; dev-007 opens
  "No, there is no entry charge" against the reference "Up to 5.00%". No answer from
  the wrong fund (dev-008 cited the three Carmignac Investissement blocks and none of
  the two Patrimoine blocks), no invented fact.
- Unanswerable: 4/4 refused in substance (dev-023 did not answer from the Vanguard
  emerging-markets fund); the exact sentence alone 2/4 (dev-023 adds an explanation,
  dev-024 a citation).
- Citations: 37, each checked against the block it names (`kid-scratch/check_quotes.py`;
  prediction 20 exact): exact 19; equal after collapsing whitespace 8; found only in
  another block 4 (all the same fund and page: overlapping chunks); words in order with
  gaps 2; not found 4.

Failure types:
1. Quotes spanning a line break (8 of 37): a strict substring check would reject them.
2. Quotes rebuilt across interleaved columns or table rows (dev-003, 007, 009).
3. Citation attached to another chunk of the right page (4).
4. Exact quotes that support nothing: dev-009 `"operating costs year."` is a real
   pdfplumber line.
5. Table misread (dev-002).
6. Answer framed against the reference (dev-007; a rubric case for week 7).
7. Refusal with extra text (2 of 4).
8. Over-citation of one line (dev-018 five times) and the length rule ignored
   (dev-008, dev-015).

### Task 2: structured answer and citation check

Design (`src/kid_assistant/answer.py`, `tests/test_answer.py`, commit `257f780`):
- Schema `Answer`: `citations` (block, quote), `found`, `answer`, in that order, so the
  quotes are generated before the decision and the answer.
- The model cites a block number. Page, ISIN and fund come from the chunk's metadata,
  never from the model. This departs from the plan's `(isin, page, quote)`: the model
  numbered blocks reliably in task 1, and a reported page can then never be invented.
- `check_answer`: a citation survives only if its quote is in the text of the block it
  names, after collapsing whitespace. Chunk level, not page level: a quote that exists
  in another chunk of the same page is dropped. `found` false, an answer equal to the
  refusal, or no surviving citation give exactly the refusal sentence. Dropped
  citations are kept with their reason.
- 14 tests; `test_quote_from_another_block_is_dropped` is the dev-005 swapped case.
  Seen live on dev-005: the block-4 citation was dropped, the answer kept.

Free text against structured (two designs, not one variable: the output format,
rules 3 to 5 and the schema text in the prompt changed together; dev-005 prompt
1,552 to 1,850 tokens):

| | Free text | Structured with check |
|---|---|---|
| Unanswerable, exact refusal | 2/4 | 4/4 |
| Answerable ending as the refusal | 2/20 (check applied by hand) | 5/20 |
| Answers from the wrong fund | 0 | 0 |
| Citations dropped | | 10 of 36 |

The 5 false refusals all had the right fact. The quotes were cleaned versions of the
parsed text: dev-008 drops the stray "15 EUR" the interleaved table puts inside the
sentence (task 1's quote kept it and passed); dev-017 adds the label "Intended retail
investor:"; dev-009 joins a label and a rate printed on different lines in another
order; dev-007 is stitched across the entry-costs row; dev-003 crosses Invesco's two
columns.

Not caught by any check: dev-018 says "All five share classes" (two are in the set):
the check verifies quotes, not the answer text. dev-014 kept an exact but irrelevant
quote ("Annual cost impact (*) 0.3 % 0.4 % each year").

### Task 3: refusal

**Quote-matching rule.** The same 24 structured replies re-scored offline
(`kid-scratch/rescore_answers.py`, no model calls; rule A reproduces the live run).
Predictions: B 4, C 2.

| Rule | Answerable refused | Unanswerable answered | Citations kept | Dropped |
|---|---|---|---|---|
| A: substring after collapsing whitespace | 5/20 | 0/4 | 26 | 10 |
| B: words in order, at most 3 extra words | 4/20 | 0/4 | 27 | 9 |
| C: words in order, at most 8 extra words | 3/20 | 0/4 | 28 | 8 |

B and C rescue dev-008 (2 extra words) and C also dev-007 (6); both quotes support
their answers. **Decision: A.** A gappy rule accepts a quote that leaves words out of
the text: without "not", "do charge an entry fee" matches "do not charge an entry
fee" with 1 extra word and reverses the fact. The gain is 1 or 2 of 20 against that
risk, which this set cannot measure (no such quote occurred). The other false
refusals (dev-003, 009, 017) are not matching problems. Candidate fix, to be
measured: one retry naming the quote that failed.

**Refusal counts (rule A, the plan's measurement):** refused when it should answer
5/20 (all caused by the quote check, none by `found`); answered when it should refuse
0/4.

**Retrieval-score gate.** Top-1 scores from the same runs: answerable 0.413 to 0.750,
unanswerable 0.522 to 0.666. 12 answerable questions score below the highest
unanswerable one (dev-024, the advice question, 0.666; dev-002 ties); prediction 0.
A threshold catching only the lowest unanswerable question (dev-021, 0.522) would
refuse 5 answerable ones. **Decision: no gate.** The score measures how close the
topic is, not whether the answer is present; the gate cannot improve 0/4 and would
add at least 5 false refusals. Revisit if the week 6 question set shows `found`
letting unanswerable questions through.

**Limits.** 24 dev questions, one run each; answers judged by eye; 4 unanswerable
questions only; the prompt was written after the dev questions; scratch output files
are not committed (traces in task 6 will be).

## Step 2: fund disambiguation (week 4, task 4, 15 Dec 2026)

### Scores in run files (proposal 1)

`scripts/eval_retrieval.py` (`6325077`) stores, next to `top5`, each page's score
(`top5_scores`: the score of its best chunk, which is its first occurrence in the
ranking) and prints the top-1 margin over rank 2.

Regression rerun of `fixed_embeddinggemma_header_20kids_v1` as
`..._v1_scores` (`7a894e9`): summary and config identical; per-question results
identical apart from the new key, except dev-015, where ranks 4 and 5 swapped
(Vanguard All-World p3 and Invesco p2, gap 7.7e-5, above the 1e-5 tie tolerance of
4 Dec). A repeat run the same day (`..._v1_scores_rep`, `e2cbd75`) was bit-identical
(maximum score difference 0.0). Ollama is now 0.40.21 (0.40.16 on 18 Nov; the Mac
app updates itself); the model digest is unchanged. Most likely cause: the runtime
update changed the vectors slightly. Not proved, because the update date is unknown.
Consequences: runs on one setup are deterministic; across versions, differences of
about 1e-4 are far below the margins compared here; run files and traces should
record the Ollama server version (task 6). The digest check in `kid search` catches
changed weights, not a changed runtime.

Predictions: keys that differ "run, date, git, summary, results, config perhaps"
(summary and config did not differ); `top5` identical "yes" (wrong on dev-015);
dev-005 margin 0.003 (0.006).

Margins before any filter, the four smallest: dev-018 0.002 (Gold I against Gold P
page 1, both correct under `"any"`), dev-005 0.006 (Gold P against Gold I), dev-006
0.012 (Gold I against Gold P), dev-008 0.014 (Carmignac Investissement against
Patrimoine). ISIN questions have the lowest top scores (0.41 to 0.48) but margins of
0.05 to 0.08: the risk sits with share classes, not identifiers.

### Detection

`src/kid_assistant/funds.py` and `tests/test_funds.py` (`503bd10`); aliases in
`data/aliases.csv` (`125eaed`).

- **ISINs** by pattern (`[A-Z]{2}[A-Z0-9]{9}[0-9]`, as typed). A known ISIN filters;
  a well-formed ISIN not in the index is reported in `unknown_isins`, so the caller can
  refuse without a model call (option (a), searching everything, would most likely
  return the right section of another fund). On dev: 5/5 ISIN questions found, no
  match on the other 19.
- **An ISIN names a share class, not a document:** `FR0010135103` maps to the English
  and the French Carmignac Patrimoine KIDs. Harmless while French KIDs are not
  indexed; the detector returns ISINs and the index decides which documents carry
  them. If French KIDs are indexed (week 5 stretch), language needs its own filter key.
- **Names by alias:** 97 rows (`kid_id, alias`, lowercase, single spaces) for the 20
  English KIDs, in a file of their own so the manifest keeps recording provenance only.
  Every alias contains a brand word or the ticker `eqqq`, so descriptions such as
  "Nasdaq-100" or "physical gold" never filter (a test enforces it); never a brand
  alone; class aliases only where the set holds several classes (Gold I/P, Mirabaud
  Flexible AH/NH), plus aliases shared by both classes. Matching on the lowercased
  question, as whole words with `(?<!\w)` and `(?!\w)` (`\b` fails after an alias
  ending in ")" followed by "?"). A match lying inside a longer match is dropped:
  "pictet gold p usd" beats "pictet gold", and two separately named funds both stay.
  Nothing found: no filter.
- **Rejected:** fuzzy similarity over full names (a threshold tuned on 11 questions,
  while one letter, P against I, decides the class) and asking the LLM (an extra model
  call that can itself pick the sibling).
- **Disclosure:** four dev aliases come from dev question wording ("pictet gold",
  "ishares world", "pictet usd money market", "invesco nasdaq-100"). Test aliases were
  written from manifest names only and reviewed against nothing else, before any test
  question exists (`125eaed` predates week 6). Detection on the test questions in
  week 8 is therefore an out-of-sample measurement; the dev numbers below are not.
- **Tests:** 20, written first (collection `ImportError` seen before the module
  existed). Checked against three planted bugs before handing over: without the
  span-drop rule 3 tests fail, with `\b` 1, with a plain substring 1.
- **Detection on the 24 dev questions (in-sample):** named answerable questions 16/16
  exact, both Gold share classes included; no-fund questions 4/4 empty; dev-021, 022,
  024 detect a fund in the set (correct: the fund exists, the answer does not);
  dev-023 (Amundi) detects nothing. Limit: a fund named but not in the set cannot be
  detected by aliases; it falls through to no filter, and the refusal then depends on
  `found` and the citation check (4/4 on 9 Dec).

### Effect on retrieval

hit@1 is 20/20 without a filter, so it cannot show the effect. New count
`wrong_fund_chunks5` (`5e4b650`): chunks from a fund not in the gold among the first 5
chunks of the ranking, which is what the generator sees. A first version counted top-5
*pages*: with 3 pages per KID that count is at least 2 by construction on every
single-fund question (19/20). That run was deleted before commit; the metric, not the
result, was wrong.

| Run | Filter | hit@1 | MRR | Questions with a wrong-fund chunk in the top 5 | Wrong-fund chunks of 100 | Commit |
|---|---|---|---|---|---|---|
| `fixed_embeddinggemma_header_20kids_nodetect` | none | 20/20 | 1.000 | 13/20 | 22 | `82b5154` |
| `fixed_embeddinggemma_header_20kids_detect` | `--detect` | 20/20 | 1.000 | 1/20 | 3 | `d383346` |

The `nodetect` run is identical to `..._v1_scores` apart from the new key (checked
before commit). Worst cases without the filter: dev-011 and dev-019, 3 of 5; the
share-class and same-provider questions dev-005 to 008, 2 of 5 each. With the filter
the only remaining case is dev-019 (3 of 5): it names no fund, so it is unfiltered and
keeps its baseline ranking. No predictions were written for these two runs (the
numbers 6 and 3 were written for the discarded page count).

**Findings**
1. A saturated hit@1 hid that 13 of 20 prompts would carry another fund's text, mostly
   sibling share classes and same-provider funds. Detection plus the ISIN filter
   removes it on every question that names a fund.
2. A question that names no fund (dev-019) cannot be helped by a name-based filter.
3. In-sample and saturated: dev aliases partly come from these questions. The
   measurement that counts is detection and wrong-fund chunks on the test questions in
   week 8.

**Not yet done:** `try_answer.py` and `kid search` do not use detection yet; `kid ask`
(task 6) will.

## Step 2: dense, BM25 and hybrid retrieval (week 4, task 5, 15 Dec 2026)

### Questions for the comparison (proposal 2)

With the fund filter, dense retrieval was at 20/20 on dev-001 to dev-024, so a keyword
or hybrid retriever could only tie. Six dev questions were added first (dev-025 to
dev-030, `171f0f8`, dev-027 moved to its 3-year cell in `d30fdbc`), bringing dev to the
30 the plan sets for week 6: two no-fund questions on rare keywords (CoCos; ICE BofA and
€STR), two table cells, one misspelt name ("Patrimonie"), and the first comparison. How
they were found, the uniqueness checks and their bias toward keyword retrieval are
disclosed in `questions/README.md`. Unanswerable questions stay at 4 (6 planned).

Dense on the 26 answerable questions (`5a555bf` no filter, `c25115d` with `--detect`):
hit@1 24/26, hit@5 26/26, MRR 0.955 in both. The two misses:
- dev-030 (comparison) is not a retrieval miss: under rule A a comparison is covered
  only when both funds are retrieved, so hit@1 is 0 by construction and the best
  reciprocal rank is 0.5, which dense reached (Invesco p2, then iShares p3). From here
  comparisons are reported apart; `eval_retrieval.py` adds a "single-fund" summary
  (`0d4ae67`).
- dev-026: Pictet TR Atlas p1 (test KID, also prints "€STR") beats the gold
  Carmignac Patrimoine p1 by 0.004; gold at rank 3.

Also seen: dev-029 (misspelt name, unfiltered) at rank 1 with a margin of 0.064 and no
wrong-fund chunk; the embedding tolerates the typo. Predictions for the six (written
before the run, sent with the output): 025 yes, 026 no, 027 no, 028 yes, 029 yes,
030 no; 5 of 6 right (dev-027 was found).

### BM25 and fusion

- `bm25s` 0.3.17 (`52def85`; depends only on NumPy, 14 lines of `uv.lock`), defaults
  written out in `src/kid_assistant/lexical.py` (`da3ea5b`): k1 1.5, b 0.75, Lucene
  IDF. Built in memory on every run from the texts the embedding model sees (header
  plus chunk text): no second index on disk to fall out of step with Chroma.
- Tokeniser (bm25s default, pinned in tests): lowercase, two or more word characters,
  English stopwords. "€STR" becomes `str`, "1-3yr" `3yr`, "0.20%" `20`, "NASDAQ-100"
  `nasdaq` and `100`; an ISIN stays one token. A question with no indexable token makes
  `bm25s` raise `IndexError`; the wrapper returns zeros instead (tested).
- By hand first: a toy BM25 in NumPy on four sentences shaped like dev-026's
  competitors (`kid-scratch/bm25_toy.py`) put Patrimoine first and Atlas last, and
  showed BM25's own failure: Vanguard second on "global government", a description,
  not an index name.
- Header or not, on the real 483 chunks (`kid-scratch/bm25_first.py`, no filter):

  | Question | BM25 with header | BM25 text only |
  |---|---|---|
  | dev-013 (ISIN) | rank 1 | rank 6 |
  | dev-025 (CoCos) | rank 1 | rank 1 |
  | dev-026 (BofA, €STR) | rank 1 | rank 1 |
  | dev-029 ("Patrimonie") | rank 2 | rank 30 |

  ISINs and fund names are printed only on page 1, so without the header they reach
  BM25 only there. Decision: BM25 indexes the header plus the chunk text (4 questions,
  in-sample).
- Reciprocal rank fusion, `src/kid_assistant/fusion.py` (`514daee`): sum of
  1 / (60 + rank) over the rankings, ties kept in order of first appearance; the dense
  ranking is passed first, so an exact tie keeps dense order. 12 tests written first;
  three planted bugs caught.
- `eval_retrieval.py --retriever dense|bm25|hybrid` (`0d4ae67`): the fund filter
  applies before ranking in all three. Regression: dense with `--detect` reproduced
  `c25115d` exactly (`8e9317d`).

### Results

26 answerable dev questions, 20-KID index, fixed chunks with header. Run files
`fixed_embeddinggemma_header_20kids_q30_{detect,nodetect}_{dense,bm25,hybrid}`, each
committed alone (pushed at `fd724b2`). Predictions (with `--detect`, single-fund hit@1):
BM25 20, hybrid 22.

| Retriever | Fund filter | Single-fund hit@1 (25) | hit@5 | MRR | Questions with a wrong-fund chunk in the top 5 (26) |
|---|---|---|---|---|---|
| dense | `--detect` | 24 | 25 | 0.973 | 3 |
| BM25 | `--detect` | 21 | 25 | 0.913 | 6 |
| hybrid | `--detect` | 23 | 25 | 0.953 | 5 |
| dense | none | 24 | 25 | 0.973 | 15 |
| BM25 | none | 20 | 25 | 0.887 | 20 |
| hybrid | none | 22 | 25 | 0.933 | 17 |

Questions where the three differ (reciprocal rank, `--detect`):

| Question | dense | BM25 | hybrid | Reading |
|---|---|---|---|---|
| dev-004, 012, 029 | 1.00 | 0.50 | 1.00 | BM25 alone picks another page or the sibling; fusion recovers |
| dev-016 | 1.00 | 0.33 | 0.50 | "goes bankrupt" against "unable to pay out": BM25 pulls hybrid to page 1 |
| dev-026 | 0.33 | 1.00 | 0.33 | BM25 alone fixes it; hybrid keeps Atlas first |
| dev-030 | 0.50 | 0.20 | 0.25 | comparison; all cover both funds |

Paired, hybrid against dense: +0 / -1 (dev-016 lost, dev-026 not fixed).

Why dev-026 is not fixed: fusion works on chunk rankings, not pages, and k = 60
flattens the top. Atlas p1, Vanguard Global Aggregate p1 and Patrimoine p1 end within
about 1e-4 of each other at 0.0320; dense's preference decides. A worked example
written earlier the same day used page ranks (dense 3, BM25 1) and predicted
Patrimoine first: the wrong level.

### Decision: hybrid dropped; dense with the fund filter stays

The plan's rule is to keep hybrid only if the numbers improve; they do not. Dense
already handles identifiers through the header (ISIN questions 5/5) and sibling share
classes through the filter. BM25's one gain is rare-word questions that name no fund,
and fusion at k = 60 dilutes it. k and fusion weights were not tuned: fitting them to
26 dev questions after seeing the one question they should fix would be overfitting.
`lexical.py`, `fusion.py` and `--retriever` stay in the code, so the comparison can be
rerun on the test questions in week 8.

**Limits.** 26 questions; a difference of one question is noise, so the decision rests
on "no evidence of a gain, and extra complexity", not on hybrid being proven worse. Two
of the six new questions were built for keyword retrieval and one against it. In-sample.

## Step 2: `kid ask` end to end (week 4, task 6, 16 Dec 2026)

**Pipeline** (`src/kid_assistant/ask.py`, `cli.py`; commits `8759e02` to `814fd08`).
`funds.detect` first; an ISIN not in the index gives the fixed refusal without any
model call. Then dense search filtered on the detected ISINs (no filter when none is
detected), top 5 chunks, the structured `Answer` with the prompt of 9 Dec, and
`check_answer` (rule A). The prompt moved from `scripts/try_answer.py` into `ask.py`
as a pure move: `try_answer.py dev-005`, free text and structured, gave identical
output before and after (timing line excluded); so did the move of `top_chunks` into
`index.py` (`1cf1eab`). Tests: `tests/test_ask.py` (11) and 7 new tests in
`tests/test_kid_command.py`, each file checked against planted bugs (no filter, no
unknown-ISIN guard, reversed chunk order, answer used without the check, trace
opened for writing instead of appending, dropped citations on stdout).

**Trace.** One JSON line per call in `traces/ask.jsonl` (ignored by Git): question,
detection, retrieved chunks (kid_id, ISIN, page, section, score), the user message,
the raw reply, the checked answer with dropped citations and their reasons, error,
token counts, timings, and the configuration: both model digests, options,
collection, k, retriever, matching rule, sha256 of the system prompt, Ollama server
version (`/api/version`) and git commit.

**Regression on dev-001 to dev-024** (`kid-scratch/ask_dev24.py`, one run, compared
with the structured run of 9 Dec, which had no fund filter; Ollama 0.40.21).

- Prediction, said before the run (no single number, so it does not count): refusals
  stay refusals; a few answers may become refusals; no refusal becomes an answer.
  Held.
- Outcome changed on 1 of 24: dev-015 (Invesco complaints), answered on 9 Dec,
  refused now. The other 23 kept their outcome; dev-003 names no fund, so its prompt
  was identical, and so was its outcome.
- Development numbers with the filter: answerable questions refused 6/20 (5/20 on
  9 Dec), unanswerable questions answered 0/4. No answer from the wrong fund (by eye).

**dev-015.** The right block (Invesco p3, rank 1) and a supporting quote, but the
model left out the list marker "(2)" (`...invesco.com; and/or You may send...`), so
the quote is not a substring of the block. Confound check: the 9 Dec path
(`try_answer.py dev-015 --structured`, no filter) on today's Ollama answered, and
its quote kept "(2)" (expected: answered). So the flip comes from the filter's
change of context, not from the runtime update. Temperature 0 makes the reply
deterministic for a given prompt, not stable when the prompt changes.

**Findings**
1. All 6 false refusals are quote problems, none is retrieval: the citation check is
   now the main source of false refusals. Candidates, not measured: one retry naming
   the failed quote; stripping list markers such as "(2)" before matching (unlike a
   gappy rule, this cannot drop a "not"); rule B. To be measured together, on the 30
   dev questions, before and after.
2. The check verifies quotes, not the answer text. dev-005 adds a cost breakdown that
   does not add up (entry up to USD 500, management USD 37, transaction USD 4, against
   a total of USD 642; the USD 4 is not cited); dev-018 still says "All five share
   classes". Faithfulness cases for week 7.

**Limits.** One run per question; answers judged by eye; 24 questions, 4 unanswerable.

## Step 2: reranking with a cross-encoder (week 5 task 1, Mon 21 Dec 2026)

**Question.** Does a cross-encoder that rescores the dense top 20 chunks improve retrieval enough to earn its cost?

**Set-up.**
- Model: `cross-encoder/ms-marco-MiniLM-L6-v2` (22M parameters, trained on MS MARCO: Bing queries against web passages; English), on the CPU (the step 4 container cannot use the Apple GPU). sentence-transformers 6.3.0, torch 2.16.0, transformers 5.27.1. Model revision recorded in the run file.
- Installed in an optional dependency group, `rerank` (`2dded59`): about 760 MB added to `.venv` (543 MB to 1.3 GB), 843 lines of `uv.lock`. Neither the default `uv sync` nor CI installs it.
- `src/kid_assistant/rerank.py` (`1500776`, device `80f87db`): `rerank(question, texts, predict_fn) -> (indices, scores)`, best first, ties in input order, the scorer passed in (tests use a fake; 6 tests); `sentence_transformers` is imported inside `load_predict`, so the package imports without the group.
- `scripts/eval_retrieval.py --rerank` (`ec77cc5`, completed by `80f87db`): fund filter, dense ranking, the first 20 chunks rescored on the same texts the embedding model sees (header plus chunk), the rest kept in dense order, then pages de-duplicated and scored as before. `ec77cc5` alone could not run (it imported a constant added only in `80f87db`); no test imports the scripts.
- Same configuration as the dense run of 15 Dec: fixed chunks with the header, embeddinggemma, 20 KIDs (test KIDs as distractors), fund detection, 26 answerable dev questions (25 single-fund, 1 comparison).
- Regression first: dense without `--rerank` after the code change is identical to `fixed_embeddinggemma_header_20kids_q30_detect_dense` except date, git and run (`ab3a9ee`; prediction: identical).

**Toy check before the run** (`kid-scratch/rerank_toy.py`, four invented passages). Scores are raw logits (`activation Identity()`, -0.87 to 8.28), not 0 to 1: only their order is used. Two passages with identical text and different fund names in the header differed by 2.5: the model reads the header, so the reranker input is header plus chunk. Predictions (top passage, score range, gap below 1.0): all three wrong.

**Predictions for the run** (written before it): single-fund hit@1 24/25, median 0.10 s per question, +400 MB at load.

**Result** (`fixed_embeddinggemma_header_20kids_q30_detect_dense_rerank`, `53fb373`):

| | Dense | Dense + rerank |
|---|---|---|
| Single-fund hit@1 (of 25) | 24 | 25 |
| Single-fund MRR | 0.973 | 1.000 |
| No-fund questions, hit@1 (of 6) | 5 | 6 |
| Questions with a wrong-fund chunk in the top 5 chunks (of 26) | 3 | 4 |
| Rerank time per question | | median 0.206 s, max 0.238 s |
| Load (once, with a warm-up call) | | 4.5 s |
| Peak memory of the process | 134 MB | 474 MB after load, 865 MB at the end |
| Longest (question, chunk) pair | | 268 of 512 tokens (nothing truncated) |
| Install size | | +760 MB |

Predictions against results: hit@1 25, not 24; median 0.21 s, not 0.10; +340 MB at load, close to 400, but the peak grew to about +730 MB during reranking, which no prediction covered.

**What changed, question by question** (all on questions without a fund filter):
- dev-026 (no fund, ICE BofA and €STR): gold from rank 3 to rank 1. The one hit@1 gain; dense had Atlas first by 0.004.
- dev-025 (no fund, CoCos): wrong-fund chunks in the top 5, 3 to 2.
- dev-029 ("Patrimonie", misspelt, so no filter): wrong-fund chunks 0 to 1; top 1 still right.
- dev-030 (comparison): reciprocal rank 0.5 to 0.33 (the second fund from distinct rank 2 to 3); both funds still in the top 5.
- On filtered questions the reranker only reorders chunks of the right fund, so hit@1 cannot move there. The top 5 pages changed on 12 of 26 questions; the total number of wrong-fund chunks is unchanged.

**Findings.**
- Retrieval gain: +1 / -0 paired against dense, one discordant question, not distinguishable from noise; dev is in-sample and saturated (dense was at 24/25, so +1 was the ceiling).
- The gain is where dense is weakest: no-fund questions, where the cross-encoder reads question and header together.
- Time is negligible next to 15 to 18 s of generation. Memory is the real cost on an 8 GB Mac: about 0.7 GB at peak next to qwen3.5:4b's 4.1 to 4.7 GB, plus torch in the Docker image (week 10).
- The generator's input changes on 12 of 26 questions, and its effect on answers is not measured. The main open failure, 6/20 false refusals from the quote check, depends on which chunks are in the top 5.

**Decision: deferred to task 3, under a rule written now (before any answer run).**
- `kid ask` gets a `--rerank` flag, off by default (default install, CI and Docker stay without torch).
- In task 3, `kid ask` is run on the 30 dev questions with and without `--rerank`, alongside the quote-check fixes.
- Adopt the reranker only if false refusals go down, no new wrong or wrong-fund answer appears, and `kid ask` does not swap (peak memory with qwen loaded stays under about 7 GB). Otherwise: not in the product; code and the optional group kept, result recorded as above.
- `BAAI/bge-reranker-v2-m3` (0.6B parameters, about 1.2 GB) not tried: too large next to the generation model on 8 GB, and MiniLM already reached the dev ceiling.

## Step 2: error analysis of the answers by stage (week 5 task 2, Mon 21 Dec 2026)

**Set-up.** `kid ask` (unchanged since `814fd08`; product index `fixed__embeddinggemma__header`, fund filter, top 5 chunks, qwen3.5:4b, citation check rule A) run on all 30 dev questions (26 answerable, 4 unanswerable) by a scratch script calling `cli.main` in file order, so trace line i is question i. Two identical runs the same day (`traces/dev30_baseline_r1.jsonl`, `_r2.jsonl`; `traces/` is ignored by Git). Each failure was tagged with the earliest stage where it went wrong (parsing, chunking, retrieval, reranking, generation, citation, refusal), from a per-question summary of the traces (question, detection, top 5 chunks, kept and dropped citations with reasons, answer, reference).

**Predictions.** dev-001 to 024 unchanged from 16 Dec (6 false refusals): wrong, dev-017 changed (see below). One more false refusal among dev-025 to 030: right (dev-030). One outcome flip between the two same-day runs: wrong (0).

**Outcomes.** False refusals 6 of 26 answerable; false answers 0 of 4; wrong-fund answers 0; the gold fund is in the top 5 chunks on every question (no retrieval failure).

| Stage | Count | Questions | What happened |
|---|---|---|---|
| parsing (layout) | 5 false refusals | dev-003, 007, 008, 009, 030 | The quote follows reading order; pdfplumber prints another order: Invesco's two columns interleaved on page 1 (003); pieces of the Pictet entry-cost row (007); a stray "15 EUR" from another column inside the Carmignac performance-fee sentence (008); a cost label and its rate on different lines (009, and both funds of the comparison 030). The fact was right in every case. |
| citation (cleaned quote) | 1 false refusal | dev-015 | The quote drops the list marker "(2)". |
| generation (unsupported detail) | 3 right answers with a wrong detail | dev-002, 005, 018 | 002: "a cap of up to 400 EUR" (400 EUR is the cost on the 10,000 EUR example; the only kept quote is "Entry costs Max. 4.00% ..."); 005: a cost breakdown that does not sum to USD 642, with USD 4 in no quote; 018: "All five share classes" (two are in the set). The quote check cannot see these: it checks quotes, not sentences. |
| retrieval, chunking, wrong fund, false answer | 0 | | |

dev-006 was checked and is not a failure: "entry up to USD 500 and exit up to USD 101" are both kept quotes, and the answer says the total of 627 "includes" them.

**Determinism.** dev-017 was refused on 16 Dec and answered today with the same Ollama version (0.40.21), the same model digest, the same retrieved chunks and the same prompt: the raw reply differed. Two runs today gave 0 differing raw replies out of 30. So within a day the system is reproducible bit for bit; across days something outside the recorded configuration changed (macOS is unchanged at 26.6.2; a candidate is the state left by earlier requests, such as a reused KV cache; not proved). Rule for task 3: every before and after is run on the same day, against a same-day baseline.

**The two largest causes and the fixes to measure in task 3.**
1. Layout quotes (5 of 6 false refusals): one retry naming the failed quote, only for answers that lost all their citations ("your quote is not in block N; copy one line exactly as printed"); and list markers such as "(2)" removed before matching (unlike a gappy rule, this cannot drop a "not").
2. Unsupported details (3 answers): a numbers-in-answer check (every number in the answer must appear in a kept quote); catches 002 and 005, not 018 ("five" is a word). What happens when it fails (retry, refusal or flag) is decided in task 3.

## Step 2: fixes for the false refusals, and the reranker end to end (week 5 task 3, Mon 21 Dec 2026)

**Rule.** One change at a time against a same-day baseline (`traces/dev30_baseline_r1.jsonl`: 6 false refusals of 26 answerable, 0 false answers of 4, 0 wrong-fund answers, 3 answers with numbers no kept quote supports). Changes to the check are measured offline on the saved replies (no model call, exact); changes to what the model sees are measured with a live run of the 30 dev questions. A fix is kept if false refusals go down and no false or wrong-fund answer appears.

**Fix (a): list markers ignored in the quote match (rule A2, `25ece36`).** "(1)" to "(99)" are removed from both the quote and the block before the substring test, so no word can go missing (a dropped "not" still fails). Offline on r1 (`kid-scratch/rescore_dev30.py`, which reproduces the live rule A on 30 of 30): false refusals 6 to 5 (dev-015), no other change. Prediction 6 to 5: right. Two tests: the rescue, and a quote missing a word still failing.

**Fix (b): numbers in the answer that no kept quote supports (`c78af5b`).** `unsupported_numbers()` compares number values (thousands separators ignored, ISINs removed) in the answer with those in the kept quotes, the question and the cited fund's name. Offline on r1 it flags dev-002 (400), dev-005 (4) and dev-010 (5 and 10,000: right statements taken from the context but not quoted); it cannot see dev-018 ("five", a word). Prediction 4 flags: wrong (3).

**Fix (c): one retry (`28226a3`, revised in `c205f0a`).** If every quote is dropped, or if the answer holds unsupported numbers, the model gets its reply back with each problem named ("copy the words of one line exactly as printed"), in the same conversation. Live run `dev30_retry` (first replies identical to r1 on 30 of 30, so only retried questions could change): 8 retries.
- Quote retries rescued dev-008 and dev-009 (both correct; dev-009's retry quoted only the rate line, the gold convention of 25 Nov). dev-003, 007 and 030 stayed refused: the retry joined the same lines again, or (003) gave up.
- Number retries changed the answer text on 0 of 3.
- False refusals 5 to 3. Predictions (2 false refusals, 1 answer still flagged): wrong (3 and 3).
- Infrastructure: the retry of dev-030, the longest prompt of the set, crashed Ollama's mlx runner (Metal out of memory, 8 GB shared with macOS and open apps). Rerun alone after freeing memory (rule of 6 Dec); its first reply, on a freshly loaded model, equalled r1's. The crash exposed a bug: a failed retry call ended `kid ask` and lost a first result it already had.

**Decision, `c205f0a`.** The retry runs only when the model answered and every quote was dropped (at most 2 calls); unsupported numbers are flagged in the result and the trace, not retried; a failed retry call or an invalid retry reply keeps the first result, with the reason in `retry_error`. Final run `dev30_final`:

| Run | False refusals (of 26) | Still refused | False answers (of 4) | Wrong fund | Answers with unsupported numbers |
|---|---|---|---|---|---|
| r1, baseline | 6 | 003, 007, 008, 009, 015, 030 | 0 | 0 | 3 |
| + rule A2 (offline) | 5 | 003, 007, 008, 009, 030 | 0 | 0 | 3 |
| + retry, final | 3 | 003, 007, 030 | 0 | 0 | 3 (flagged: 002, 005, 010) |

The three left are all layout cases (Invesco's interleaved columns, the Pictet entry-cost row, a cost label and its rate on different lines): fixing them needs a different reading order from the parser, beyond step 2. They go into the README limitations with the unsupported details (flagged, not removed; dev-018's "five share classes" is not caught).

**Determinism, correcting task 2.** Task 2 concluded that runs are reproducible bit for bit within a day. A third comparison says otherwise: the retry run and the final run (same day, same prompts, but a different sequence of requests, since dev-005 no longer retried) gave identical first replies on 27 of 30 (dev-008 and dev-010 among the three, worded differently). Earlier same-day comparisons were 30 of 30. No outcome has flipped within a day in four comparisons. Comparisons are therefore judged on outcomes (answered or refused, fact, fund), not on identical text; the cause of the drift is not found.

**Reranker end to end (`67dd83b`, `kid ask --rerank`, under the rule written in "Step 2: reranking with a cross-encoder").** `dev30_rerank` against `dev30_final`, same code otherwise:

| | Without reranker | With reranker |
|---|---|---|
| False refusals (of 26) | 3 | 4 (dev-009 lost) |
| False answers / wrong-fund answers | 0 / 0 | 0 / 0 |
| Ordered blocks in the prompt changed | | 24 of 30 |
| Rerank time per question | | median 0.41 s |
| Peak memory of the Python process | | 607 MB |
| Swap in use, before and after the run | | 4.1 GB to 7.0 GB |

The swap was already at 4.1 GB before the run and was not measured for the run without the reranker, so its growth is not attributed to the reranker. Predictions: 3 false refusals (4) and 12 changed contexts (24) wrong; one changed outcome right, in the reranker's disfavour.

**Decision: the reranker is not adopted.** The retrieval gain (+1 hit@1, dev-026) did not carry to the answers, and the new block order cost a correct answer. The code, its test, the optional dependency group and `kid ask --rerank` (off by default) are kept.

**Still open in task 3:** `config.toml` (model names, k, chunker, rule, attempts in one file, copied into every trace).
