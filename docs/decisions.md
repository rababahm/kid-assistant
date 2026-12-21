# Decisions

Each decision records what was chosen, the evidence, and when to revisit it.

## 1. PDF parser: pdfplumber (20 Nov 2026)

**Compared:** four parser variants on the six pilot (dev) KIDs, with
`scripts/compare_parsers.py` (outputs in `parsed/`, not committed) and
`scripts/check_parsers.py` (evidence in `parsed/check_report.txt`).

| Parser | Version | Licence | Checks passed (of 72) | Lost words (6 KIDs) | Seconds per KID |
|---|---|---|---|---|---|
| pdfplumber (text + tables) | 0.11.10 | MIT | 62 | 0 | 0.2 to 0.3 |
| PyMuPDF4LLM, layout model | 2.1 | AGPL | 70 | 53 | 0.7 to 2.2 |
| PyMuPDF4LLM, classic | 2.1 | AGPL | 54 | 137 | 0.4 to 1.2 |
| PyMuPDF plain text | 2.1 | AGPL | 30 | 0 (reference) | < 0.05 |

Checks per KID: 3 pages; ISIN and date on page 1; risk sentence; recommended
holding period; each of the five cost rows with its value on the same line;
"Total costs" with both horizons; the "Moderate" scenario row with both amounts.
Lost words: words that appear fewer times than in plain PyMuPDF text.

**What the checks do not show:** the layout model passes the row checks while
removing text. Confirmed by hand: Pictet's "Unfavourable" and "Favourable"
scenario labels are missing; iShares "Total costs" and "Annual cost impact"
labels are missing and spaces are removed ("Ifyou exit after 1year"); a
Carmignac heading is split and placed inside the Transaction costs row.

**Reasoning:** I chose pdfplumber because it was the only structured parser that kept every word of all six KIDs, and in a financial document, text fidelity is a hard requirement: an interleaved table still contains every label and value for the model or a validator to work with, but a deleted label such as “Unfavourable” or “Total costs” cannot be recovered by anything downstream. The layout model scored higher on the row checks, but those checks only test whether a label and a value share a line, not whether the right label is there, and it also adds a machine-learning dependency that is slower and not yet checked for repeatable output. pdfplumber is rule-based, fast, and MIT-licensed, while PyMuPDF and PyMuPDF4LLM are AGPL, which matters for reuse inside a company.

**Known weaknesses of pdfplumber:**
- Tables drawn with shading instead of lines (Pictet) are not detected: rows
  come out interleaved, and the Pictet scenario rows are not joined.
- Text and table output repeat the same content; choose one representation
  in `parse.py`.
- Not yet measured: wrong cell boundaries inside detected tables; layouts not
  in the pilot set (two columns, other providers).

**Revisit when:** the model comparison or the week 2 error analysis shows the
Pictet KIDs scoring clearly worse, or misses tagged "parser lost it". A
fallback would be chosen on a property measured in the document (for example,
no table found on the cost page) and accepted only if no words are lost
compared with plain text, never on the provider's name.

## 2. Generation model: qwen3.5:4b (23 Nov 2026)

**Compared:** three local models on the six pilot (dev) KIDs, one extraction each,
with `scripts/compare_models.py` (raw replies in `results/model_runs/`), scored
against `gold/` with `src/kid_assistant/score.py`. Settings for all: schema in
`format`, `think=False`, temperature 0, seed 42, `num_ctx` 8192, `presence_penalty` 0.

| Model | Ollama ID | Schema-valid | Values right (95% CI) | Pages right (95% CI) | Median s/KID | Memory |
|---|---|---|---|---|---|---|
| qwen3.5:4b | 7f3251fa6878 | 6/6 | 64/66 = 97% (90-99) | 66/66 = 100% (94-100) | 28.5 | 4.2 GB |
| phi4-mini | 78fad5d182a7 | 6/6 | 62/66 = 94% (85-98) | 46/66 = 70% (58-79) | 23.8 | 3.7 GB |
| llama3.2:3b | a80c4f17acd5 | 6/6 | 54/66 = 82% (71-89) | 41/66 = 62% (50-73) | 16.9 | 3.1 GB |

**Reasoning:** On values, qwen3.5:4b and phi4-mini cannot be separated with 66
values (2 against 4 misses, overlapping intervals). On pages they can: qwen3.5:4b
cited the right page for all 66 values, while phi4-mini cited page 2 for most
page-3 costs. Correct pages are required for citations in step 2, so qwen3.5:4b
is chosen, at the cost of about 5 seconds more per KID and 0.5 GB more memory.
llama3.2:3b missed entry and exit costs on every KID.

**Known issues (dev set, to fix in week 2):**
- Entry costs where the manufacturer charges nothing but the seller may charge
  up to a maximum (Carmignac, Pictet): the schema does not say which to record.
  The gold labels record the maximum; the description must say so.
- Pictet I USD management fees: 0.26 instead of 0.22 in some runs (with the
  default `presence_penalty`, and after a small schema change). The value is not
  on the page; a check that every value appears on its cited page would catch it.
- Sample: 6 KIDs, one run each, dev set only. These numbers are for choosing,
  not for reporting.

## 3. Embedding model: embeddinggemma (provisional 27 Nov 2026; confirmed 4 Dec 2026)

Script: `scripts/compare_embeddings.py`. 24 passages (the 3 pages of each of the 8 dev KIDs),
10 single-fact questions built from the gold files (fund name and gold pages taken from
`gold/`, not chosen by looking at retrieval results), including the Pictet Gold I/P pair.
Prefixes as in each model card. hit@1 (right KID and a gold page ranked first):

| Model (Ollama ID) | Size | A: plain | B: fund filter + topic question | C: fund name on every page |
|---|---|---|---|---|
| `nomic-embed-text` (`0a109f422b47`) | 274 MB | 1/10 | 9/10 | 10/10 |
| `embeddinggemma` (`85462619ee72`) | 621 MB | 3/10 | 10/10 | 8/10 |
| `qwen3-embedding:0.6b` (`ac6da0dfba84`) | 639 MB | 1/10 | 10/10 | 4/10 (1 wrong fund) |

- **A:** question with the fund name, search over all pages. Every miss is the right fund but
  page 1: the name dominates the question's vector, and page 1 is the only page printing it.
- **B:** search restricted to the right fund's pages, question without the name ("...of this
  fund?"). Restricting alone changes nothing if the name stays in the question.
- **C:** fund name prepended to every page. Fixes page 1 for some models but reintroduces
  share-class confusion (qwen: Pictet Gold I answered from Pictet Gold P).

**Finding:** the fund filter (B) helps every model more than any model choice does in A.
Fund detection is therefore a priority for step 2.

**Provisional choice: `embeddinggemma`.** Best or tied on B; multilingual (plan rule: prefer a
multilingual model within noise of the best English one, for the French stretch); nomic's lead
on C (10 vs 8) is within noise at 10 questions.

**Limits:** 10 templated questions, whole pages rather than chunks, B assumes the fund is
detected correctly. Confirm on the week 3 retrieval set (20 answerable dev questions) with the
chosen chunker.

**Confirmed 4 Dec 2026.** `embeddinggemma` (ID `85462619ee72`), same prefixes.
In the chosen configuration (fixed chunks with the context header, 20
answerable dev questions): embeddinggemma 20/20 hit@1, nomic-embed-text 15/20
(+0 / -5 paired), qwen3-embedding:0.6b 13/20 (+0 / -7). The difference is
mostly ISIN questions (5/5, 2/5, 1/5); on questions naming the fund, nomic
equals embeddinggemma (6/6), consistent with its lead on C above, where the
questions named the fund and none used an ISIN. Table: `docs/experiments.md`,
"the grid, with the context header". To recheck on the 20-KID index (task 7).

## 4. Chunking and index (4 Dec 2026)

**Choice:** fixed-size chunks, 800 characters with 200 of overlap, built from
whole lines and never across a page, each labelled with the section of its
first line; with the context header "Fund: <fund> <share class> | ISIN: <isin>
| Section: <title>" prepended before embedding only (never stored in the
chunk text, so the citation check sees the PDF text alone).

**Evidence:** dev hit@1 20/20, hit@5 20/20, MRR 1.000, against 16/20 for page
and section chunks with the same header and 9/20 for the page baseline
without it (paired +4 / -0 and +11 / -0). Full table and limits in
`docs/experiments.md`.

**Why not page or section chunks:** equal to each other with the header (16/20
each, misses disjoint); both kept in the code for later comparisons.

**Chunk format across page breaks:** option C (split at the break, one page per
chunk), decided 3 Dec, so every chunk cites exactly one page.

**Limits:** in-sample (header designed after reading these misses; 800/200 set
once, not tuned); saturated (20/20 cannot rank better configurations); 8 KIDs
in the index. Recheck on the 20-KID index (task 7) before calling it final.

**Index:** Chroma 1.5.9, `PersistentClient` in `index/` (ignored by Git),
cosine space, one collection per configuration
(`<chunker>__<model>__<header|noheader>`, ':' replaced by '-'), model name and
digest in the collection metadata and checked at query time, ids
`<kid_id>:<NNN>` (position within the KID), `None` metadata left out, rebuild
= delete and recreate. Agrees with NumPy `top_k` on all 72 comparisons
(24 dev questions x 3 chunkers), `scripts/check_chroma.py`.

## 5. Retrieval: dense with the fund filter (15 Dec 2026)

**Decision.** Dense retrieval (embeddinggemma, fixed chunks 800/200 with the
context header, Chroma, cosine) with a fund filter. `funds.detect` finds ISINs
by pattern and fund names by alias (`data/aliases.csv`); the search is filtered
on the detected ISINs. An ISIN not in the set is refused before any model call.
BM25 and hybrid are not in the product path.

**Evidence.** `docs/experiments.md`, "Step 2: fund disambiguation" and
"Step 2: dense, BM25 and hybrid retrieval". 20-KID index, 26 answerable dev
questions, all three retrievers with `--detect`.

| Retriever | Single-fund hit@1 (25) | hit@5 | MRR | Questions with a wrong-fund chunk in the top 5 (26) |
|---|---|---|---|---|
| Dense | 24 | 25 | 0.973 | 3 |
| BM25 (header plus text) | 21 | 25 | 0.913 | 6 |
| Hybrid (RRF, k = 60) | 23 | 25 | 0.953 | 5 |

- Filter: on dev-001 to dev-024, questions with a wrong-fund chunk among the
  first 5 chunks went from 13/20 to 1/20 (dense on 26 questions: 15 to 3).
  hit@1 was 20/20 both ways, so hit@1 could not show the effect.
- Hybrid against dense, paired: +0 / -1. It lost dev-016 ("goes bankrupt"
  against the heading "unable to pay out") and did not fix dev-026, which BM25
  alone ranks first: fusion works on chunk ranks, and at k = 60 the top three
  chunks end within about 1e-4, so dense's order decides.
- BM25 needs the header: dev-013 reaches rank 1 with it, rank 6 without.

**Limits.** 26 questions: a one-question difference is noise, so the decision
rests on no evidence of a gain plus extra complexity, not on hybrid being
proven worse. In-sample: four dev aliases come from dev wording, and of the six
questions added for this comparison (dev-025 to 030) two were built for keyword
retrieval and one against it. RRF k and weights not tuned. A fund name that
matches no alias falls back to no filter.

**Kept in code.** `lexical.py`, `fusion.py` and `--retriever` in
`eval_retrieval.py`, so the comparison can be rerun on the test questions in
week 8.

**Revisit if.** The test questions show dense missing exact-token questions
(ISINs, index names such as €STR) that BM25 gets right.

### Reranker: measured, not adopted (21 Dec 2026)

**Tried:** `cross-encoder/ms-marco-MiniLM-L6-v2` (22M parameters, English, CPU) reorders the
dense top 20 (fund filter on, header plus chunk text) and the top 5 go to the generator.
Optional dependency group `rerank` (sentence-transformers, torch: about +760 MB in `.venv`).
`BAAI/bge-reranker-v2-m3` was not tried: about 1.2 GB next to the generation model on 8 GB.

**Retrieval, 26 answerable development questions, 20 KIDs** (`721e851`): single-fund hit@1
24/25 to 25/25 (dev-026, gold page from rank 3 to 1), MRR 0.973 to 1.000, no question lost;
the top 5 pages changed on 12 of 26 questions; median 0.21 s per question; process peak memory
about 0.9 GB. Every change was on a question with no fund filter.

**End to end, `kid ask --rerank` on the 30 development questions, same day as the baseline**
(`96aa6f4`). Rule written before the run: adopt only if false refusals go down.
False refusals 3/26 to 4/26 (dev-009 lost), false answers 0/4 both, wrong-fund answers 0 both;
the ordered blocks changed on 24 of 30 questions; median +0.41 s per question.

**Decision:** not adopted. The retrieval gain is one question, on a metric already near its
ceiling, and it did not survive end to end. Kept as an option: `kid ask --rerank`, or
`[rerank] enabled = true` in `config.toml`, with `uv run --group rerank`.

**Revisit** if the step 3 question set shows retrieval misses that the fund filter cannot fix
(questions naming no fund), or with a larger index.

**Environment note:** adding the `app` group on 21 Dec (`3b08f07`) lowered `tomlkit` from
0.15.3 to 0.14.0 in the shared lock file, which the `rerank` group also uses (through
`transformers` and `kernels`). The numbers above were measured with 0.15.3; the change is not
expected to matter and was not rerun.
