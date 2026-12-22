# KID assistant

An assistant for the Key Information Documents (KIDs) of investment funds, built with a small
language model running locally (Ollama, `qwen3.5:4b` on a MacBook Air M2 with 8 GB).

**Status: steps 1 and 2 of 4 finished.** Step 1: structured extraction of the risk indicator,
costs and other key facts from a KID, each value with the page it was found on, measured on
12 held-out KIDs. Step 2: question answering over 20 KIDs that cites the fund and page of each
quote, or gives a fixed refusal when the answer is not in the documents (retrieval-augmented
generation), with a command line and a local chat page. Step 2 numbers below are development
numbers; the held-out evaluation of the answers is step 3.

## What a KID is

A KID is the three-page document that EU and Swiss rules (PRIIPs) require for investment funds
sold to retail investors. Its layout is fixed by regulation: what the product is, a risk
indicator from 1 to 7, performance scenarios, costs, and how long to hold it. The facts are
public, but every provider prints them differently, which makes them a good test for extraction.

## What it does

**Extraction (step 1).**

```
uv run kid-extract data/raw/pictet_gold_i_usd.pdf
```

prints a validated JSON object with 11 fields, each with its page (excerpt):

```json
"kid_date": {"value": "06-02-2026", "page": 1},
"risk_indicator": {"value": 4, "page": 2},
"recommended_holding_period": {"value": 5.0, "unit": "years", "page": 2},
"entry_cost_pct": {"value": 5.0, "page": 3, "is_maximum": true},
"management_fees_and_other_costs_pct": {"value": 0.22, "page": 3},
```

Fields: fund name (with share class), ISIN, manufacturer, KID date, risk indicator, recommended
holding period, entry, exit, management and transaction costs, performance fee. Costs carry
`is_maximum`: "up to 5%" is not the same fact as "5%". Diagnostics (attempts, time, tokens) go
to stderr; exit code 1 if no valid answer, 2 for a usage error.

**Question answering (step 2).** Two example exchanges, as printed by `kid ask` (answer and
citations on stdout, diagnostics on stderr):

```
$ uv run kid ask "What are the total costs after one year for Pictet Gold P USD?"
The total costs after one year for the Pictet CH Precious Metals Fund - Physical Gold (P USD) are USD 642, which includes entry costs of up to USD 500, management fees of USD 37, and transaction costs of USD 4.
  Pictet CH Precious Metals Fund - Physical Gold P USD, page 3: "Total costs USD 642 USD 1,212"
  Pictet CH Precious Metals Fund - Physical Gold P USD, page 3: "Management fees and other 0.37% taken from this Share Class over a year. This is an estimate based on actual costs over the last year. USD 37"
  Pictet CH Precious Metals Fund - Physical Gold P USD, page 3: "Entry costs Up to USD 500"
kid: numbers in no kept quote: 4
```

The total and the three quotes are correct and checked. The breakdown the model added is not
(500 + 37 + 4 is not 642), and "USD 4" is in none of the quotes: the check flags it on stderr
and on the chat page instead of hiding it. The Gold I share class, whose table differs by
USD 15, was never in the context: the fund filter kept it out.

```
$ uv run kid ask "What is the risk indicator of the Amundi MSCI Emerging Markets ETF?"
I cannot find the answer in the provided documents.
```

No Amundi fund is in the set, so no filter applies and the search returns the closest
passages, from the Vanguard FTSE Emerging Markets KID. The model does not answer from that
other fund.

`uv run --group app kid app` opens the same assistant as a chat page on
`http://127.0.0.1:7860`: the answer with its sources and the numbers flag, and the five
retrieved passages in a fold-out, shown as plain text.

![The chat page answering the Pictet Gold P USD question, with its sources, the numbers flag and the first retrieved passage](docs/img/chat_page.png)

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) running.
8 GB of memory is enough (the generation model uses 4.1 to 4.7 GB on an M2; close other heavy
apps). Tested on macOS only.

```
git clone https://github.com/rababahm/kid-assistant.git
cd kid-assistant
uv sync
ollama pull qwen3.5:4b
ollama pull embeddinggemma
uv run python scripts/download_kids.py
uv run kid-extract data/raw/pictet_gold_i_usd.pdf
uv run kid index
uv run kid ask "What are the total costs after one year for Pictet Gold P USD?"
uv run --group app kid app
make test
```

The download step lists the KIDs that must be fetched by hand (see Data) and exits with code 1
until they are in place. The extraction example and the tests need only
`pictet_gold_i_usd.pdf`, which the script downloads; `kid index` needs all 20 English KIDs.
`kid index` takes about 25 s. Each answer takes 15 to 20 s on an M2; the first one after
`kid index` takes about 35 s, because the generation model has to load again.

`uv sync` installs neither optional group: `app` (Gradio, for the chat page) and `rerank`
(sentence-transformers and torch, about 760 MB, for `kid ask --rerank`, measured and not
adopted). Settings are in [`config.toml`](config.toml), copied with its SHA-256 into every
trace; `kid search "..."` prints the retrieved chunks without calling the generation model.

## Results

### Step 1: extraction, held-out test set

Measured once on 12 held-out KIDs (7 providers), with code, prompt and labels frozen at tag
`step1-freeze` before the run. Details: [`results/extraction.md`](results/extraction.md).

| Measure | Result | 95% Wilson interval |
|---|---|---|
| Values correct | 131/132 (99.2%) | 95.8 to 99.9% |
| Cited page correct | 132/132 (100%) | 97.2 to 100% |
| KIDs with all 11 fields correct | 11/12 | 64.6 to 98.5% |
| Schema-valid outputs | 12/12 | |
| Median time per KID (M2, 8 GB) | 30.1 s | |

The one miss: the SPDR KID prints a 0.00% entry cost with "This is the most you will pay"; the
model returned 0.0 correctly but `is_maximum` false. The 132 values are not independent (fields
of one KID share a layout), so the KID-level row is the conservative view.

### Step 2: question answering, development set only

These numbers were used to make the choices, on 30 development questions about the 8
development KIDs, with all 20 KIDs in the index. They show what each choice changed; they are
not accuracy estimates.

Retrieval, 25 single-fund answerable questions (a comparison question is left out of hit@1),
with the fund filter. Hit@1: the right page of the right fund is the first page retrieved.

| Retriever | Hit@1 | MRR | Decision |
|---|---|---|---|
| Dense (embeddinggemma) | 24/25 | 0.973 | **used** |
| Keyword (BM25) | 21/25 | 0.913 | dropped |
| Hybrid (reciprocal rank fusion) | 23/25 | 0.953 | dropped: one question lost, none gained |
| Dense, reranked by a cross-encoder | 25/25 | 1.000 | not adopted: end to end, one more false refusal |

Answers, `kid ask` on the 30 questions (26 answerable, 4 unanswerable), judged against the
reference answers:

| Measure | First version | Final version |
|---|---|---|
| Answerable questions refused | 6/26 | 3/26 (95% Wilson 4 to 29%) |
| Unanswerable questions answered | 0/4 | 0/4 (0 to 49%) |
| Answers from the wrong fund | 0 | 0 |
| Answers flagged for a number in no quote | not checked | 3 |

The three remaining refusals are layout cases: the right answer, with a quote in reading order
that the parser prints in another order (two columns interleaved, a label and its rate on
different lines). Details and the failure analysis by stage:
[`docs/experiments.md`](docs/experiments.md).

## How it was measured

- **Data:** 20 English KIDs from 9 providers (Pictet, iShares, Carmignac, Invesco, Mirabaud,
  SPDR, Vanguard, VanEck, Lombard Odier), risk classes 1 to 6, domiciles CH, IE, LU and FR.
- **Split by document:** 8 development KIDs for every choice and prompt change; 12 test KIDs
  touched once in step 1, for the table above. Share-class pairs (same fund, different costs)
  are kept in one split.
- **Gold labels by hand:** each value with all pages that print it and an exact quote, checked
  against the PDF. Pre-filled by regular expressions for mechanical fields only, never by a model.
- **Choices from measurements:** parser (4 compared, [`docs/decisions.md`](docs/decisions.md)),
  model (3 compared on pages and values), and each prompt change scored on every field
  ([`docs/experiments.md`](docs/experiments.md)). After tuning, the development set reached
  88/88; that number was used to choose changes, so it is not an accuracy estimate.
- **Step 2 questions:** written from the PDFs, not from what the system retrieves, with gold
  evidence pages ([`questions/README.md`](questions/README.md)). The 12 test KIDs are in the
  index as distractors only; no test question exists yet. Step 3 adds 45 test questions,
  written and frozen before the system is run on them.

## How it works

### Extraction (step 1)

1. **Parse:** pdfplumber text per page, with `--- page N ---` markers.
2. **Constrained generation:** the Pydantic schema is passed to Ollama as the output format, so
   the reply is always valid JSON of the right shape. Temperature 0, fixed seed, thinking off,
   context set explicitly to 8,192 tokens.
3. **Validation with one retry:** impossible values (risk 9, a cost of 120%) are rejected and
   the error is sent back to the model once.
4. **Grounding with one retry:** code checks that each value is printed on the page it cites;
   if not, the model is told which values to check. Values still not found are kept and flagged.

### Question answering (step 2)

```mermaid
flowchart LR
    subgraph build["kid index, once"]
        pdf["20 KID PDFs"] --> text["Text per page"]
        text --> chunks["Chunks of about 800 characters, never across a page"]
        chunks --> vec["Embeddings of header plus chunk"]
        vec --> db[("Chroma index")]
    end
    subgraph answer["kid ask or kid app, per question"]
        q["Question"] --> detect["Fund detection: ISIN or alias"]
        detect -->|unknown ISIN| refuse["Fixed refusal"]
        detect --> search["Dense search, filtered on the fund"]
        db --> search
        search --> top["Top 5 chunks"]
        top --> gen["qwen3.5:4b writes JSON: citations, found, answer"]
        gen --> check["Citation check: each quote must be in the block it names"]
        check -->|every quote dropped, once| gen
        check -->|no citation left| refuse
        check --> out["Answer with fund and page for each citation"]
    end
```

1. **Index:** each KID's text is cut into chunks of whole lines, about 800 characters with
   200 of overlap, never across a page, so every chunk has exactly one page. Before embedding
   (`embeddinggemma`), a header with the fund, share class, ISIN and section is put in front of
   each chunk; the stored text stays as printed. Vectors go into a persistent Chroma
   collection, which records the embedding model's digest; a search with changed weights is
   refused.
2. **Fund detection:** ISINs are found by pattern and fund names by a hand-made list of
   aliases ([`data/aliases.csv`](data/aliases.csv)). A detected fund becomes a filter on the
   search, so a sibling share class with near-identical text cannot be retrieved. An ISIN that
   is not in the index gives the refusal without calling any model.
3. **Retrieval:** dense search, top 5 chunks. Keyword search (BM25), a hybrid with reciprocal
   rank fusion and a cross-encoder reranker were measured and not adopted
   ([`docs/decisions.md`](docs/decisions.md), section 5).
4. **Generation:** each chunk is a numbered block with a source line (fund, share class, ISIN,
   page) taken from the index, the question comes last, and the reply is constrained to a
   schema: citations (block number and quote), `found`, answer. Same settings as step 1.
5. **Citation check, in code:** a citation is kept only if its quote appears in the block it
   names, after collapsing spaces and line breaks and removing list markers such as "(2)". Fund
   and page come from that block, never from the model. If every quote was dropped, the model
   is asked once more, with each failed quote named. If no citation survives, or the model sets
   `found` to false, the answer is exactly "I cannot find the answer in the provided documents."
6. **Numbers flag:** a number in the answer that appears in no kept quote, the question or the
   fund name is reported (stderr, chat page, trace). It is flagged, not removed: a retry
   corrected none of the three development cases.
7. **Trace:** every `kid ask` and every chat-page answer appends one JSON line to
   `traces/ask.jsonl` (not committed): the question, the detection, the retrieved chunks and
   scores, the full prompt, the raw replies, the checked answer with every dropped citation and
   its reason, timings, and the configuration (model digests, prompt hash, `config.toml` hash,
   Ollama version, git commit).

The check proves that each quote is printed on the cited page of the right fund. It does not
check the sentence the model builds from the quotes: an answer can cite correctly and still add
a detail that is not in them, which is why the numbers flag exists and why step 3 grades the
answers themselves.

## Data

KID PDFs are **not** in this repository. [`data/manifest.csv`](data/manifest.csv) lists each
KID (fund, share class, ISIN, provider, language, URL, download date, KID date, SHA-256, split),
and `scripts/download_kids.py` downloads them into `data/raw/` and checks each hash, because
providers replace KIDs in place.

Some KIDs cannot be downloaded by a script, because the provider's site asks for country and
investor type first. The script reports these as `MANUAL` (no URL in the manifest) or
`NOT A PDF` (the URL now returns the provider's selection page). Download each by hand from the
provider's site, save it as `data/raw/<kid_id>.pdf`, and run the script again: it checks the
hash of each file like the others. On 21 December 2026, 11 of the 24 KIDs needed this.

If the script reports `CHANGED`, the provider has published a new version of that KID; results
on it may differ from the reported runs. On 21 December 2026 this happened to the iShares MSCI
World KID (English and French), a development KID. Comparing the extracted text of the two
versions showed one change, the date of the document (3 September to 15 December 2026). The
manifest and the gold label were updated on 22 December 2026; runs made before that day used the
earlier version.

## Reproducing the results

```
git checkout step1-freeze
uv run python scripts/run_extraction.py --split test --run my_test_run --final
```

`--final` is required for the test split, and an existing run folder is never overwritten.
Temperature 0 and a fixed seed make runs repeatable: the same KID extracted from two separate
clones on one machine gave identical output. Another Ollama version or another machine may
differ slightly. The run files of the reported run are in `results/runs/test_v1/`.

The step 2 retrieval runs are in `results/retrieval/`, each with its settings, git commit,
model digest and input hashes; `scripts/eval_retrieval.py` produces them, on development
questions only.

## Tests

`make test` runs 311 offline tests in about 6 seconds, with no model running: schema
constraints, scoring, grounding, chunking, the Chroma index (small collections in temporary
folders), fund detection, fusion, metrics, the citation check, the answer pipeline and the
retry with a fake model, the command line, and the chat page's formatting without Gradio. A few
tests parse real KIDs and are skipped when the PDFs are absent, as in CI. GitHub Actions runs
lint and the tests on every push, without the optional groups.

## Limitations

Both steps:
- 20 documents, English only, one local 4B model; results on other providers or languages are
  not measured.
- Small samples: 12 test KIDs and 30 development questions give wide intervals.

Extraction (step 1):
- The development set is saturated (88/88), so changes after that point were not measurable on it.
- Seller fees stated without a figure ("the person selling you the product may charge") are
  recorded as 0.
- `x_tolerance=2` in the parser was found while labelling a test KID. It was judged on
  development KIDs only (no line changed) before the freeze.
- The retry and grounding checks never fired on the test set, so this run gives no evidence that
  they help.
- Grounding cannot catch a wrong 0 or the right number taken from the wrong row on the right
  page; `is_maximum` is not checked at run time.
- Two grounding bugs (rounded number forms, empty strings counted as found) were found by tests
  after the frozen run and fixed. They cannot have changed the reported numbers: every value in
  that run was printed exactly as returned, and none was flagged.

Question answering (step 2):
- Development numbers only; the held-out answer evaluation is step 3.
- The citation check verifies quotes, not the answer sentence. Numbers in no quote are flagged
  but not removed, and numbers written as words are not seen (one development answer claimed
  "five share classes" unchecked).
- Interleaved layouts cause false refusals: the model quotes in reading order, the parser prints
  another order (3 of 26 development questions).
- Fund detection uses hand-made aliases. A fund that is not in the set is not detected, so the
  search runs unfiltered and the refusal relies on the model; a misspelt name also falls back to
  no filter. Some development aliases were written from the development questions.
- A comparison question puts one filter on both funds and 5 chunks in total.
- At temperature 0 the reply depends on the exact request: the same question gave identical
  replies within a day, but one reply changed between two days with the same model digest and
  Ollama version. Before-and-after comparisons were made on the same day, on outcomes.
- A fact that needs both halves of a section split at a page break cannot be answered from one
  chunk.
- The index does not refresh itself: a changed KID needs a new download, a review and
  `kid index`, which deletes and rebuilds the collection.
- The chat page answers one question at a time; earlier turns are not used, so "and its exit
  costs?" detects no fund. Its example questions show only while the chat is empty.

## Repository layout

```
src/kid_assistant/   step 1: schema.py, extract.py (kid-extract), grounding.py, score.py
                     step 2: chunk.py, embed.py, index.py, funds.py, retrieve.py, lexical.py,
                     fusion.py, rerank.py, ask.py, answer.py, metrics.py, config.py,
                     cli.py (kid), app.py (chat page)
scripts/             download_kids.py, run_extraction.py, eval_retrieval.py, try_answer.py, ...
config.toml          retrieval settings read by `kid`
data/manifest.csv    the 24 KIDs (20 English, 4 French kept for later)
data/aliases.csv     fund names and short names for fund detection
questions/           dev.jsonl (30 development questions) and their README
gold/                hand-made labels, one file per English KID
results/             extraction run files and extraction.md; retrieval run files
docs/                decisions.md, experiments.md
tests/               offline test suite
```
