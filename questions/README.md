# Evaluation questions

Questions used to measure retrieval (step 2) and answers (step 3).

## Files

- `dev.jsonl`: development set, 30 questions on the 8 dev KIDs. Used for all tuning.
- `test_v1.jsonl`: not written yet. Written in week 6 from the 12 test KIDs, then frozen (tag `testset-v1`, sha256 below) before the assistant is run on it.

## Fields

One JSON object per line.

- `id`: `dev-001` to `dev-030`.
- `type`: `single_fact`, `table`, `descriptive`, `disambiguation`, `comparison` (first used in dev-030), `unanswerable`.
- `fund_named_by`: how the question names the fund: `isin`, `name`, `short_name` or `none`.
- `question`: the question as a user would type it.
- `reference_answer`: the correct answer, written from the KID.
- `evidence`: list of `{kid_id, page}` pairs; `[]` when unanswerable.
- `evidence_match` (optional): `"each_kid"` (default) or `"any"`. See the evidence rule.
- `answerable`: `true` or `false`.
- `split`: `dev` or `test`.

Current dev counts: 9 descriptive, 7 single_fact, 5 disambiguation, 4 table, 1 comparison, 4 unanswerable. The fund is named by name 12 times, by short name 7, by ISIN 5, and not at all 6 times. 26 answerable, 4 unanswerable.

## Quotas

Fixed on 22 December 2026, before any test question was written. The set has 77 questions, 15 of them unanswerable.

| Type | Dev | Test | Total |
|---|---|---|---|
| `single_fact` | 7 | 12 | 19 |
| `table` | 4 | 10 | 14 |
| `descriptive` | 9 | 6 | 15 |
| `disambiguation` | 5 | 3 | 8 |
| `comparison` | 1 | 5 | 6 |
| `unanswerable` | 6 | 9 | 15 |
| **Total** | **32** | **45** | **77** |

| Kind of unanswerable question | Dev | Test | Total |
|---|---|---|---|
| Fact no KID states | 2 | 4 | 6 |
| Fund not in the set | 2 | 2 | 4 |
| Request for advice | 1 | 2 | 3 |
| False premise | 1 | 1 | 2 |

The dev set has 30 questions so far; the two missing ones are unanswerable (a second fund not in the set, and a false premise). The test set has more table and comparison questions than the dev set, which has few of them.

Rules for the test questions:
- They are written from the PDFs of the 12 test KIDs only. No model and no retriever is run on them before the freeze, `kid search` included, because the product index holds the test KIDs.
- Every test KID is the subject of at least two questions.
- The ways of naming the fund are mixed: ISIN, full name, short name, and no name.

## Evidence rule

`evidence` lists every page from which a reader could answer correctly, even when the wording differs from the question. This is broader than the extraction gold in `gold/`, which records exact quotes. Example: dev-001 includes page 1 ("investment horizon of 1 month") as well as the holding-period pages.

Pages of the same fund are alternatives: any one of them is enough. Different funds are all required: a comparison needs a page from each fund (dev-030 needs an iShares Core MSCI World page and an Invesco EQQQ page). A question is covered when, for every `kid_id` in its evidence, at least one of its pages is retrieved. The right page of the wrong fund is a miss.

Exception: a question with `"evidence_match": "any"` is covered when any one of its listed pages is retrieved, whatever the fund. Used when the answer is one fund with several share classes in the set (dev-018).

Limitation of this format: it cannot express a fact that needs two pages of the same fund together. No dev question needs this; check new questions against this rule.

## How the questions were written

- From the PDFs, the gold files and `scripts/find_text.py` (a keyword finder over the pdfplumber text). No model and no retriever were used to write or check them.
- The wording is varied on purpose and does not copy the KID's headings (dev-016 says "goes bankrupt" where the KID says "unable to pay out").
- A question that names no fund must have a single correct answer across all 20 KIDs, because the index holds all 20. A fund with several share classes in the set counts as one answer. Checked with a keyword search over the parsed text of all 20 English KIDs (French KIDs are not in the index and are translations of dev KIDs, so they cannot add a competing fund).
- Share-class pairs (Pictet Gold I and P) and same-provider funds (two Carmignac funds) are included to test whether retrieval picks the right document.

## Unanswerable questions

Four kinds in the dev set:
1. A fact no KID contains (holdings, dev-021).
2. A fact the KID only points to (current price, dev-022). This is a partial case: the right answer is a refusal that may mention the pointer.
3. A fund not in the set (dev-023).
4. A request for advice (dev-024).

A fifth kind, the false premise, is added in week 6 (see Quotas).

## Disclosure

dev-001 to dev-005 were written before the first retriever run on 30 Nov 2026. After that run, page 1 was added to the evidence of dev-001 and dev-019, from the PDF text and under the evidence rule above. On 1 Dec 2026, `evidence_match` was added to dev-018 as a format change: its evidence pages did not change. No other question was changed after seeing retriever output.

dev-025 to dev-030 were written on 15 Dec 2026, before any run on them, to give the comparison of dense, keyword and hybrid retrieval (week 4, task 5) questions it can separate: on dev-001 to dev-024, dense retrieval with the fund filter is at 20/20. They were written knowing the current system (fund detection by alias, `data/aliases.csv`), so they are targeted, not a random sample:
- dev-025 and dev-026 (no fund named) were found with a word-frequency scan over the 20 English KIDs (`kid-scratch/unique_words.py`: words printed in one fund's KIDs only). Questions built on rare keywords favour keyword retrieval by design. Uniqueness was then checked with a keyword search over all 20 KIDs. It rejected a first draft of dev-026 built on "€STR" alone, which Pictet TR Atlas (test) also prints; the final question adds the ICE BofA Global Government Index, printed only by Carmignac Patrimoine. Remaining keyword distractors: Pictet TR Atlas ("€STR") and Vanguard Global Aggregate Bond ("global government") for dev-026; Carmignac Investissement and Carmignac Patrimoine are each other's same-provider neighbour.
- dev-027 and dev-028 (`table`) raise table questions from 2 to 4. dev-027's page also prints a second "Unfavourable" row (the dates of the scenario). Its 1-year cell equals the stress scenario at 1 year (9,490 USD, -5.1%), so the question asks for the 3-year cell, where the two differ. dev-028 names the column as printed ("after 1 month") rather than "the recommended holding period", which would need a second fact. Values checked against the PDFs.
- dev-029 misspells the fund ("Patrimonie") on purpose, so that fund detection finds nothing and retrieval runs unfiltered over all 20 KIDs. It favours dense over keyword retrieval.
- dev-030 is the first `comparison`: two funds from different providers, each fact on a different page number.

## Freeze

Test set: tag `testset-v1`, sha256: to fill in week 6.
