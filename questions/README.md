# Evaluation questions

Questions used to measure retrieval (step 2) and answers (step 3).

## Files

- `dev.jsonl`: development set, 24 questions on the 8 dev KIDs. Used for all tuning.
- `test_v1.jsonl`: not written yet. Written in week 6 from the 12 test KIDs, then frozen (tag `testset-v1`, sha256 below) before the assistant is run on it.

## Fields

One JSON object per line.

- `id`: `dev-001` to `dev-024`.
- `type`: `single_fact`, `table`, `descriptive`, `disambiguation`, `comparison` (reserved for week 6; none in dev yet), `unanswerable`.
- `fund_named_by`: how the question names the fund: `isin`, `name`, `short_name` or `none`.
- `question`: the question as a user would type it.
- `reference_answer`: the correct answer, written from the KID.
- `evidence`: list of `{kid_id, page}` pairs; `[]` when unanswerable.
- `evidence_match` (optional): `"each_kid"` (default) or `"any"`. See the evidence rule.
- `answerable`: `true` or `false`.
- `split`: `dev` or `test`.

Current dev counts: 7 descriptive, 6 single_fact, 5 disambiguation, 2 table, 4 unanswerable. The fund is named by name 9 times, by short name 6, by ISIN 5, and not at all 4 times. 20 answerable, 4 unanswerable.

## Evidence rule

`evidence` lists every page from which a reader could answer correctly, even when the wording differs from the question. This is broader than the extraction gold in `gold/`, which records exact quotes. Example: dev-001 includes page 1 ("investment horizon of 1 month") as well as the holding-period pages.

Pages of the same fund are alternatives: any one of them is enough. Different funds are all required: a comparison needs a page from each fund. A question is covered when, for every `kid_id` in its evidence, at least one of its pages is retrieved. The right page of the wrong fund is a miss.

Exception: a question with `"evidence_match": "any"` is covered when any one of its listed pages is retrieved, whatever the fund. Used when the answer is one fund with several share classes in the set (dev-018).

Limitation of this format: it cannot express a fact that needs two pages of the same fund together. No dev question needs this; check new questions against this rule.

## How the questions were written

- From the PDFs, the gold files and `scripts/find_text.py` (a keyword finder over the pdfplumber text). No model and no retriever were used to write or check them.
- The wording is varied on purpose and does not copy the KID's headings (dev-016 says "goes bankrupt" where the KID says "unable to pay out").
- A question that names no fund must have a single correct answer across all 20 KIDs, because the index holds all 20. A fund with several share classes in the set counts as one answer.
- Share-class pairs (Pictet Gold I and P) and same-provider funds (two Carmignac funds) are included to test whether retrieval picks the right document.

## Unanswerable questions

Four kinds in the dev set:
1. A fact no KID contains (holdings, dev-021).
2. A fact the KID only points to (current price, dev-022). This is a partial case: the right answer is a refusal that may mention the pointer.
3. A fund not in the set (dev-023).
4. A request for advice (dev-024).

Week 6 adds a fifth kind: a false premise.

## Disclosure

dev-001 to dev-005 were written before the first retriever run on 30 Nov 2026. After that run, page 1 was added to the evidence of dev-001 and dev-019, from the PDF text and under the evidence rule above. On 1 Dec 2026, `evidence_match` was added to dev-018 as a format change: its evidence pages did not change. No other question was changed after seeing retriever output.

## Freeze

Test set: tag `testset-v1`, sha256: to fill in week 6.
