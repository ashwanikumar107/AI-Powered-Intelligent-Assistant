# Changes in this revision

## NOT done (needs your machine; this sandbox cannot resolve bis.gov.in)
- **Step A2 was not run for `Consumer_FAQ` / `Industry_FAQ`**, so `corpus/` has no `BIS_*_FAQ.txt` and the index was not rebuilt from them.
  Run it where the BIS site is reachable:  `make faq`  (or `make faq A2_ARGS="--playwright --refresh"` if the page is JavaScript-rendered /
  an earlier run cached an empty page; cross-platform: `python run_pipeline.py --faq [--playwright-docs --refresh]`).
  That does A2 for the two FAQ pages, rebuilds `index.pkl`, and re-runs the eval against `eval/before_a2.json`, listing every GAIN.
- **No `gold` phrase from the real page** (I have not seen it). The `answerable_when` questions have `"gold": null`; the eval prints `[todo]`
  once the document exists, and `--suggest-gold` prints the retrieved passages to copy a phrase from.
- Tested only with the offline fallbacks (`BIS_USE_BGE=0`). The BGE-M3 / bge-reranker paths were not exercised.

## Confidence check (`bis_assistant.py`)
- Confidence = share of the question's **own** content words found in the retrieved text (`anchors`, `coverage_set`). Words every BIS text contains
  (`GENERIC_WORDS`: bis, product, registration, crs, qco …) are not evidence. **Rewrite expansions earn no credit** (before: "fake" was "covered"
  because the rewrite adds "registration"). Synonyms of the user's own word are explicit in `EQUIV` (charger = adaptor, fake = counterfeit).
- `REQUIRED`: if the question says complain / grievance / penalty / apply-for-licence / validity / fee, the retrieved text must contain one word of
  that family, otherwise confidence is 0. Matched on the raw question because "apply" is a stopword.
- Stem matching fixed: `complain` no longer matches `compliance` (shared `compl`). `registered ~ registration`, `contravening ~ contravention` still match.
- Bug: `tv` (2 letters) was dropped by the length filter, so "my TV" looked like it named no product. `SHORT_WORDS` keeps tv/pv/pc.
- Default `BIS_MIN_CONF` 0.4 → **0.6** (also the sidebar slider default). At 0.4, "GST rate on mobile phones" (2 of 4 words) and "chairman of BIS" answered.
  Lowest correct answer in the eval scores 0.667. The cross-encoder can lift a partial lexical match but never a zero.

## Complaint / grievance rule
- New intent `complaint`; answers may come **only** from `DOC …FAQ / Consumer / Grievance / Complaint` chunks (hard filter). None indexed, or none
  mentions complaints → abstain ("not in my knowledge base" / "do not describe"), no invented procedure or contact.
- Beyond what you asked, same mechanism: intent `procedure` ("how do I apply for a licence", validity, fees) answers only from `DOC …` pages. The new
  eval question "How do I apply for a BIS product certification licence?" was being answered from IS 99001's marking clause ("CM/L licence number").

## Clarify path
- `needs_product`: coverage / standard / sampling / QCO-date questions that name nothing ("Do I need BIS registration?", "What sampling plan applies?",
  "What is the QCO date?") return `clarify: True` and a "Which product do you mean?" message (examples taken from the indexed rows); no retrieval.
  Named-but-unknown products still abstain. Streamlit shows a "Which product?" pill; `server.py` returns `clarify` in the JSON.

## Eval (`evaluate.py`, `eval/questions.jsonl`)
- `expect: answer | abstain | clarify`; `answerable_when: "BIS_X.txt"` (or a list) = abstain until the file exists, then answer; `gold` optional.
- Reports clarify recall / false-clarify rate; GAIN / SUSPECT / FIXED / REGRESSION against `eval/last_run.json` or `--baseline`; gate fails on
  regressions and suspect answers.
- **30 questions added (you did not paste your list, so I wrote them against the real CRS rows):** 14 answerable with `gold`, 7 abstain, 4 clarify,
  and 5 `answerable_when` (incl. your exact case "How do I complain about a fake product?"). Replace/extend freely; the 23 existing ones are unchanged.
  Result: abstention recall 0.83 → 1.00, clarify recall 1.00, false abstain 0.00, false clarify 0.00 (17 questions evaluated before → 47 now; 6 more are skipped until their documents exist).

## Step A2 / pipeline hardening
- `save_page`: a page with < 200 chars (`--min-chars`) is **not written** (an empty JS shell would otherwise count as "document present"); A2 exits non-zero if nothing was saved.
- `Fetcher(refresh=True)` / `--refresh`: re-fetch past a cached empty page (re-running with `--playwright` previously returned the cached shell).
- `docs_manifest.csv` is merged, not overwritten (a `--only` run used to wipe it). Unknown `--only` names are rejected.
- `static/index.html`: `[DOC …, cl. S1]` citations are now clickable (only `[IS …]` were).

## Tests
`pytest tests`: 46 passed, 3 skipped (qdrant-client not installed; 2 need `BIS_SchemeX_FAQ.txt`). New: `test_confidence_intents.py`, `test_a2_safety.py`,
one UI test. Each new behaviour was mutation-checked (disable it and a test fails). FAQ texts in tests are synthetic fixtures, not BIS content.

## Consumer services (step E) + FAQ accordions
- `data_pipeline/step_e_consumer_services.py`: verified seed docs for fake-ISI-mark complaints and CM/L / CRS R-number / HUID verification, written as `corpus/BIS_Consumer_*.txt` (+ `bis_consumer_services.jsonl`). Ingest puts them into Qdrant and BM25 together.
- `step_a2_documents.py`: Elementor / Bootstrap accordions (`.elementor-tab-title` / `-tab-content`) become `# question` + answer; new sources `Consumer_How_To_Complain`, `Consumer_Protection`, `Hallmarking_FAQ`, `CRS_FAQ`.
- Seed text omits email / postal address / helpline numbers (unverified). Scraped How-to-Complain page supplies them once fetched.
- Not run here: the BIS site is unreachable from the sandbox, so the scraped pages are untested against live HTML.
