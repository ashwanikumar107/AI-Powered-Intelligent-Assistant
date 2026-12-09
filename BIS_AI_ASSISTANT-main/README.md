# BIS Standards Assistant

Offline ingestion (parse → clause chunk → metadata tags → dense + BM25 indexes) and online
retrieval (router → hybrid search → RRF → cross-encoder rerank → grounded generation → citation firewall).

**The files in `corpus/` are synthetic placeholders, not real BIS text.** Replace them with real IS codes, QCOs and
scheme manuals (.txt or .pdf) before real use, and have an expert review answers.

## Run
    streamlit run app.py                # main UI at http://localhost:8501 (Assistant, Product Catalogue, Knowledge Base, Pipeline Trace)
    python server.py                    # optional: JSON API + minimal page at :8000
    pip install -r requirements.txt     # optional; works without it using fallbacks
    export ANTHROPIC_API_KEY=...        # optional; enables LLM-drafted answers
    make test && make serve             # http://localhost:8000
    REINGEST=1 python server.py         # rebuild index after changing corpus/

## Layout
| File | Role |
|---|---|
| `bis_assistant.py` | Whole pipeline + CLI (`ingest`, `ask`, `demo`) |
| `server.py` | HTTP API: `POST /api/ask`, `GET /api/clause`, `GET /api/health`, serves the UI |
| `static/index.html` | Chat UI with clickable clause citations |
| `corpus/*.txt` | Documents. Header: `IS:`, `TITLE:`, `AMENDMENT:`, `SCHEME:`, `STATUS:`, `YEAR:`, then numbered clauses; table rows start with `\|` |
| `tests/` | Chunker, router, retrieval, end-to-end and firewall tests |

## Production swaps
Qdrant/Milvus/Chroma: replace `DenseIndex.add/search`. OCR for scans: extend `parse_document`.
Docker: `docker build -t bis . && docker run -p 8000:8000 -e ANTHROPIC_API_KEY=... bis`

## Building the real dataset (end to end)
    pip install -r requirements.txt && playwright install chromium
    python run_pipeline.py                       # automatic steps; add --with-playwright and/or --with-download for the opt-in ones
Or step by step from `data_pipeline/` (all obey robots.txt, rate-limit 1.5 s, cache pages in `.cache/`; set your contact email in `common.py`):

| Step | Command | Output (in `corpus/`) | Notes |
|---|---|---|---|
| A | `step_a_products.py` | `crs_products.jsonl/.csv`, `qco_links.csv` | CRS product → IS table with QCO dates |
| A2 | `step_a2_documents.py` | `BIS_*.txt`, `docs/*.pdf`, `docs_manifest.csv` | QCO pages, scheme manuals (ISI / Hallmark / Scheme X), FAQs, CRS circulars. `--playwright` for JS pages |
| B | `step_b_catalogue.py` | `bis_master_catalogue.jsonl` | older server-rendered portal |
| B2 | `step_b2_catalogue_playwright.py` | same file, merged | newer JS portal (~23k standards in total) |
| C2 | `step_c2_fetch_free_pdfs.py` | `pdfs/IS_*.pdf` | opt-in, headed browser: **you** log in and solve each captcha; free-download standards only |
| C | `step_c_link.py` | `manifest.csv`, `missing_pdfs.csv` | links PDFs to product + catalogue metadata |
| D | `step_d_parse_docling.py` | `parsed/*.txt` | Docling → clause-numbered text, watermark lines dropped, tables kept as `\| a \| b \|` rows |
| ingest | `python bis_assistant.py ingest corpus` | `index.pkl` | uses `parsed/` when present, `pdfs/` and `docs/` PDFs, `BIS_*.txt`, CRS rows |

Standards text is BIS copyright: Step C2 only automates the clicks inside your own logged-in session, never the login, captcha or paywall, and you should check the portal's terms of use. You can also download PDFs by hand into `corpus/pdfs/` (`IS_302-1.pdf`, `IS_10322-5-1.pdf`) and run Step C; `missing_pdfs.csv` lists what is still needed.

**Qdrant (dense half of the hybrid):** `BIS_QDRANT=qdrant_db python bis_assistant.py ingest corpus` (local dir, `http://host:6333`, or `:memory:`); BM25 + RRF + rerank are unchanged. Use it with `ingest --catalogue` at ~23k rows.

Caveats: the scraper parsers and selectors are tested on fixtures, not run against the live sites (the sandbox this was built in cannot reach them). Check the row counts each step prints; Step B warns when parsed rows fall short of a page's stated total (try `--playwright`). CRS rows with a blank IS cell inherit the row above and are flagged `is_inherited`. Standards published after 1 Oct 2025 are on BIS's newer portal.
`eval/questions.jsonl` entries with `"requires": "<file>"` are skipped when that corpus file is absent (`BIS_QCO_Guidance.txt`, `BIS_SchemeX_FAQ.txt`); the matching tests skip too.

## UI
`app.py` (Streamlit) follows the RailGuard reference design: light slate theme (`.streamlit/config.toml`), top nav bar with status pill and stat cards, sidebar sections (Knowledge Base, Assistant Settings, Pipeline Status), pill tabs, card panels with empty states. The Pipeline Trace tab shows router decision, retrieved clauses and firewall attempts for the latest answer.

## RAG quality features
| Feature | Where | What it does |
|---|---|---|
| Abstain | `answer_query`, `coverage_set` | Says "not found in the indexed documents" when confidence is below the threshold (sidebar slider / `BIS_MIN_CONF`, default **0.6**) or when a named IS code is not in the knowledge base. |
| Confidence = the question's own words | `anchors`, `coverage_set`, `EQUIV`, `REQUIRED` | Confidence is the share of the question's content words (generic ones like *bis / product / registration* excluded) found in the retrieved text. **Rewrites earn nothing**: "fake" → "registration, R-number…" widens the search but cannot make a chunk look relevant. Synonyms of the user's own word (`charger` = `adaptor`, `fake` = `counterfeit`) are listed in `EQUIV`. Intent words in `REQUIRED` (*complain, grievance, penalty, apply, validity, fee*), matched on the raw question because words like "apply" are stopwords, must appear in the retrieved text (one word of their family) or confidence is 0. The stem matcher no longer treats `complain` ≈ `compliance`. |
| Complaint intent | `COMPLAINT_RE`, `SOURCE_ONLY` | "complain / grievance / report a fake…" is routed to intent `complaint` and may be answered **only** from FAQ / consumer documents (`DOC …FAQ / Consumer / Grievance / Complaint`). None indexed, or none mentions complaints → abstain, with no invented procedure or contact details. |
| Procedure intent | `PROCEDURE_RE`, `SOURCE_ONLY` | "how do I apply for a licence / how long is it valid / fees" may be answered only from BIS documents (`DOC …`), never from a standard's clause that merely mentions a licence number. |
| Clarify | `needs_product` | A coverage / standard / sampling question that names nothing it is about ("Do I need BIS registration?", "What sampling plan applies?") gets "Which product do you mean?" instead of a guess (`result["clarify"]`, no sources). A named-but-unknown product still abstains. |
| Product → standard → clause | `expand_via_products` | A product row (e.g. laptops) pulls in the most relevant clauses of its listed standards. Shown as "Via: product → standard" in Pipeline Trace. |
| Parent-child chunks | `chunk_document` | Search matches small clauses; the model and UI also get the full section (`Chunk.parent`). |
| Versions | `SUPERSEDED_BY:` header / manifest column | Superseded clauses are excluded from retrieval unless nothing else matches; answers then carry a warning. |
| Query rewriting | `REWRITES` | Rule-based: "charger" → "power adaptors", "fake" → registration / R-number vocabulary, etc. Add your own rules. |
| Per-sentence firewall | `analyze`, `firewall` | Each sentence must cite a retrieved clause, use only numbers found in that clause (or the question), and be lexically supported by it. |
| Evaluation gate | `python evaluate.py` | hit@1/4, MRR, abstention recall, false-abstain rate, clarify recall, false-clarify rate, first-draft pass rate, faithfulness, plus GAIN / SUSPECT / FIXED / REGRESSION vs the previous run. Exits non-zero below thresholds; writes `eval/last_run.json`. |

`eval/questions.jsonl` (one JSON object per line); run `python evaluate.py` after every change:

| Line | Meaning |
|---|---|
| `{"q": ..., "gold": "text in the right chunk"}` | answerable; checked by hit@1 / hit@4 / MRR |
| `{"q": ..., "expect": "abstain"}` (or `"answerable": false`) | must say "not found" |
| `{"q": ..., "expect": "clarify"}` | must ask which product is meant |
| `{"q": ..., "answerable_when": "BIS_X.txt", "gold": null, "gold_source": "FAQ"}` | must **abstain while `corpus/BIS_X.txt` is absent, then answer once it exists**. `gold` is a phrase from the real page; until you set it, the question passes when it is answered from a chunk whose code matches `gold_source`, and the run prints `[todo]` for it |
| `"requires": "BIS_X.txt"` | skipped while that file is absent |

Each run saves per-question outcomes to `eval/last_run.json`; the next run lists **GAIN** (abstained → answered, correct), **SUSPECT** (answered, but not from the expected text/source), **FIXED** and **REGRESSION**. The gate fails on regressions and suspect answers. `eval/before_a2.json` is the snapshot taken before any FAQ page was scraped.

### After scraping the FAQ pages (Step A2)
    make faq                                      # A2 for Consumer_FAQ + Industry_FAQ -> rebuild index -> eval vs eval/before_a2.json
    make faq A2_ARGS="--playwright --refresh"     # if the page needs JavaScript or an earlier run cached an empty page
    python run_pipeline.py --faq [--playwright-docs --refresh]     # same, cross-platform
Then open `corpus/BIS_Consumer_FAQ.txt`, copy a phrase from the real answer into the `gold` field of the `answerable_when` questions (`python evaluate.py --suggest-gold` prints the retrieved passages). A2 saves a page only if it yielded 200+ characters of text (`--min-chars`), exits non-zero when nothing was saved, and merges `docs_manifest.csv` instead of overwriting it.
