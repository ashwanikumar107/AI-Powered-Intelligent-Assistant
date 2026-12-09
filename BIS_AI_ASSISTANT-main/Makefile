all:            # automatic end-to-end (collect -> parse -> index -> eval)
	python run_pipeline.py
data:
	cd data_pipeline && python step_a_products.py && python step_a2_documents.py && python step_b_catalogue.py && python step_c_link.py
docs:           # QCOs, scheme manuals, FAQs, circulars -> corpus/BIS_*.txt + corpus/docs/*.pdf
	cd data_pipeline && python step_a2_documents.py
faq:            # Step A2 for the two FAQ pages -> rebuild index -> eval; reports gains vs eval/before_a2.json. e.g. make faq A2_ARGS="--playwright --refresh"
	cd data_pipeline && python step_a2_documents.py --only Consumer_FAQ Industry_FAQ $(A2_ARGS)
	python bis_assistant.py ingest corpus
	python evaluate.py --index --baseline eval/before_a2.json --suggest-gold
consumer:       # verified complaint / verification seed docs (step E) -> rebuild index
	cd data_pipeline && python step_e_consumer_services.py
	python bis_assistant.py ingest corpus
catalogue-pw:   # newer standards portal (needs: pip install playwright && playwright install chromium)
	cd data_pipeline && python step_b2_catalogue_playwright.py
fetch-free:     # headed browser: you log in + solve captchas
	cd data_pipeline && python step_c2_fetch_free_pdfs.py && python step_c_link.py
parse:
	cd data_pipeline && python step_d_parse_docling.py
snapshot:
	python data_pipeline/seed_crs_snapshot.py
ingest:
	python bis_assistant.py ingest corpus
serve:
	python server.py
test:
	python -m pytest -q tests
eval:
	python evaluate.py
demo:
	python bis_assistant.py demo
ui:
	streamlit run app.py
