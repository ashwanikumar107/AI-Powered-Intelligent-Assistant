"""End-to-end collection + indexing, cross-platform (Windows / macOS / Linux).
   python run_pipeline.py                       # automatic steps only
   python run_pipeline.py --with-playwright     # + step B2 catalogue (newer portal)
   python run_pipeline.py --with-download       # + step C2 (opens a browser; you log in and solve captchas)
   python run_pipeline.py --only docs parse ingest
   python run_pipeline.py --faq                 # Step A2 for Consumer_FAQ + Industry_FAQ only, rebuild index, eval (gains vs eval/before_a2.json)
   python run_pipeline.py --faq --playwright-docs --refresh     # FAQ pages that render with JavaScript / a cached empty page
Order: products(A) -> docs(A2) -> consumer(E) -> catalogue(B) -> [catalogue-pw(B2)] -> [download(C2)] -> link(C) -> parse(D) -> ingest -> eval.
A failing step is reported and the rest continue, because later steps work with whatever earlier ones produced."""
import argparse, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; DP = HERE / "data_pipeline"
STEPS = [("products", DP, ["step_a_products.py", "--out", "../corpus"], "auto"),
         ("docs", DP, ["step_a2_documents.py", "--out", "../corpus"], "auto"),
         ("consumer", DP, ["step_e_consumer_services.py", "--out", "../corpus"], "auto"),
         ("catalogue", DP, ["step_b_catalogue.py", "--out", "../corpus"], "auto"),
         ("catalogue-pw", DP, ["step_b2_catalogue_playwright.py", "--out", "../corpus"], "playwright"),
         ("download", DP, ["step_c2_fetch_free_pdfs.py", "--corpus", "../corpus"], "download"),
         ("link", DP, ["step_c_link.py", "--corpus", "../corpus"], "auto"),
         ("parse", DP, ["step_d_parse_docling.py", "--corpus", "../corpus"], "auto"),
         ("ingest", HERE, ["bis_assistant.py", "ingest", "corpus"], "auto"),
         ("eval", HERE, ["evaluate.py", "--index"], "auto")]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--with-playwright", action="store_true"); ap.add_argument("--with-download", action="store_true")
    ap.add_argument("--only", nargs="*", choices=[s[0] for s in STEPS])
    ap.add_argument("--docs", nargs="*", help="restrict Step A2 to these sources, e.g. --docs Consumer_FAQ Industry_FAQ")
    ap.add_argument("--faq", action="store_true", help="shortcut: --docs Consumer_FAQ Industry_FAQ --only docs ingest eval")
    ap.add_argument("--playwright-docs", action="store_true", help="Step A2 renders pages with a browser (JavaScript pages)")
    ap.add_argument("--refresh", action="store_true", help="Step A2 ignores cached pages"); ap.add_argument("--catalogue", action="store_true", help="also index all ~23k catalogue rows (use BIS_QDRANT)")
    a = ap.parse_args(); failed = []
    if a.faq: a.docs, a.only = a.docs or ["Consumer_FAQ", "Industry_FAQ", "Consumer_How_To_Complain", "Consumer_Protection"], a.only or ["docs", "consumer", "ingest", "eval"]
    for name, cwd, cmd, kind in STEPS:
        if a.only and name not in a.only: continue
        if not a.only and ((kind == "playwright" and not a.with_playwright) or (kind == "download" and not a.with_download)): print(f"--- skip {name} (opt-in)"); continue
        if name == "ingest" and a.catalogue: cmd = cmd + ["--catalogue"]
        if name == "docs": cmd = cmd + (["--only"] + a.docs if a.docs else []) + (["--playwright"] if a.playwright_docs else []) + (["--refresh"] if a.refresh else [])
        if name == "eval" and a.faq:
            cmd = cmd + ["--suggest-gold"] + (["--baseline", "eval/before_a2.json"] if (HERE / "eval" / "before_a2.json").exists() else [])
        print(f"\n=== {name}: {' '.join(cmd)}"); rc = subprocess.call([sys.executable] + cmd, cwd=cwd)
        if rc: failed.append(name); print(f"[!] {name} exited with {rc}")
    print("\nDone." + (f" Failed: {', '.join(failed)}" if failed else " All steps OK.")); sys.exit(1 if failed else 0)

if __name__ == "__main__": main()
