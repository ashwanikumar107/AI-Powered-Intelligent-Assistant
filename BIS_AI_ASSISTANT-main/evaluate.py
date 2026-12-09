"""RAG evaluation + regression gate.
    python evaluate.py [--index] [--corpus corpus] [--baseline eval/last_run.json] [--suggest-gold]
                       [--min-hit4 0.8 --min-abstain 0.8 --max-false-abstain 0.1 --min-faith 0.95 --min-clarify 0.8 --max-false-clarify 0.1]

Question format, one JSON object per line in eval/questions.jsonl:
  {"q": "...", "gold": "text that must appear in a retrieved chunk"}          answerable (default; gold optional, see below)
  {"q": "...", "answerable": false}  or  {"q": "...", "expect": "abstain"}    must abstain ("not found in the indexed documents")
  {"q": "...", "expect": "clarify"}                                           must ask which product is meant instead of answering
  {"q": "...", "requires": "BIS_X.txt", ...}                                  skipped while corpus/BIS_X.txt is absent
  {"q": "...", "answerable_when": "BIS_X.txt" (or ["BIS_X.txt", "BIS_Y.txt"]: any one), "gold": "phrase", "gold_source": "regex"}
        must ABSTAIN while corpus/BIS_X.txt is absent (the knowledge is not there, so an answer would be a guess) and must ANSWER once
        it exists. `gold` is a phrase copied from the real page; until you have it, leave it null: the question then passes on
        "answered, and cited a chunk whose IS/DOC code matches gold_source" and is listed as needing a gold phrase
        (`python evaluate.py --suggest-gold` prints the retrieved passages to copy it from).
  Optional on any line: "tag": "complaint" (shown in the output).

Metrics: hit@1, hit@4, MRR (questions that have a gold phrase), abstention recall, false-abstain rate, clarify recall, false-clarify
rate, first-draft firewall pass rate, sentence-level faithfulness. Per-question outcomes are saved to eval/last_run.json; the next run
reports GAINS (abstained -> answered, correct), SUSPECT answers, FIXED and REGRESSION outcomes against it, or against --baseline."""
import argparse, json, os, re, sys
import bis_assistant as b


def normalise(x, corpus):
    """Adds `expect` (answer|abstain|clarify) and `pending` (waiting for a document); returns None for questions to skip."""
    has = lambda f: os.path.exists(os.path.join(corpus, f))
    if x.get("requires") and not has(x["requires"]): return None
    x = dict(x)
    x["expect"] = x.get("expect") or ("answer" if x.get("answerable", True) else "abstain")
    x["pending"] = False
    if x.get("answerable_when"):
        x["waits_for"] = [x["answerable_when"]] if isinstance(x["answerable_when"], str) else list(x["answerable_when"])
        x["pending"] = not any(has(f) for f in x["waits_for"])         # a list means: any one of these documents is enough
        x["expect"] = "abstain" if x["pending"] else "answer"
    return x


def outcome(res):
    return "clarified" if res.get("clarify") else "abstained" if res["abstained"] else "answered"


def gold_hit(x, chunks):
    """(position of the gold phrase among retrieved chunks | None, right-source flag for gold-less questions | None)."""
    if x.get("gold"):
        return next((i for i, c in enumerate(chunks) if x["gold"].lower() in c.text.lower()), None), None
    src = x.get("gold_source")
    return None, (any(re.search(src, c.is_code, re.I) for c in chunks) if src else None)


def run(kb, rr, qs, top_k=4):
    out = []
    for x in qs:
        q = x["q"]; route = b.route_query(q)
        ret = b.retrieve_scored(kb, rr, q, route, top_k)
        res = b.answer_query(kb, rr, q)
        pos, src_ok = gold_hit(x, ret.chunks)
        st = outcome(res)
        out.append({"x": x, "res": res, "state": st, "pos": pos, "src_ok": src_ok,
                    "faith": b.faithfulness(res["answer"], res["chunks"], q) if st == "answered" else None})
    return out


def metrics(rows):
    ans = [r for r in rows if r["x"]["expect"] == "answer"]
    unans = [r for r in rows if r["x"]["expect"] == "abstain"]
    clar = [r for r in rows if r["x"]["expect"] == "clarify"]
    gold = [r for r in ans if r["x"].get("gold")]
    got = [r for r in ans if r["state"] == "answered"]
    ratio = lambda n, d, empty=1.0: n / d if d else empty
    return {"hit@1": ratio(sum(r["pos"] == 0 for r in gold), len(gold)),
            "hit@4": ratio(sum(r["pos"] is not None for r in gold), len(gold)),
            "MRR": ratio(sum(1 / (r["pos"] + 1) for r in gold if r["pos"] is not None), len(gold)),
            "abstention_recall": ratio(sum(r["state"] == "abstained" for r in unans), len(unans)),
            "false_abstain_rate": ratio(sum(r["state"] == "abstained" for r in ans), len(ans), 0.0),
            "clarify_recall": ratio(sum(r["state"] == "clarified" for r in clar), len(clar)),
            "false_clarify_rate": ratio(sum(r["state"] == "clarified" for r in ans + unans), len(ans) + len(unans), 0.0),
            "first_draft_pass": ratio(sum(not r["res"]["firewall_log"][0] for r in got), len(got)),
            "faithfulness": ratio(sum(r["faith"] for r in got), len(got))}


def mark(r):
    x, s = r["x"], r["state"]
    if x["expect"] == "answer":
        right = s == "answered" and (r["pos"] is not None if x.get("gold") else r["src_ok"] is not False)
    else:
        right = s == {"abstain": "abstained", "clarify": "clarified"}[x["expect"]]
    return "✓" if right else "✗"


def compare(rows, prev):
    """Outcome changes since the baseline, judged against what each question SHOULD do:
       gain       abstained -> answered and correct (the document now supplies the answer)
       suspect    abstained -> answered but wrong (answered without the gold text / wrong source)
       fixed      answered -> abstained/clarified and that is what the question expects
       regression answered -> abstained/clarified on a question that should be answered"""
    out = {"gain": [], "suspect": [], "fixed": [], "regression": []}
    for r in rows:
        before = prev.get(r["x"]["q"]); now = r["state"]; ok = mark(r) == "✓"
        if before == "abstained" and now == "answered": out["gain" if ok else "suspect"].append(r)
        elif before == "answered" and now != "answered": out["fixed" if ok else "regression"].append(r)
    return out


def suggest_gold(rows):
    todo = [r for r in rows if r["x"]["expect"] == "answer" and not r["x"].get("gold") and r["state"] == "answered"]
    for r in todo:
        print(f"\n[gold needed] {r['x']['q']}")
        for c in r["res"]["chunks"][:3]:
            print(f"   {c.cite}  {c.text.replace(chr(10), ' ')[:220]}")
    return todo


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-hit4", type=float, default=0.8); ap.add_argument("--min-abstain", type=float, default=0.8)
    ap.add_argument("--max-false-abstain", type=float, default=0.1); ap.add_argument("--min-faith", type=float, default=0.95)
    ap.add_argument("--min-clarify", type=float, default=0.8); ap.add_argument("--max-false-clarify", type=float, default=0.1)
    ap.add_argument("--questions", default="eval/questions.jsonl"); ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--index", action="store_true", help="use existing index.pkl")
    ap.add_argument("--baseline", default="eval/last_run.json", help="earlier run to report gains/regressions against")
    ap.add_argument("--out", default="eval/last_run.json"); ap.add_argument("--suggest-gold", action="store_true")
    a = ap.parse_args(argv)

    prev = {}
    if os.path.exists(a.baseline):                                   # read before this run overwrites it
        try: prev = json.load(open(a.baseline, encoding="utf-8")).get("questions", {})
        except (ValueError, OSError): prev = {}

    kb = b.load_kb() if a.index else b.ingest(a.corpus, out="/tmp/eval_index.pkl")
    rr = b.Reranker()
    raw = [json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip()]
    qs = [n for n in (normalise(x, a.corpus) for x in raw) if n]
    skipped = [x for x in raw if x.get("requires") and not os.path.exists(os.path.join(a.corpus, x["requires"]))]
    if skipped: print(f"[skip] {len(skipped)} questions need corpus files that are absent: {sorted({x['requires'] for x in skipped})}")
    pending = [x for x in qs if x["pending"]]
    if pending: print(f"[wait] {len(pending)} questions must abstain until their document exists: {sorted({f for x in pending for f in x['waits_for']})}")

    rows = run(kb, rr, qs)
    for r in rows:
        x = r["x"]; tag = f" [{x['tag']}]" if x.get("tag") else ""
        note = {"abstain": "  [should abstain]", "clarify": "  [should clarify]"}.get(x["expect"], "")
        if x["pending"]: note = f"  [abstain until {' or '.join(x['waits_for'])}]"
        print(mark(r), x["q"] + note + tag, f"→ {r['state']}", f"conf={r['res']['confidence']}")
    m = metrics(rows)
    print("\n" + "  ".join(f"{k} {v:.2f}" for k, v in m.items()))

    ch = compare(rows, prev)
    if prev:
        for r in ch["gain"]: print(f"GAIN        {r['x']['q']}   abstained → answered (correct)")
        for r in ch["suspect"]:
            src = ", ".join(sorted({c.is_code for c in r["res"]["chunks"]})) or "?"
            why = (f"it should still abstain, but it answered from [{src}]: if that document legitimately covers it, add it to answerable_when"
                   if r["x"]["expect"] != "answer" else f"it answered from [{src}], not the expected gold text / source")
            print(f"SUSPECT     {r['x']['q']}   {why}")
        for r in ch["fixed"]: print(f"FIXED       {r['x']['q']}   answered → {r['state']} (as expected)")
        for r in ch["regression"]: print(f"REGRESSION  {r['x']['q']}   answered → {r['state']}, but it should be answered")
        if not any(ch.values()): print("No outcome changes since the baseline run.")
    for r in rows:
        if r["x"]["expect"] == "answer" and r["x"].get("answerable_when") and not r["x"].get("gold"):
            print(f"[todo] document now exists: set a gold phrase from the real page for: {r['x']['q']}")
    if a.suggest_gold: suggest_gold(rows)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"metrics": m, "questions": {r["x"]["q"]: r["state"] for r in rows}}, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    checks = [("hit@4", m["hit@4"] >= a.min_hit4), ("abstention_recall", m["abstention_recall"] >= a.min_abstain),
              ("false_abstain_rate", m["false_abstain_rate"] <= a.max_false_abstain), ("faithfulness", m["faithfulness"] >= a.min_faith),
              ("clarify_recall", m["clarify_recall"] >= a.min_clarify), ("false_clarify_rate", m["false_clarify_rate"] <= a.max_false_clarify),
              ("regressions", not ch["regression"]), ("suspect_answers", not ch["suspect"])]
    fails = [k for k, ok in checks if not ok]
    print("GATE: PASS" if not fails else f"GATE: FAIL ({', '.join(fails)})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
