"""BIS Standards Assistant: Streamlit UI (design language from the RailGuard reference project).  streamlit run app.py"""
import html
import os
from pathlib import Path

import pandas as pd
import streamlit as st

import bis_assistant as b

ROOT = Path(__file__).parent
CORPUS, INDEX = ROOT / "corpus", ROOT / "index.pkl"

st.set_page_config(page_title="BIS Standards Assistant", layout="wide", initial_sidebar_state="expanded")

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {font-family:'Inter',-apple-system,BlinkMacSystemFont,sans-serif !important;}
[data-testid="stAppViewContainer"] {background-color:#F8FAFC !important;color:#0F172A !important;}
[data-testid="stHeader"] {background:transparent !important;}
[data-testid="stSidebar"] {background-color:#FFFFFF !important;border-right:1px solid #E2E8F0 !important;}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] div {color:#0F172A;}
.sb-heading {font-size:.75rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#64748B !important;margin:0 0 .6rem 0;display:block;}
[data-baseweb="select"] > div, [data-baseweb="input"] {background-color:#F8FAFC !important;border:1px solid #CBD5E1 !important;border-radius:8px !important;color:#0F172A !important;}
[data-baseweb="select"] * {color:#0F172A !important;background-color:transparent !important;}
[data-baseweb="popover"] ul, [data-baseweb="menu"] {background-color:#FFFFFF !important;border:1px solid #CBD5E1 !important;}
[data-baseweb="input"] input {background-color:transparent !important;color:#0F172A !important;}
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {border-radius:8px !important;font-weight:600 !important;font-size:.88rem !important;min-height:2.6rem !important;border:1px solid #CBD5E1 !important;background-color:#FFFFFF !important;color:#0F172A !important;transition:all .15s ease !important;}
.stButton > button:hover, .stDownloadButton > button:hover {background-color:#F1F5F9 !important;border-color:#94A3B8 !important;}
button[kind="primary"], button[kind="primaryFormSubmit"] {background-color:#2563EB !important;color:#FFFFFF !important;border:none !important;box-shadow:0 1px 3px rgba(37,99,235,.2) !important;}
button[kind="primary"] p, button[kind="primaryFormSubmit"] p {color:#FFFFFF !important;}
button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {background-color:#1D4ED8 !important;}
[data-baseweb="slider"] [role="slider"] {background-color:#2563EB !important;}
.nav-bar {background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:1rem 1.4rem;display:flex;align-items:center;justify-content:space-between;box-shadow:0 1px 3px rgba(0,0,0,.05);margin-bottom:1.25rem;gap:1rem;flex-wrap:wrap;}
.nav-brand {display:flex;align-items:center;gap:.9rem;}
.nav-logo-badge {width:38px;height:38px;background-color:#2563EB;color:#FFFFFF;font-weight:700;font-size:.95rem;border-radius:8px;display:flex;align-items:center;justify-content:center;}
.nav-brand-text h1 {font-size:1.25rem;font-weight:700;color:#0F172A;margin:0;padding:0;letter-spacing:-.02em;line-height:1.2;}
.nav-brand-text p {font-size:.8rem;color:#64748B;margin:2px 0 0 0;}
.nav-right {display:flex;align-items:center;gap:.75rem;flex-wrap:wrap;}
.status-pill {display:inline-flex;align-items:center;gap:.45rem;padding:.35rem .85rem;border-radius:9999px;font-size:.78rem;font-weight:600;}
.status-standby {background:#F1F5F9;color:#475569;border:1px solid #CBD5E1;}
.status-running {background:#EFF6FF;color:#2563EB;border:1px solid #BFDBFE;}
.status-ok {background:#F0FDF4;color:#16A34A;border:1px solid #BBF7D0;}
.status-alert {background:#FEF2F2;color:#DC2626;border:1px solid #FECACA;}
.status-dot {width:6px;height:6px;border-radius:50%;background-color:currentColor;}
.stat-card {background-color:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:.35rem .8rem;text-align:right;}
.stat-card .s-num {font-size:1rem;font-weight:700;color:#0F172A;font-variant-numeric:tabular-nums;line-height:1.1;}
.stat-card .s-label {font-size:.65rem;font-weight:600;text-transform:uppercase;color:#64748B;letter-spacing:.05em;}
.feed-header {display:flex;align-items:center;justify-content:space-between;padding:.75rem 1rem;background:#FFFFFF;border:1px solid #E2E8F0;border-bottom:none;border-top-left-radius:10px;border-top-right-radius:10px;margin-top:.5rem;}
.feed-title {font-size:.9rem;font-weight:600;color:#0F172A;}
.feed-tag {font-size:.7rem;font-weight:600;padding:.2rem .55rem;border-radius:9999px;margin-left:.35rem;}
.tag-neutral {background:#F1F5F9;color:#475569;border:1px solid #E2E8F0;}
.tag-blue {background:#EFF6FF;color:#2563EB;border:1px solid #BFDBFE;}
.tag-green {background:#F0FDF4;color:#16A34A;border:1px solid #BBF7D0;}
.feed-body {background:#FFFFFF;border:1px solid #E2E8F0;border-bottom-left-radius:10px;border-bottom-right-radius:10px;padding:1rem 1.1rem;margin-bottom:1rem;font-size:.92rem;line-height:1.6;}
.q-bubble {background:#2563EB;color:#FFFFFF;border-radius:10px;padding:.65rem .95rem;margin:.5rem 0 .5rem 18%;font-size:.92rem;}
.ans-head {font-weight:700;color:#0F172A;margin-bottom:.4rem;}
.ans-item {font-weight:600;color:#0F172A;margin-top:.7rem;}
.ans-sub {font-size:.85rem;color:#475569;padding-left:.9rem;border-left:2px solid #E2E8F0;margin:.15rem 0 0 .2rem;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;}
.cite-chip {display:inline-block;background:#EFF6FF;color:#2563EB;border:1px solid #BFDBFE;border-radius:6px;padding:0 .4rem;font-size:.76rem;font-weight:600;white-space:nowrap;}
.empty-placeholder {min-height:260px;background:#FFFFFF;border:1px solid #E2E8F0;border-bottom-left-radius:10px;border-bottom-right-radius:10px;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:2rem;text-align:center;}
.empty-placeholder p {font-size:.92rem;font-weight:600;color:#0F172A;margin:0;}
.empty-placeholder span {font-size:.8rem;color:#64748B;max-width:320px;margin-top:.35rem;line-height:1.45;}
.meta-box {background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:.65rem .85rem;margin:.5rem 0 .85rem 0;}
.meta-box .meta-name {font-size:.84rem;font-weight:600;color:#0F172A;margin-bottom:2px;}
.meta-box .meta-details {font-size:.75rem;color:#64748B;}
.stTabs [data-baseweb="tab-list"] {gap:6px;background-color:#F1F5F9 !important;padding:4px;border-radius:8px;}
.stTabs [data-baseweb="tab"] {border-radius:6px;font-weight:600;font-size:.85rem;color:#64748B;padding:6px 14px;}
.stTabs [aria-selected="true"] {background-color:#FFFFFF !important;color:#2563EB !important;box-shadow:0 1px 2px rgba(0,0,0,.05) !important;}
.block-container {max-width:1560px;padding-top:1rem;padding-bottom:2rem;}
"""
st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)

EXAMPLES = ["Are wireless headphones covered under CRS?",
            "Which standard applies to mobile phones under compulsory registration?",
            "What sampling plan applies to IS 99001 for a lot of 200 units? (demo standard)"]


# ───────────── state & resources ─────────────
@st.cache_resource(show_spinner="Loading knowledge base…")
def get_kb():
    return b.load_kb(INDEX) if INDEX.exists() else b.ingest(str(CORPUS), INDEX)

@st.cache_resource(show_spinner=False)
def get_reranker():
    return b.Reranker()

@st.cache_data
def load_products():
    rows = b._jsonl(CORPUS / "crs_products.jsonl")
    return pd.DataFrame([{"Sl.": r["sl_no"], "Product": r["product"],
                          "Applicable standards": " OR ".join(r["is_alternatives_text"]) or "-",
                          "QCO date": r["qco_date"] or "-", "Standard inferred": r["is_inherited"]} for r in rows])

for k, v in {"history": [], "queued": None}.items():
    st.session_state.setdefault(k, v)

kb, reranker = get_kb(), get_reranker()
chunks = kb.chunks
n_std = len({c.is_code for c in chunks})
last = st.session_state.history[-1]["res"] if st.session_state.history else None


def pill(cls, text):
    return f'<span class="status-pill status-{cls}"><span class="status-dot"></span>{text}</span>'

def render_answer(text):
    t = b.CITE_RE.sub(lambda m: f'<span class="cite-chip">{m.group(1)} · cl. {m.group(2)}</span>', html.escape(text))
    out = []
    for line in t.split("\n"):
        if line.startswith("- "):
            out.append('<div class="ans-item">' + line[2:] + "</div>")
        elif line.startswith("  "):
            out.append('<div class="ans-sub">' + line.strip() + "</div>")
        else:
            out.append('<div class="ans-head">' + line + "</div>")
    return "".join(out)


# ───────────── sidebar ─────────────
with st.sidebar:
    st.markdown('<div class="sb-heading">Knowledge Base</div>', unsafe_allow_html=True)
    docs = len({c.is_code for c in chunks})
    st.markdown(f'<div class="meta-box"><div class="meta-name">{len(chunks)} clauses indexed</div>'
                f'<div class="meta-details">{docs} sources &bull; dense + BM25 hybrid</div></div>', unsafe_allow_html=True)
    ups = st.file_uploader("Add standards (.pdf / .txt)", type=["pdf", "txt"], accept_multiple_files=True,
                           label_visibility="collapsed")
    if st.button("Rebuild index", use_container_width=True, type="primary" if ups else "secondary"):
        for u in ups or []:
            dest = CORPUS / ("pdfs" if u.name.lower().endswith(".pdf") else "")
            dest.mkdir(exist_ok=True); (dest / u.name).write_bytes(u.getbuffer())
        with st.spinner("Re-ingesting…"):
            b.ingest(str(CORPUS), INDEX)
        get_kb.clear(); st.rerun()
    st.caption("Name PDFs by IS number, e.g. IS_302-1.pdf")

    st.markdown("---")
    st.markdown('<div class="sb-heading">Assistant Settings</div>', unsafe_allow_html=True)
    persona_ui = st.selectbox("Who is asking?", ["Auto-detect", "Manufacturer", "Consumer"])
    scheme_ui = st.selectbox("Certification scheme", ["Any", "ISI Mark", "CRS", "Hallmark", "Scheme X"])
    top_k = st.slider("Clauses to retrieve", 2, 8, 4)
    min_conf = st.slider("Abstain below confidence", 0.0, 0.8, b.DEFAULT_MIN_CONF, 0.05, help="Below this, the assistant says it cannot answer instead of guessing")
    demo_on = st.toggle("Include synthetic demo documents", value=False, help="IS 99001 / IS 99002 are fake placeholders for testing")

    st.markdown("---")
    st.markdown('<div class="sb-heading">Pipeline Status</div>', unsafe_allow_html=True)
    llm = "Claude (grounded)" if os.getenv("ANTHROPIC_API_KEY") else "Extractive (no API key)"
    dense = "BGE-M3" if kb.dense.emb.model else "Hashed n-grams (fallback)"
    rerank = "bge-reranker-v2-m3" if reranker.model else "Lexical (fallback)"
    st.markdown(f'<div class="meta-box"><div class="meta-name">Generation: {llm}</div>'
                f'<div class="meta-details">Dense: {dense}<br>Rerank: {rerank}<br>Firewall: always on</div></div>', unsafe_allow_html=True)
    if st.button("Clear conversation", use_container_width=True, disabled=not st.session_state.history):
        st.session_state.history = []; st.rerun()


# ───────────── run queued question ─────────────
if st.session_state.queued:
    q, st.session_state.queued = st.session_state.queued, None
    with st.spinner("Retrieving, reranking and verifying clauses…"):
        res = b.answer_query(kb, reranker, q, persona=None if persona_ui == "Auto-detect" else persona_ui.lower(),
                             scheme=None if scheme_ui == "Any" else scheme_ui, top_k=top_k, include_demo=demo_on, min_conf=min_conf)
    st.session_state.history.append({"q": q, "res": res})
    last = res


# ───────────── nav bar ─────────────
status = (pill("alert", "Firewall fallback used") if last and last["fallback"] else
          pill("running", "Index ready") if chunks else pill("standby", "No index"))
stat = lambda n, l: f'<div class="stat-card"><div class="s-num">{n}</div><div class="s-label">{l}</div></div>'
st.markdown(
    '<div class="nav-bar"><div class="nav-brand"><div class="nav-logo-badge">BIS</div><div class="nav-brand-text">'
    '<h1>BIS Standards Assistant</h1><p>Grounded answers from Indian Standards &middot; every clause verified</p></div></div>'
    f'<div class="nav-right">{status}{stat(len(chunks), "Clauses")}{stat(n_std, "Sources")}{stat(len(st.session_state.history), "Questions")}</div></div>',
    unsafe_allow_html=True)

tab_chat, tab_cat, tab_src, tab_trace = st.tabs(["Assistant", "Product Catalogue", "Knowledge Base", "Pipeline Trace"])

# ───────────── assistant ─────────────
with tab_chat:
    if not st.session_state.history:
        st.markdown('<div class="feed-header"><span class="feed-title">Ask about Indian Standards</span>'
                    '<span><span class="feed-tag tag-neutral">ISI Mark</span><span class="feed-tag tag-neutral">CRS</span>'
                    '<span class="feed-tag tag-neutral">Hallmark</span><span class="feed-tag tag-neutral">Scheme X</span></span></div>'
                    '<div class="empty-placeholder"><p>No questions yet</p><span>Ask about a product, an IS code or a certification '
                    'scheme. Every answer cites clauses and is checked against the source text.</span></div>', unsafe_allow_html=True)
        cols = st.columns(len(EXAMPLES))
        for col, ex in zip(cols, EXAMPLES):
            if col.button(ex, key="ex_" + ex[:20], use_container_width=True):
                st.session_state.queued = ex; st.rerun()
    for item in st.session_state.history:
        res, rt = item["res"], item["res"]["route"]
        st.markdown(f'<div class="q-bubble">{html.escape(item["q"])}</div>', unsafe_allow_html=True)
        tags = (f'<span class="feed-tag tag-blue">{rt.persona}</span><span class="feed-tag tag-neutral">{rt.intent.replace("_", " ")}</span>'
                + (f'<span class="feed-tag tag-neutral">{rt.scheme}</span>' if rt.scheme else ""))
        ver = (pill("running", "Which product?") if res.get("clarify") else
               pill("standby", "Not found in indexed documents") if res.get("abstained") else pill("alert", "Source-extracted (draft rejected)") if res["fallback"] else
               pill("ok", "Citations verified") if res["verified"] else pill("standby", "No sources found"))
        st.markdown(f'<div class="feed-header"><span class="feed-title">Answer</span><span>{tags}</span></div>'
                    f'<div class="feed-body">{render_answer(res["answer"])}<div style="margin-top:.9rem">{ver}</div></div>',
                    unsafe_allow_html=True)
        cited = [c for c in res["chunks"] if c.cite in res["answer"]]
        for c in cited:
            with st.expander(f"{c.cite} · {c.section_title}"):
                st.markdown(f'<span class="feed-tag tag-neutral">{c.certification_scheme}</span>'
                            f'<span class="feed-tag tag-neutral">{c.mandatory_status}</span>'
                            f'<span class="feed-tag tag-neutral">{c.amendment}</span>'
                            f'<span class="feed-tag tag-neutral">{c.effective_year or "year n/a"}</span>', unsafe_allow_html=True)
                st.text(c.text)
                if c.parent and c.parent != c.text:
                    st.caption("Full section"); st.text(c.parent)
    with st.form("ask", clear_on_submit=True):
        c1, c2 = st.columns([8, 1])
        q = c1.text_input("Question", placeholder="Ask about an IS code, QCO, ISI Mark, CRS, Hallmark…", label_visibility="collapsed")
        if c2.form_submit_button("Ask", type="primary", use_container_width=True) and q.strip():
            st.session_state.queued = q.strip(); st.rerun()

# ───────────── product catalogue ─────────────
with tab_cat:
    df = load_products()
    if df.empty:
        st.markdown('<div class="feed-header"><span class="feed-title">CRS compulsory products</span></div><div class="empty-placeholder">'
                    '<p>No product data</p><span>Run data_pipeline/step_a_products.py or seed_crs_snapshot.py</span></div>', unsafe_allow_html=True)
    else:
        search = st.text_input("Search products or IS numbers", placeholder="e.g. laptop, 62368, smart watch")
        only_inf = st.toggle("Show only rows where the standard was inferred from a merged cell")
        view = df[df.apply(lambda r: search.lower() in " ".join(map(str, r.values)).lower(), axis=1)] if search else df
        view = view[view["Standard inferred"]] if only_inf else view
        st.markdown(f'<div class="feed-header"><span class="feed-title">CRS compulsory products</span>'
                    f'<span class="feed-tag tag-blue">{len(view)} of {len(df)} products</span></div>', unsafe_allow_html=True)
        st.dataframe(view, use_container_width=True, hide_index=True, height=480)
        st.download_button("Download CSV", view.to_csv(index=False).encode(), "bis_crs_products.csv", "text/csv")
        st.caption("Source: crsbis.in snapshot. 'Standard inferred' = blank IS cell on the site, taken from the row above: verify.")

# ───────────── knowledge base ─────────────
with tab_src:
    src = pd.DataFrame([{"IS code": c.is_code, "Type": "CRS product row" if c.clause_no.startswith("P") else "Clause",
                         "Scheme": c.certification_scheme, "Status": c.mandatory_status, "Year": c.effective_year or None,
                         "Amendment": c.amendment, "Category": c.product_category} for c in chunks])
    agg = (src.groupby(["IS code", "Type", "Scheme", "Status", "Amendment", "Category"], dropna=False)
              .size().reset_index(name="Chunks").sort_values("IS code"))
    st.markdown(f'<div class="feed-header"><span class="feed-title">Indexed sources</span>'
                f'<span class="feed-tag tag-blue">{len(chunks)} chunks</span></div>', unsafe_allow_html=True)
    st.dataframe(agg, use_container_width=True, hide_index=True, height=420)
    prov = CORPUS / "DATA_SOURCES.md"
    if prov.exists():
        with st.expander("Data provenance"):
            st.markdown(prov.read_text())

# ───────────── pipeline trace ─────────────
with tab_trace:
    if not last:
        st.markdown('<div class="feed-header"><span class="feed-title">Latest query trace</span></div><div class="empty-placeholder">'
                    '<p>Nothing to trace yet</p><span>Ask a question to see the router decision, retrieved clauses and firewall checks.</span></div>',
                    unsafe_allow_html=True)
    else:
        left, right = st.columns([1, 2], gap="medium")
        with left:
            st.markdown('<div class="feed-header"><span class="feed-title">1 · Router</span></div>', unsafe_allow_html=True)
            rt = last["route"]
            st.json({"persona": rt.persona, "intent": rt.intent, "is_codes": rt.is_codes, "scheme": rt.scheme, "category": rt.category,
                     "query_used": last["query_used"], "confidence": last["confidence"], "abstained": last["abstained"], "clarify": last.get("clarify", False)})
            st.markdown('<div class="feed-header"><span class="feed-title">3 · Firewall</span>'
                        f'<span class="feed-tag tag-neutral">{last["attempts"]} attempt(s)</span></div>', unsafe_allow_html=True)
            for i, probs in enumerate(last["firewall_log"], 1):
                st.markdown(pill("ok", f"Attempt {i}: passed") if not probs else pill("alert", f"Attempt {i}: {len(probs)} issue(s)"), unsafe_allow_html=True)
                for p in probs: st.caption("• " + p)
        with right:
            st.markdown('<div class="feed-header"><span class="feed-title">2 · Hybrid retrieval → RRF → rerank</span>'
                        f'<span class="feed-tag tag-blue">top {len(last["chunks"])}</span></div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([{"Rank": i, "Citation": c.cite, "Section": c.section_title, "Via": "product → standard" if c.id in last["expanded_ids"] else "search", "Scheme": c.certification_scheme,
                                        "Text": c.text.replace("\n", " ")[:160]} for i, c in enumerate(last["chunks"], 1)]),
                         use_container_width=True, hide_index=True)
