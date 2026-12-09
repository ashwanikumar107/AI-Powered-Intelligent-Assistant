#!/usr/bin/env python3
"""
BIS Intelligent Assistant: reference implementation of the two-flow architecture.

OFFLINE  : parse -> clause-aware chunk -> metadata tag -> dense index + BM25 index
ONLINE   : persona/intent router -> hybrid retrieval -> RRF -> cross-encoder rerank
           -> grounded generation -> citation & hallucination firewall (loop)

Heavy components are pluggable and auto-detected:
  BGE-M3 embeddings    : pip install sentence-transformers   (BAAI/bge-m3)
  bge-reranker-v2-m3   : pip install sentence-transformers   (CrossEncoder)
  LLM generation       : pip install anthropic + ANTHROPIC_API_KEY
Without them, lightweight fallbacks (hashed n-gram vectors, lexical reranker,
extractive answers) keep the whole pipeline runnable offline.

Usage:
  python bis_assistant.py ingest  corpus/            # .txt / .pdf files -> index.pkl
  python bis_assistant.py ask "What is the sampling plan for IS 99001 for a lot of 200?"
  python bis_assistant.py demo
"""
import argparse, csv, json, math, os, pickle, re, sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path

INDEX_PATH = Path("index.pkl")
DEFAULT_MIN_CONF = 0.6    # share of the question's own words the retrieved text must contain. 0.4 let "GST rate on mobile phones" through (2 of 4 words).
LLM_MODEL = os.getenv("BIS_LLM_MODEL", "claude-sonnet-5-5")

# ───────────────────────── helpers ─────────────────────────
IS_RE = re.compile(
    r"\bIS(?:/[A-Z]{2,4})*\s*:?\s*(\d{2,5})"
    r"(?:\s*\(\s*Part\s*(\d+)(?:\s*/\s*Sec(?:tion)?\s*(\d+))?\s*\)"      # IS 302 (Part 1), IS 10322 (Part 5/Sec 1)
    r"|\s*-\s*(\d+)(?:\s*-\s*(\d+))?"                                    # IS 302-2-26
    r"|\s*:\s*Part\s*(\d+)(?:\s*:\s*Sec(?:tion)?\s*(\d+))?)?", re.I)      # IS 10118 : Part 2 : 1982

def norm_is(m):
    part, sec = m.group(2) or m.group(4) or m.group(6), m.group(3) or m.group(5) or m.group(7)
    return f"IS {m.group(1)}" + (f"-{part}" if part else "") + (f"-{sec}" if sec else "")

def parse_is_refs(text):
    """[{'is_code': 'IS 99001', 'year': 2008|None}] for every IS reference in text."""
    out = []
    for m in IS_RE.finditer(text):
        y = re.match(r"\s*:\s*((?:19|20)\d{2})\b", text[m.end():])
        out.append({"is_code": norm_is(m), "year": int(y.group(1)) if y else None})
    return out

def find_is_codes(text):
    return list(dict.fromkeys(r["is_code"] for r in parse_is_refs(text)))

def tokenize(text):
    """Keeps IS identifiers as single exact tokens (e.g. 'is_302-1')."""
    toks = []
    for code in find_is_codes(text):
        toks.append(code.lower().replace(" ", "_"))
    plain = IS_RE.sub(" ", text.lower())
    def stem(t):   # light plural stemming
        if len(t) > 4 and t.endswith(("ches", "shes", "xes", "sses")): return t[:-2]
        return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t
    toks += [stem(t) for t in re.findall(r"[a-z]+|\d+(?:\.\d+)*", plain)]
    return toks

# ───────────────────────── data model ─────────────────────────
@dataclass
class Chunk:
    id: str
    text: str
    is_code: str
    section_title: str
    clause_no: str
    amendment: str
    product_category: str = "general"
    certification_scheme: str = "unspecified"
    mandatory_status: str = "unspecified"
    effective_year: int = 0
    parent: str = ""            # full section text (parent chunk) shown to the model/UI
    superseded: bool = False
    superseded_by: str = ""
    source_url: str = ""         # where the text came from (BIS web pages / PDFs)

    @property
    def cite(self):
        return f"[{self.is_code}, cl. {self.clause_no}]"

# ═════════════════ OFFLINE FLOW ═════════════════
# 1. Layout-aware parser -------------------------------------------------
def parse_document(path: Path):
    """Returns raw text where table rows are kept contiguous as '| a | b |' lines.
    PDFs use pdfplumber (tables extracted as units, never split mid-row);
    scanned PDFs need an OCR engine (e.g. PaddleOCR / Tesseract) plugged in here."""
    if path.suffix.lower() == ".pdf":
        try:
            import pdfplumber
        except ImportError:
            sys.exit("pip install pdfplumber to ingest PDFs")
        out = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables()
                out.append(page.extract_text() or "")
                for t in tables:
                    out += ["| " + " | ".join(c or "" for c in row) + " |" for row in t]
        return "\n".join(out)
    return path.read_text(encoding="utf-8")

# 2. Clause-aware hierarchical chunker -----------------------------------
HEADER_RE = re.compile(r"^(IS|TITLE|AMENDMENT|SCHEME|STATUS|YEAR|SUPERSEDED_BY|SOURCE|RETRIEVED)\s*:\s*(.+)$", re.I)
CLAUSE_RE = re.compile(r"^(\d+(?:\.\d+)*)\s+(\S.*)$")

def prose_chunks(lines):
    """Fallback for documents without numbered clauses: '#' headings start a section, each paragraph is a chunk (short ones merge)."""
    out, sec, buf = [], "Overview", []
    def flush():
        nonlocal buf
        t = " ".join(buf).strip()
        if t: out.append((f"S{len(out) + 1}", sec, t))
        buf = []
    for line in lines:
        l = line.strip()
        if l.startswith("#"): flush(); sec = l.lstrip("# ").strip() or sec
        elif not l:
            if sum(map(len, buf)) >= 80: flush()
        else:
            buf.append(l)
            if sum(map(len, buf)) > 1200: flush()
    flush()
    return out

def chunk_document(raw: str, source: str, meta: dict = None):
    hdr, body = {}, []
    for line in raw.splitlines():
        m = HEADER_RE.match(line.strip())
        if m and not body:
            hdr[m.group(1).upper()] = m.group(2).strip()
        else:
            body.append(line)
    hdr.update({k: str(v) for k, v in (meta or {}).items() if v})   # manifest overrides
    codes = find_is_codes(hdr.get("IS", "")) or find_is_codes(Path(source).stem.replace("_", " "))
    is_code = codes[0] if codes else "DOC " + re.sub(r"[^A-Za-z0-9\-]+", "-", Path(source).stem).strip("-")   # non-standard BIS document
    amend = hdr.get("AMENDMENT", "Base")

    chunks, section, cur = [], "", None
    def flush():
        if cur and cur["lines"]:
            chunks.append((cur["no"], section, "\n".join(cur["lines"]).strip()))
    for line in body:
        m = CLAUSE_RE.match(line.strip())
        if m:
            flush()
            no, txt = m.groups()
            if "." not in no:           # top-level clause = section title
                section = txt.strip()
            cur = {"no": no, "lines": [txt] if "." in no else []}
            if "." not in no:
                cur = {"no": no, "lines": []}
        elif cur is not None and line.strip():
            cur["lines"].append(line.strip())  # table rows stay with their clause
    flush()

    prose = not chunks
    if prose: chunks = prose_chunks(body)
    by_sec = defaultdict(list)
    for no, sec, text in chunks:
        by_sec[sec].append(f"{no} {text}")
    return [tag_metadata(Chunk(f"{is_code}#{no}", text, is_code, sec, no, amend,
                               parent=("\n".join(by_sec[sec])[:4000] if len(by_sec[sec]) > 1 and not prose else "")), hdr)
            for no, sec, text in chunks]

# 3. Metadata tagging engine ---------------------------------------------
CATEGORIES = {
    "electrical": ["voltage", "appliance", "insulation", "plug", "socket", "cable", "earth"],
    "cement": ["cement", "compressive", "setting time"],
    "steel": ["steel", "tensile", "rebar", "reinforcement"],
    "jewellery": ["hallmark", "gold", "silver", "fineness"],
    "packaged-water": ["drinking water", "turbidity", "coliform"],
    "toys": ["toy", "child"],
}
SCHEMES = {"ISI Mark": ["isi mark", "isi"], "CRS": ["crs", "compulsory registration"],
           "Hallmark": ["hallmark"], "Scheme X": ["scheme x"]}

_has = lambda w, t: re.search(r"\b" + re.escape(w) + r"\b", t) is not None

def tag_metadata(c: Chunk, hdr: dict):
    low = (c.text + " " + hdr.get("TITLE", "")).lower()
    scores = {k: sum(_has(w, low) for w in ws) for k, ws in CATEGORIES.items()}
    best = max(scores, key=scores.get)
    c.product_category = best if scores[best] else "general"
    scheme = hdr.get("SCHEME", "")
    if not scheme:
        scheme = next((k for k, ws in SCHEMES.items() if any(_has(w, low) for w in ws)), "unspecified")
    c.certification_scheme = scheme
    status = hdr.get("STATUS", "").lower()
    c.mandatory_status = status or ("mandatory" if "qco" in low or "mandatory" in low else "unspecified")
    y = re.search(r"\b(19|20)\d{2}\b", hdr.get("YEAR", "") or hdr.get("AMENDMENT", ""))
    c.effective_year = int(y.group(0)) if y else 0
    c.superseded_by = hdr.get("SUPERSEDED_BY", "")
    c.source_url = hdr.get("SOURCE", "")
    c.superseded = bool(c.superseded_by)
    return c

# 4. Dual indexes ---------------------------------------------------------
class Embedder:
    """BGE-M3 if sentence-transformers is present, else hashed char-n-gram vectors."""
    DIM = 2048
    def __init__(self):
        self.model = None
        if os.getenv("BIS_USE_BGE", "1") == "1":
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer("BAAI/bge-m3")
            except Exception:
                pass
    def encode(self, texts):
        if self.model is not None:
            return [list(v) for v in self.model.encode(texts, normalize_embeddings=True)]
        out = []
        for t in texts:
            v = [0.0] * self.DIM
            t = " " + " ".join(tokenize(t)) + " "
            for n in (3, 4, 5):
                for i in range(len(t) - n + 1):
                    v[hash(t[i:i + n]) % self.DIM] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out

class DenseIndex:
    """In-memory cosine store. Swap `add`/`search` for Qdrant / Milvus / Chroma clients in prod."""
    def __init__(self, embedder): self.emb, self.vecs = embedder, []
    def add(self, chunks): self.vecs = self.emb.encode([c.text + " " + c.section_title for c in chunks])
    def search(self, q, allowed, k=20):
        qv = self.emb.encode([q])[0]
        sc = [(i, sum(a * b for a, b in zip(qv, self.vecs[i]))) for i in allowed]
        return [i for i, _ in sorted(sc, key=lambda x: -x[1])[:k]]

class BM25Index:
    def __init__(self, k1=1.5, b=0.75): self.k1, self.b = k1, b
    def add(self, chunks):
        self.docs = [tokenize(c.is_code + " " + c.clause_no + " " + c.section_title + " " + c.text) for c in chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.avg = sum(map(len, self.docs)) / max(len(self.docs), 1)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + .5) / (f + .5)) for t, f in df.items()}
    def search(self, q, allowed, k=20):
        qt, res = tokenize(q), []
        for i in allowed:
            s, dl = 0.0, len(self.docs[i])
            for t in qt:
                f = self.tf[i].get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            if s > 0: res.append((i, s))
        return [i for i, _ in sorted(res, key=lambda x: -x[1])[:k]]

@dataclass
class KnowledgeBase:
    chunks: list = field(default_factory=list)
    dense: DenseIndex = None
    sparse: BM25Index = None
    known_codes: set = field(default_factory=set)

MANIFEST_MAP = {"is_code": "IS", "title": "TITLE", "scheme": "SCHEME", "status": "STATUS",
                "year": "YEAR", "amendment": "AMENDMENT", "superseded_by": "SUPERSEDED_BY", "source_url": "SOURCE"}

def read_manifest(folder):
    """manifest.csv (standards, from step_c_link.py) + docs_manifest.csv (QCO / manual / circular PDFs, from step_a2_documents.py)."""
    out = {}
    for name in ("manifest.csv", "docs_manifest.csv"):
        p = Path(folder) / name
        if p.exists():
            with open(p, encoding="utf-8") as f:
                out.update({r["file"]: {MANIFEST_MAP[k]: v for k, v in r.items() if k in MANIFEST_MAP} for r in csv.DictReader(f)})
    return out

def _jsonl(path):
    if not Path(path).exists(): return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def product_chunks(folder):
    """One chunk per CRS product row, so 'list all products under CRS' style questions work."""
    out = []
    for r in _jsonl(Path(folder) / "crs_products.jsonl"):
        txt = (f"Product: {r['product']}\nApplicable standards: " + " OR ".join(r["is_alternatives_text"] or ["not listed"])
               + f"\nQCO implementation date: {r['qco_date']}"
               + ("\nNote: standard inferred from a merged cell on the CRS site; verify before relying on it." if r.get("is_inherited") else ""))
        c = Chunk(f"CRS#{r['row_id']}", txt, (r["is_codes"] or ["CRS"])[0], "CRS product list", f"P{r['row_id']}", "n/a")
        out.append(tag_metadata(c, {"SCHEME": "CRS", "STATUS": "mandatory", "YEAR": r["qco_date"]}))
    return out

def catalogue_chunks(folder):
    """Published-standards catalogue rows (large: ~23k). Use with a real vector DB."""
    out = []
    for r in _jsonl(Path(folder) / "bis_master_catalogue.jsonl"):
        txt = f"{r['title']}. Amendments: {r.get('amendment', 0)}. Free download: {'yes' if r.get('free_download') else 'no (paid)'}"
        c = Chunk(f"{r['is_code']}#CAT", txt, r["is_code"], r.get("group") or "Catalogue", "CAT", "n/a")
        out.append(tag_metadata(c, {"YEAR": str(r.get("year") or "")}))
    return out

def _pdf_text(p: Path, folder):
    """Docling/clean text from data_pipeline/step_d_parse_docling.py (corpus/parsed/<stem>.txt) if present, else pdfplumber."""
    parsed = Path(folder) / "parsed" / (p.stem + ".txt")
    return parsed.read_text(encoding="utf-8") if parsed.exists() else parse_document(p)

def ingest(folder: str, out=INDEX_PATH, catalogue=False):
    chunks, manifest = [], read_manifest(folder)
    for p in sorted(Path(folder).glob("*")):
        if p.suffix.lower() in (".txt", ".pdf"):
            chunks += chunk_document(parse_document(p), p.name, manifest.get(p.name))
    for sub in ("pdfs", "docs"):                                    # pdfs/ = standards you downloaded; docs/ = QCO / manual / circular PDFs
        for p in sorted((Path(folder) / sub).glob("*.pdf")):
            chunks += chunk_document(_pdf_text(p, folder), p.name, manifest.get(p.name))
    chunks += product_chunks(folder)
    if catalogue: chunks += catalogue_chunks(folder)
    kb = build_kb(chunks)
    with open(out, "wb") as f:
        pickle.dump([asdict(c) for c in chunks], f)
    print(f"Ingested {len(chunks)} chunks from {folder} -> {out}")
    return kb

def build_kb(chunks):
    emb = Embedder()
    if os.getenv("BIS_QDRANT"):                          # e.g. BIS_QDRANT=qdrant_db (local path) | http://host:6333 | :memory:
        from qdrant_index import QdrantDense
        dense = QdrantDense(emb, os.environ["BIS_QDRANT"])
    else:
        dense = DenseIndex(emb)
    kb = KnowledgeBase(chunks, dense, BM25Index())
    kb.dense.add(chunks); kb.sparse.add(chunks)
    kb.known_codes = {c.is_code for c in chunks} | {k for c in chunks for k in find_is_codes(c.text)}
    return kb

def load_kb(path=INDEX_PATH):
    with open(path, "rb") as f:
        return build_kb([Chunk(**d) for d in pickle.load(f)])

# ═════════════════ ONLINE FLOW ═════════════════
# 1. Persona & intent router ---------------------------------------------
MFR = ["manufactur", "factory", "licen", "sampling", "batch", "lot", "test", "bis certification",
       "apply", "production", "plant", "our product", "we produce", "compliance"]
CONSUMER = ["buy", "purchase", "genuine", "fake", "verify", "shop", "customer", "bought", "safe to use", "check if", "complain", "grievance"]
# "complain about a fake charger" is a request for BIS's complaint/grievance procedure, which lives in FAQ / consumer pages, not in clauses.
COMPLAINT_RE = re.compile(r"\b(?:complain\w*|grievance\w*|redress\w*)\b|\breport(?:ing)?\s+(?:a\s+|an\s+|the\s+)?(?:fake|counterfeit|misuse|violation)", re.I)
PROCEDURE_RE = re.compile(r"\b(?:apply|applying|application)\b.*\blicen[cs]e|\blicen[cs]e\b.*\b(?:valid\w*|fees?|renew\w*|period|duration|cost|apply|application)\b"
                          r"|\b(?:fees?|charges)\b.*\b(?:licen[cs]e|certification|registration)\b", re.I)
DOC_SOURCE_RE = re.compile(r"^DOC ")          # BIS pages / manuals / circulars (not standards, not CRS product rows)
COMPLAINT_SOURCE_RE = re.compile(r"^DOC .*(?:FAQ|Consumer|Grievance|Complaint)", re.I)   # chunk is_code of the documents a complaint answer may come from

SOURCE_ONLY = {"complaint": COMPLAINT_SOURCE_RE, "procedure": DOC_SOURCE_RE}     # intent -> the only documents allowed to answer it

@dataclass
class Route:
    persona: str
    intent: str
    is_codes: list
    scheme: str | None
    category: str | None

def route_query(q: str) -> Route:
    low = q.lower()
    m, c = sum(w in low for w in MFR), sum(w in low for w in CONSUMER)
    persona = "consumer" if c > m else "manufacturer"
    intent = ("complaint" if COMPLAINT_RE.search(q) else
              "procedure" if PROCEDURE_RE.search(q) else
              "sampling_plan" if "sampl" in low else
              "verification" if persona == "consumer" else
              "marking" if "mark" in low or "label" in low else "compliance")
    scheme = next((k for k, ws in SCHEMES.items() if any(_has(w, low) for w in ws)), None)
    cat = next((k for k, ws in CATEGORIES.items() if any(_has(w, low) for w in ws)), None)
    return Route(persona, intent, find_is_codes(q), scheme, cat)

# 2. Hybrid retrieval + RRF + cross-encoder rerank -----------------------
def rrf(rank_lists, k=60):
    s = defaultdict(float)
    for lst in rank_lists:
        for r, i in enumerate(lst):
            s[i] += 1.0 / (k + r + 1)
    return [i for i, _ in sorted(s.items(), key=lambda x: -x[1])]

class Reranker:
    """bge-reranker-v2-m3 when available, else lexical-overlap fallback."""
    def __init__(self):
        self.model = None
        if os.getenv("BIS_USE_BGE", "1") == "1":
            try:
                from sentence_transformers import CrossEncoder
                self.model = CrossEncoder("BAAI/bge-reranker-v2-m3")
            except Exception:
                pass
    def score(self, q, chunks):
        if self.model:
            return list(self.model.predict([(q, c.text) for c in chunks]))
        qw = content_words(q)      # recall-oriented lexical fallback: share of question words covered, tiny length tie-break
        out = []
        for c in chunks:
            pw = content_words(chunk_pool(c))
            out.append(len(covered_words(qw, pw)) / max(len(qw), 1) - 1e-4 * len(pw))
        return out

DEMO_RE = re.compile(r"IS 99\d{3}(-\d+)*$")   # reserved fake range used by the synthetic demo documents
STOPWORDS = set("""a an the of for to in on at by is are was were be been being do does did can could should would will shall may
might must i me my we our you your it its this that these those with without and or but if then than so as from into about any all
some what which who whom whose when where why how there here need needs needed require required requires apply applie applies
applicable cover covered covers tell please give explain list show under between since also not no yes get got have has had mean
means kind type""".split())
SHORT_WORDS = {"tv", "pv", "pc"}      # 2-letter words that name products and must not be dropped by the length filter
SCHEME_WORDS = {"CRS": "compulsory registration scheme", "ISI Mark": "isi mark standard mark", "Hallmark": "hallmark hallmarking",
                "Scheme X": "scheme x"}
REWRITES = [  # consumer phrasing -> standards vocabulary (rule-based query rewriting)
    (r"\b(fake|genuine|authentic|duplicate|original)\b", "verify standard mark R-number registration compulsory registration scheme BIS Care"),
    (r"\b(charger|adapter|adaptor)s?\b", "power adaptors"), (r"\b(earphones?|earbuds?|headsets?|airpods?)\b", "wireless headphone earphone"),
    (r"\b(tv|telly)\b", "television"), (r"\b(smartphones?|phones?)\b", "mobile phones"),
    (r"\b(laptops?|notebooks?)\b", "laptop notebook tablet automatic data processing machine"), (r"\bpower ?banks?\b", "power banks"),
    (r"\b(bulbs?|led lights?)\b", "LED lamps luminaires"), (r"\b(gold|jewell?ery)\b", "hallmark hallmarking purity fineness"),
    (r"\b(sample size|how many samples)\b", "sampling plan lot size sample size acceptance number"),
    (r"\b(licen[cs]e|isi mark)\b", "ISI Mark certification licence scheme"), (r"\bsolar\b", "photovoltaic"),
]

def rewrite_query(q):
    extra = [e for pat, e in REWRITES if re.search(pat, q, re.I)]
    return (q + " " + " ".join(extra)).strip() if extra else q

def content_words(text):
    t = IS_RE.sub(" ", CITE_RE.sub(" ", text))
    return {w for w in tokenize(t) if w.isalpha() and (len(w) > 2 or w in SHORT_WORDS) and w not in STOPWORDS}

def chunk_pool(c):
    return " ".join([c.text, c.parent, c.section_title, c.is_code, c.certification_scheme,
                     SCHEME_WORDS.get(c.certification_scheme, ""), c.product_category])

def _stem_match(w, p):
    """Shared stem: 6+ common leading letters, or 5 that make up 75% of the shorter word. contravening ~ contravention and
    registered ~ registration match; complain ~ compliance (shared 'compl') does not."""
    if len(w) < 5 or len(p) < 5: return False
    k = len(os.path.commonprefix([w, p]))
    return k >= 6 or (k >= 5 and k >= 0.75 * min(len(w), len(p)))

def covered_words(qw, pw):
    """Query words found in the pool: exact match or shared stem."""
    return {w for w in qw if w in pw or any(_stem_match(w, p) for p in pw)}

# Words that appear in nearly every BIS text. They never count as evidence that a chunk answers THIS question.
GENERIC_WORDS = set("bis standard mark product certification certify certified scheme registration register registered crs qco order india indian bureau isi".split())
# Words that say what kind of answer is wanted, not what it is about ("what sampling plan applies?" names no subject).
SCOPE_WORDS = set("need require required mandatory covered cover applicable apply standard test tested testing sampling sample plan marking date number code implementation certification".split())

# Question word -> words that mean the same thing in the sources. These are the question's OWN meaning (charger = adaptor,
# fake = counterfeit), unlike REWRITES, which add retrieval vocabulary the user never said (fake -> "registration", "BIS Care").
EQUIV = [
    (r"charger|adapt[eo]r", {"charger", "adaptor", "adapter"}),
    (r"earphone|earbud|headset|airpod|headphone", {"earphone", "headphone", "headset", "earbud"}),
    (r"tv|telly", {"tv", "television"}), (r"phone|smartphone", {"phone", "smartphone", "mobile"}),
    (r"laptop|notebook", {"laptop", "notebook", "tablet"}), (r"bulb|led", {"bulb", "led", "lamp", "luminaire"}),
    (r"gold|jewell?ery", {"gold", "jewellery", "jewelry", "hallmark", "fineness"}), (r"solar", {"solar", "photovoltaic"}),
    (r"licen[cs]e", {"licence", "license"}),
    (r"fake|counterfeit|spurious|forged|duplicate|imitation|genuine|authentic", {"fake", "counterfeit", "spurious", "forged", "duplicate", "imitation", "genuine", "authentic", "misuse"}),
    (r"complain\w*|grievance|redress\w*", {"complain", "complaint", "grievance", "redress", "redressal"}),
    (r"penalt\w*|punish\w*|imprison\w*", {"penalty", "penalties", "punishment", "punishable", "imprisonment"}),
]
# What the retrieved text MUST contain, decided from the QUESTION's wording: (question pattern, words of which one must appear). Matched on the
# raw question because words like "apply" are stopwords and vanish from the anchors, which is how "how do I apply for a licence?" used to be
# answered by any sentence that mentions a licence. Without these words a chunk cannot answer, however well the rest of the question matches.
REQUIRED = [
    (r"\bcomplain\w*|\bgrievances?\b|\bredress\w*", {"complain", "complaint", "grievance", "redress", "redressal"}),
    (r"\bpenalt\w*|\bpunish\w*|\bimprison\w*", {"penalty", "penalties", "punishment", "punishable", "imprisonment"}),
    (r"\bappl(?:y|ying|ication)\b.*\blicen[cs]e|\blicen[cs]e\b.*\bappl(?:y|ying|ication)\b", {"apply", "applying", "application", "applicant", "applied", "submit"}),
    (r"\bvalid\w*|\bhow long\b.*\blicen[cs]e", {"valid", "validity", "expire", "expiry", "renew", "renewal", "period"}),
    (r"\bfees?\b|\bcharges\b", {"fee", "charge", "payable", "rupee", "amount", "paid"}),
]

def anchors(q):
    """The question's own content words, minus words every BIS text contains. These are what a source must cover."""
    qw = content_words(q)
    return (qw - GENERIC_WORDS) or qw

def word_covered(w, pw):
    return bool(covered_words({w}, pw)) or any(re.fullmatch(p, w) and covered_words(fam, pw) for p, fam in EQUIV)

def coverage_set(q, chunks):
    """Share of the question's own anchor words found in the retrieved text (all given chunks together).
    Rewrite expansions give no credit. Required intent words (complain, penalty, apply, validity, fee) that are absent force 0."""
    qw = anchors(q)
    if not qw or not chunks: return 0.0
    pw = set().union(*(content_words(chunk_pool(c)) for c in chunks))
    hit = {w for w in qw if word_covered(w, pw)}
    for pat, fam in REQUIRED:
        if re.search(pat, q, re.I) and not covered_words(fam, pw): return 0.0
    return len(hit) / len(qw)

def coverage(q, c):
    return coverage_set(q, [c])

@dataclass
class Retrieval:
    chunks: list
    scores: list
    expanded_ids: set
    confidence: float
    query_used: str

def expand_via_products(kb, reranker, q, top, k=2):
    """Product row -> its listed standards -> the most relevant clauses of those standards."""
    codes = list(dict.fromkeys(x for c in top[:3] if c.clause_no.startswith("P") for x in find_is_codes(c.text)))
    have = {c.id for c in top}
    pool = [c for c in kb.chunks if c.is_code in codes and not c.clause_no.startswith("P") and c.clause_no != "CAT"
            and c.id not in have and not c.superseded and coverage(q, c) > 0]
    if not pool: return []
    sc = reranker.score(q, pool)
    return [c for c, _ in sorted(zip(pool, sc), key=lambda x: -x[1])[:k]]

def retrieve_scored(kb, reranker, q, route: Route, top_k=4, include_demo=True, include_superseded=False):
    sq = rewrite_query(q)
    allowed = list(range(len(kb.chunks)))
    def apply(pred):
        nonlocal allowed
        sub = [i for i in allowed if pred(kb.chunks[i])]
        if sub: allowed = sub          # only keep a filter if it leaves candidates
    if not include_demo and not any(DEMO_RE.match(c) for c in route.is_codes):
        apply(lambda c: not DEMO_RE.match(c.is_code))
    if not include_superseded:
        apply(lambda c: not c.superseded)
    if route.intent in SOURCE_ONLY:
        # Hard filter (unlike the soft ones above): a complaint answer may only come from FAQ / consumer documents, a licence
        # procedure answer only from BIS documents. If none are indexed we return nothing and the caller abstains, rather than
        # answering from clauses that merely mention the word ("CM/L licence number" says nothing about how to apply).
        allowed = [i for i in allowed if SOURCE_ONLY[route.intent].match(kb.chunks[i].is_code)]
        if not allowed: return Retrieval([], [], set(), 0.0, sq)
    if route.is_codes:
        apply(lambda c: c.is_code in route.is_codes or bool(set(route.is_codes) & set(find_is_codes(c.text))))
    if route.scheme:
        apply(lambda c: c.certification_scheme == route.scheme)
    fused = rrf([kb.dense.search(sq, allowed), kb.sparse.search(sq, allowed)])[:20]
    cands = [kb.chunks[i] for i in fused]
    scores = reranker.score(sq, cands) if cands else []
    ranked = sorted(zip(cands, scores), key=lambda x: -x[1])[:top_k]
    top, tops = [c for c, _ in ranked], [float(x) for _, x in ranked]
    extra = expand_via_products(kb, reranker, sq, top) if top else []
    conf = coverage_set(q, top[:3] + extra)        # the question's own words, found in the retrieved text (rewrites earn nothing)
    if getattr(reranker, "model", None) and tops and conf > 0:
        conf = max(conf, max(tops))        # cross-encoder may lift a partial lexical match, never rescue a zero (e.g. missing 'complain')
    return Retrieval(top + extra, tops + [0.0] * len(extra), {c.id for c in extra}, round(conf, 3), sq)

def retrieve(kb, reranker, q, route: Route, top_k=4, include_demo=True):
    return retrieve_scored(kb, reranker, q, route, top_k, include_demo).chunks

# 3. Conformity & grounded generation ------------------------------------
STYLE = {
    "manufacturer": "Give a compliance breakdown for a manufacturer: requirements, test/sampling steps, marking duties.",
    "consumer": "Give a plain-language verification guide for a consumer: what to look for and what to check.",
}

def extractive_answer(route, chunks):
    head = ("What the BIS documents say about complaints:" if route.intent == "complaint" else
            "What the BIS documents say:" if route.intent == "procedure" else
            "Compliance breakdown:" if route.persona == "manufacturer" else "How to verify, in plain language:")
    def body(c):
        lines = c.text.splitlines()
        rows = [l for l in lines[1:] if l.startswith("|") or c.clause_no.startswith("P")]   # keep tables + product details
        return lines[0] + (" " + c.cite + "\n  " + "\n  ".join(rows) if rows else " " + c.cite)
    return head + "\n" + "\n".join(f"- {c.section_title}: {body(c)}" for c in chunks)

def generate(q, route, chunks, feedback=""):
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return extractive_answer(route, chunks)
    import anthropic
    ctx = "\n\n".join(f"{c.cite} (amendment: {c.amendment})\n{c.text}"
                      + (f"\n[Section context]\n{c.parent[:1200]}" if c.parent and c.parent != c.text else "") for c in chunks)
    system = ("You are a BIS standards compliance assistant. Use ONLY the provided clauses. "
              "Every claim must end with a citation exactly like [IS 99001, cl. 5.2] (or [DOC Name, cl. S1] for BIS documents), copying the label shown. "
              "Quote numeric thresholds exactly as written. If the clauses do not answer, say so. "
              + STYLE[route.persona])
    user = f"Clauses:\n{ctx}\n\nQuestion: {q}\n" + (f"\nFix these problems from your previous draft:\n{feedback}" if feedback else "")
    r = anthropic.Anthropic(api_key=key).messages.create(
        model=LLM_MODEL, max_tokens=900, system=system, messages=[{"role": "user", "content": user}])
    return r.content[0].text

# 4. Citation & hallucination firewall (deterministic) -------------------
CITE_RE = re.compile(r"\[(IS \d+(?:-\d+)*|DOC [\w\-]+), cl\. ([\w.\-]+)\]")   # IS standards or BIS documents
NUM_RE = re.compile(r"\d+(?:\.\d+)?\s?(?:mm|cm|kV|V|mA|A|%|mg/l|mg|g|kg|°C|MΩ|Ω|units?|samples?|days?|N|MPa|Hz)\b")

NUM_ANY = re.compile(r"\d+(?:\.\d+)?")
SENT_SPLIT = re.compile(r"(?<=[.!?])(?<!cl\.)\s+(?=[A-Z\[])")   # never split inside a "cl. 5.2" citation
SKIP_PREFIX = ("Note:", "(LLM draft")

def analyze(answer: str, chunks, question: str = ""):
    """Per-sentence verification. Returns (problems, sentences_checked, sentences_ok).
    Each sentence must (1) cite a retrieved clause, (2) use only numbers present in that clause or the question,
    (3) be lexically supported by the cited clause (+ its parent section). IS codes must exist in the sources."""
    by_key = {(c.is_code, c.clause_no): c for c in chunks}
    problems, total, ok = [], 0, 0
    cites = CITE_RE.findall(answer)
    if not cites: problems.append("No clause citations present.")
    for code, cl in cites:
        if (code, cl) not in by_key: problems.append(f"Cited {code} cl. {cl} is not in the retrieved sources.")
    known = {c.is_code for c in chunks} | {k for c in chunks for k in find_is_codes(c.text)}
    for code in find_is_codes(CITE_RE.sub("", answer)):
        if code not in known: problems.append(f"Mentioned {code}, which is not in the retrieved sources.")
    qnums, cur = set(NUM_ANY.findall(question)), []
    for line in answer.splitlines():
        if not line.strip() or line.strip().startswith(SKIP_PREFIX): continue
        indent = line.startswith(("  ", "|"))
        line_cites = CITE_RE.findall(line)
        if line_cites and not indent: cur = line_cites
        for sent in ([line] if indent else SENT_SPLIT.split(line.strip())):
            use = CITE_RE.findall(sent) or line_cites or (cur if indent else [])
            words = content_words(sent)
            if not use:
                if len(words) >= 8:
                    problems.append(f"Uncited claim: '{sent[:60]}...'"); total += 1
                continue
            total += 1; bad = []
            pool = " ".join(chunk_pool(by_key[k]) for k in use if k in by_key)
            if pool:
                allowed_nums = set(NUM_ANY.findall(pool)) | qnums
                for n in NUM_ANY.findall(IS_RE.sub(" ", CITE_RE.sub(" ", sent))):
                    if n not in allowed_nums: bad.append(f"Number '{n}' not found in the cited clause(s).")
                if len(words) >= 4 and len(words & content_words(pool)) / len(words) < 0.4:
                    bad.append(f"Sentence not supported by its cited clause: '{sent[:60]}...'")
            problems += bad; ok += not bad
    return list(dict.fromkeys(problems)), total, ok

def firewall(answer: str, chunks, question: str = ""):
    """Returns list of violations; empty list = verified."""
    return analyze(answer, chunks, question)[0]

def faithfulness(answer, chunks, question=""):
    _, total, ok = analyze(answer, chunks, question)
    return ok / total if total else 1.0

# 5. End-to-end ----------------------------------------------------------
def abstain_text(unknown, route=None, no_sources=False):
    if route is not None and route.intent in SOURCE_ONLY:
        what, where = (("a complaint procedure", "complaints / grievance section") if route.intent == "complaint"
                       else ("this licence procedure", "product certification section"))
        pages = "consumer / FAQ pages" if route.intent == "complaint" else "BIS FAQ and manual pages"
        why = (f"The BIS {pages} that would describe {what} are not in my knowledge base." if no_sources
               else f"The {pages} I have do not describe {what} for this.")
        return (f"Not found in the indexed documents. {why} I won't guess a procedure, contact point, fee or deadline. "
                f"Please use the {where} of the official BIS website (bis.gov.in).")
    why = f"{', '.join(unknown)} is not in the indexed documents." if unknown else "Nothing relevant matched this question in the indexed documents."
    return (f"Not found in the indexed documents. {why} I only answer from the BIS standards and documents loaded in my knowledge base, "
            "so I won't guess. Please check the official BIS portal (bis.gov.in) or rephrase with a product name or IS number.")

# Questions whose answer depends on WHICH product is meant ("do I need registration?", "what sampling plan applies?").
PRODUCT_SCOPED_RE = re.compile(r"\b(?:need|needs|require|requires|required|mandatory|covered|covers?|applicable|appl(?:y|ies))\b"
                               r"|\b(?:which|what)\b.*\b(?:standard|is code|is number|sampling plan|tests?|qco)\b|\bsince when\b|\b(?:qco|implementation) date\b", re.I)
PROCESS_RE = re.compile(r"complain|grievance|penalt|licen[cs]e|import|dealer|\bfees?\b|renew|valid|factory|verify|genuine|fake|authentic|how (?:long|much|many)", re.I)

def needs_product(q, route):
    """True when the question asks about coverage / standards / sampling but names nothing it is about: no IS code and no
    content word left once generic and 'what kind of answer' words are removed. A named-but-unknown product is NOT a
    clarify case; retrieval will not find it and the assistant abstains."""
    if route.is_codes or route.intent == "complaint" or PROCESS_RE.search(q) or not PRODUCT_SCOPED_RE.search(q): return False
    return not ((content_words(q) - GENERIC_WORDS - SCOPE_WORDS))

def clarify_text(kb):
    pool = " ".join(c.text.lower() for c in kb.chunks if c.clause_no.startswith("P"))
    ex = [n for k, n in (("mobile phone", "mobile phones"), ("laptop", "laptops"), ("power bank", "power banks"), ("television", "televisions")) if k in pool][:3]
    eg = f" (for example {', '.join(ex)})" if ex else ""
    return (f"Which product do you mean? The answer depends on the product{eg}, or the IS number if you have it. "
            "Tell me which one and I will check the registration, QCO and standard details from the indexed documents.")

def answer_query(kb, reranker, q, max_retries=2, persona=None, scheme=None, top_k=4, include_demo=True,
                 min_conf=None, include_superseded=False):
    min_conf = float(os.getenv("BIS_MIN_CONF", str(DEFAULT_MIN_CONF))) if min_conf is None else min_conf
    route = route_query(q)
    if persona:
        route.persona = persona
        if persona == "consumer" and route.intent == "compliance": route.intent = "verification"
    if scheme: route.scheme = scheme
    if needs_product(q, route):      # ask instead of retrieving: any chunk we returned would answer for the wrong product
        return {"route": route, "chunks": [], "expanded_ids": set(), "confidence": 0.0, "query_used": q, "citations": [], "attempts": 0,
                "firewall_log": [], "fallback": False, "answer": clarify_text(kb), "verified": False, "abstained": False, "clarify": True}
    ret = retrieve_scored(kb, reranker, q, route, top_k, include_demo, include_superseded)
    chunks = ret.chunks
    base = {"route": route, "chunks": chunks, "expanded_ids": ret.expanded_ids, "confidence": ret.confidence,
            "query_used": ret.query_used, "citations": [], "attempts": 0, "firewall_log": [], "fallback": False, "clarify": False}
    unknown = [c for c in route.is_codes if c not in kb.known_codes]
    named = any(c.is_code in route.is_codes for c in chunks)
    if not chunks or (not named and (unknown or ret.confidence < min_conf)):
        no_src = route.intent in SOURCE_ONLY and not any(SOURCE_ONLY[route.intent].match(c.is_code) for c in kb.chunks)
        return {**base, "answer": abstain_text(unknown if not named else [], route, no_src), "verified": False, "abstained": True}
    feedback, draft, log = "", "", []
    for attempt in range(max_retries + 1):
        draft = generate(q, route, chunks, feedback)
        problems = firewall(draft, chunks, q)
        log.append(problems)
        if not problems:
            break
        feedback = "\n".join(problems)
    fallback = bool(log[-1])
    if fallback:  # safe fallback: deterministic extractive answer built straight from sources
        draft = "(LLM draft rejected by firewall; showing source-extracted answer)\n" + extractive_answer(route, chunks)
    cites = [{"is_code": c.is_code, "clause": c.clause_no, "section": c.section_title,
              "amendment": c.amendment, "link": f"clause://{c.is_code.replace(' ', '_')}/{c.clause_no}"}
             for c in chunks if c.cite in draft]
    for c in chunks:
        if c.superseded and c.cite in draft:
            draft += f"\nNote: {c.is_code} cl. {c.clause_no} is from a superseded version (superseded by {c.superseded_by})."
    return {**base, "answer": draft, "citations": cites, "verified": True, "abstained": False, "fallback": fallback,
            "attempts": len(log), "firewall_log": log}

def show(res):
    r = res["route"]
    print(f"\n[router] persona={r.persona} intent={r.intent} is_codes={r.is_codes} scheme={r.scheme}")
    print(res["answer"])
    print(f"\n[firewall] verified={res['verified']}")
    for c in res["citations"]:
        print(f"  • {c['is_code']} cl. {c['clause']} ({c['section']}, {c['amendment']})  {c['link']}")

# ───────────────────────── demo corpus ─────────────────────────
DEMO = {
"IS_99001.txt": """IS: IS 99001
TITLE: DEMO household appliance safety (placeholder text, NOT real BIS clauses)
AMENDMENT: Amendment 2 (2022)
SCHEME: ISI Mark
STATUS: mandatory
YEAR: 2020
1 Scope
1.1 This demo part covers safety of household electrical appliances with rated voltage not exceeding 250 V.
4 Marking
4.1 Each appliance shall be legibly marked with rated voltage, rated current, manufacturer name and the ISI Mark with the CM/L licence number.
4.2 Plug pins shall be marked so that the earth pin is identifiable; marking shall remain legible after rubbing for 15 s with a water-soaked cloth.
5 Sampling and Criteria for Conformity
5.1 Samples shall be drawn at random from each lot for acceptance testing.
5.2 The number of samples to be drawn depends on lot size as follows:
| Lot size | Sample size | Acceptance number |
| 91 to 150 | 8 | 0 |
| 151 to 280 | 13 | 1 |
| 281 to 500 | 20 | 2 |
6 Tests
6.1 Insulation resistance between live parts and accessible metal parts shall be not less than 2 MΩ at 500 V d.c.
""",
"IS_99002.txt": """IS: IS 99002
TITLE: DEMO packaged drinking water bottle closures (placeholder text, NOT real BIS clauses)
AMENDMENT: Amendment 1 (2021)
SCHEME: CRS
STATUS: mandatory
YEAR: 2021
1 Scope
1.1 This demo standard applies to closures used with packaged drinking water bottles, including turbidity limits of the contained water.
3 Requirements
3.1 Turbidity of packaged drinking water shall not exceed 2 mg/l when tested as specified.
3.2 The bottle shall bear the Standard Mark and the R-number under the Compulsory Registration Scheme.
4 Consumer Verification
4.1 Consumers can verify the R-number of a registered product on the BIS Care app or the BIS website before purchase.
""",
}

def demo():
    d = Path("demo_corpus"); d.mkdir(exist_ok=True)
    for n, t in DEMO.items(): (d / n).write_text(t)
    kb = ingest(str(d))
    rr = Reranker()
    for q in ["What sampling plan applies to IS 99001 for a lot of 200 units?",
              "I bought a water bottle, how do I verify it is genuine with CRS?",
              "What insulation resistance is required for household appliance under IS 99001?"]:
        print("\n" + "=" * 70 + f"\nQ: {q}")
        show(answer_query(kb, rr, q))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    ing = sub.add_parser("ingest"); ing.add_argument("folder"); ing.add_argument("--catalogue", action="store_true")
    sub.add_parser("ask").add_argument("question")
    a = ap.parse_args()
    if a.cmd == "demo": demo()
    elif a.cmd == "ingest": ingest(a.folder, catalogue=a.catalogue)
    else: show(answer_query(load_kb(), Reranker(), a.question))
