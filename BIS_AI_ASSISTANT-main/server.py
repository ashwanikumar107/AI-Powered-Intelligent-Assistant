"""Zero-dependency HTTP server: chat UI + JSON API.  python server.py  ->  http://localhost:8000"""
import json, os
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import bis_assistant as b

ROOT = Path(__file__).parent
INDEX = ROOT / "index.pkl"

def boot():
    if INDEX.exists() and os.getenv("REINGEST") != "1":
        return b.load_kb(INDEX)
    return b.ingest(str(ROOT / "corpus"), INDEX)

KB, RR = boot(), b.Reranker()

class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/":
            return self._send(200, (ROOT / "static/index.html").read_bytes(), "text/html")
        if u.path == "/api/health":
            return self._send(200, {"ok": True, "chunks": len(KB.chunks)})
        if u.path == "/api/clause":
            key = (q.get("is_code", [""])[0], q.get("clause", [""])[0])
            for c in KB.chunks:
                if (c.is_code, c.clause_no) == key:
                    return self._send(200, asdict(c))
            return self._send(404, {"error": "clause not found"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/ask":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            question = json.loads(self.rfile.read(n))["question"].strip()
            if not question: raise ValueError
        except Exception:
            return self._send(400, {"error": "send JSON {\"question\": \"...\"}"})
        res = b.answer_query(KB, RR, question)
        res["route"] = asdict(res["route"])
        res["chunks"] = [asdict(c) for c in res["chunks"]]
        res["expanded_ids"] = sorted(res["expanded_ids"])
        self._send(200, res)

    def log_message(self, *a): pass

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    print(f"BIS Assistant on http://localhost:{port}  ({len(KB.chunks)} clauses indexed)")
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
