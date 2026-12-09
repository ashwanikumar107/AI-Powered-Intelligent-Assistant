"""Drop-in replacement for DenseIndex backed by Qdrant (set BIS_QDRANT=<local dir> | http://host:6333 | :memory:).
Same interface: add(chunks) embeds + upserts, search(query, allowed_indices, k) -> chunk indices.
BM25 + RRF + rerank stay in bis_assistant.py, so this is the dense half of the hybrid only.   pip install qdrant-client"""
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, HasIdCondition, PointStruct, VectorParams

class QdrantDense:
    def __init__(self, embedder, location, collection="bis_standards"):
        self.emb, self.col, self.n = embedder, collection, 0
        if location == ":memory:": self.client = QdrantClient(location=":memory:")
        elif location.startswith("http"): self.client = QdrantClient(url=location)
        else: self.client = QdrantClient(path=location)

    def add(self, chunks, batch=256):
        texts = [c.text + " " + c.section_title for c in chunks]
        vecs = []
        for i in range(0, len(texts), batch): vecs += self.emb.encode(texts[i:i + batch])
        if self.client.collection_exists(self.col): self.client.delete_collection(self.col)
        self.client.create_collection(self.col, vectors_config=VectorParams(size=len(vecs[0]), distance=Distance.COSINE))
        for i in range(0, len(chunks), batch):
            self.client.upsert(self.col, points=[
                PointStruct(id=j, vector=list(map(float, vecs[j])),
                            payload={"is_code": chunks[j].is_code, "clause_no": chunks[j].clause_no, "scheme": chunks[j].certification_scheme})
                for j in range(i, min(i + batch, len(chunks)))])
        self.n = len(chunks)

    def search(self, q, allowed, k=20):
        allowed = list(allowed)
        if not allowed: return []
        flt = None if len(allowed) >= self.n else Filter(must=[HasIdCondition(has_id=allowed)])   # router metadata filter -> id filter
        res = self.client.query_points(self.col, query=list(map(float, self.emb.encode([q])[0])), query_filter=flt, limit=k)
        return [p.id for p in res.points]
