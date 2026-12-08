"""Hybrid RAG Evidence Agent.
Combines BM25 keyword search + ChromaDB vector similarity via Reciprocal Rank Fusion (RRF),
supports period/company/facility/source_type filters, separates primary vs secondary evidence,
and detects duplicate evidence so duplicates are never counted as independent confirmation.
"""

import hashlib
import math
import re
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings

from database.db import new_id

_CHROMA_CLIENT = None


def _get_chroma_client():
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is None:
        _CHROMA_CLIENT = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
    return _CHROMA_CLIENT

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def _norm_text_for_dedup(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _text_fingerprint_embedding(text: str, dims: int = 128) -> List[float]:
    """
    Deterministic lightweight local semantic feature-hashing embedding (unigrams + char trigrams).
    Runs completely offline inside ChromaDB with zero external model download failures.
    """
    vec = [0.0] * dims
    tokens = _tokenize(text)
    features: List[str] = list(tokens)
    joined = " ".join(tokens)
    for i in range(max(0, len(joined) - 2)):
        features.append(joined[i : i + 3])
    for feat in features:
        h = int(hashlib.md5(feat.encode("utf-8")).hexdigest(), 16)
        idx = h % dims
        sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _jaccard_similarity(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def build_and_deduplicate_chunks(
    esg_records: List[Dict[str, Any]],
    page_evidence: Optional[List[Dict[str, Any]]] = None,
    web_sources: Optional[List[Dict[str, Any]]] = None,
    company: Optional[str] = None,
    period: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Normalize primary document blocks, extracted records, and secondary web passages into chunks,
    explicitly detecting exact and near-duplicate evidence.
    """
    raw_chunks: List[Dict[str, Any]] = []

    for rec in esg_records:
        ev = str(rec.get("evidence", "")).strip()
        if not ev:
            continue
        raw_chunks.append(
            {
                "chunk_id": rec.get("metric_id") or new_id("chk"),
                "source_type": rec.get("source_type", "primary"),
                "source_title": rec.get("company_name") or "Primary ESG Document",
                "source_url": None,
                "retrieval_timestamp": None,
                "company": rec.get("company_name") or company or "Unspecified",
                "period": str(rec.get("reporting_period") or period or "Unspecified"),
                "facility": str(rec.get("facility") or "Unspecified"),
                "page_or_cell_ref": rec.get("page_or_cell_ref")
                or (f"Page {rec.get('page')}" if rec.get("page") else "Document"),
                "text": ev,
                "category": rec.get("category"),
                "keyword": rec.get("keyword"),
                "value": rec.get("value"),
                "unit": rec.get("unit"),
                "page": rec.get("page"),
            }
        )

    for block in page_evidence or []:
        txt = str(block.get("text", "")).strip()
        if len(txt) < 15:
            continue
        raw_chunks.append(
            {
                "chunk_id": new_id("chk"),
                "source_type": "primary",
                "source_title": "Uploaded Document Block",
                "source_url": None,
                "retrieval_timestamp": None,
                "company": company or "Unspecified",
                "period": str(period or "Unspecified"),
                "facility": "Unspecified",
                "page_or_cell_ref": block.get("page_or_cell_ref")
                or (f"Page {block.get('page')}" if block.get("page") else "Document"),
                "text": txt,
                "category": "DocumentPassage",
                "keyword": None,
                "value": None,
                "unit": None,
                "page": block.get("page"),
            }
        )

    for web in web_sources or []:
        content = str(web.get("content", "")).strip()
        if not content:
            continue
        # Split web content into ~500-char passages
        sentences = re.split(r"(?<=[.!?])\s+", content)
        buf = []
        for sent in sentences:
            buf.append(sent)
            if sum(len(s) for s in buf) >= 420:
                raw_chunks.append(
                    {
                        "chunk_id": new_id("chk"),
                        "source_type": "secondary",
                        "source_title": web.get("title") or "External Webpage",
                        "source_url": web.get("url"),
                        "retrieval_timestamp": web.get("retrieval_timestamp"),
                        "company": company or "Unspecified",
                        "period": str(web.get("published_date") or period or "Unspecified"),
                        "facility": "External",
                        "page_or_cell_ref": web.get("url"),
                        "text": " ".join(buf),
                        "category": "WebEvidence",
                        "keyword": None,
                        "value": None,
                        "unit": None,
                        "page": None,
                    }
                )
                buf = []
        if buf:
            raw_chunks.append(
                {
                    "chunk_id": new_id("chk"),
                    "source_type": "secondary",
                    "source_title": web.get("title") or "External Webpage",
                    "source_url": web.get("url"),
                    "retrieval_timestamp": web.get("retrieval_timestamp"),
                    "company": company or "Unspecified",
                    "period": str(web.get("published_date") or period or "Unspecified"),
                    "facility": "External",
                    "page_or_cell_ref": web.get("url"),
                    "text": " ".join(buf),
                    "category": "WebEvidence",
                    "keyword": None,
                    "value": None,
                    "unit": None,
                    "page": None,
                }
            )

    # Duplicate Evidence Detection (exact hash + token Jaccard >= 0.88)
    seen_hashes: Dict[str, str] = {}
    unique_token_sets: List[tuple] = []
    duplicate_count = 0

    for chunk in raw_chunks:
        norm = _norm_text_for_dedup(chunk["text"])
        c_hash = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
        chunk["content_hash"] = c_hash
        chunk["is_duplicate"] = False
        chunk["duplicate_of_chunk_id"] = None

        if c_hash in seen_hashes:
            chunk["is_duplicate"] = True
            chunk["duplicate_of_chunk_id"] = seen_hashes[c_hash]
            duplicate_count += 1
            continue

        toks = set(norm.split())
        matched_orig = None
        if len(toks) >= 5:
            for orig_id, orig_toks in unique_token_sets:
                if _jaccard_similarity(toks, orig_toks) >= 0.88:
                    matched_orig = orig_id
                    break

        if matched_orig:
            chunk["is_duplicate"] = True
            chunk["duplicate_of_chunk_id"] = matched_orig
            duplicate_count += 1
        else:
            seen_hashes[c_hash] = chunk["chunk_id"]
            unique_token_sets.append((chunk["chunk_id"], toks))

    return {
        "chunks": raw_chunks,
        "total_chunks": len(raw_chunks),
        "unique_chunks": len(raw_chunks) - duplicate_count,
        "duplicate_chunks_detected": duplicate_count,
    }


def _apply_filters(chunks: List[Dict[str, Any]], filters: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not filters:
        return chunks
    filtered = []
    for c in chunks:
        if filters.get("period") and str(filters["period"]).lower() not in str(c.get("period", "")).lower():
            continue
        if filters.get("company") and str(filters["company"]).lower() not in str(c.get("company", "")).lower():
            continue
        if filters.get("facility") and str(filters["facility"]).lower() not in str(c.get("facility", "")).lower():
            continue
        if filters.get("source_type") and c.get("source_type") != filters["source_type"]:
            continue
        filtered.append(c)
    return filtered


def retrieve_esg_evidence(
    question: str,
    esg_records: List[Dict[str, Any]],
    top_k: int = 5,
    page_evidence: Optional[List[Dict[str, Any]]] = None,
    web_sources: Optional[List[Dict[str, Any]]] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Hybrid Retrieval (BM25 keyword + ChromaDB vector semantic similarity via RRF)
    with period/company/facility filtering, primary vs secondary separation, and duplicate suppression.
    """
    synonyms = {
        "electricity": {"electricity", "energy", "power", "consumption", "mwh", "kwh"},
        "renewable": {"renewable", "clean", "green", "solar", "wind", "energy"},
        "emissions": {"emissions", "emission", "carbon", "co2", "co2e", "ghg", "scope"},
        "scope": {"scope", "emissions", "carbon", "co2e", "ghg"},
        "water": {"water", "withdrawal", "consumption", "kilolitres", "recycled"},
        "waste": {"waste", "recycled", "recycling", "disposal", "tonnes"},
        "diversity": {"diversity", "women", "female", "gender", "workforce"},
        "safety": {"safety", "ltifr", "injury", "fatalities"},
        "governance": {"governance", "board", "independent", "ethics", "corruption"},
    }

    chunk_bundle = build_and_deduplicate_chunks(
        esg_records=esg_records,
        page_evidence=page_evidence,
        web_sources=web_sources,
    )
    all_chunks = chunk_bundle["chunks"]
    candidate_chunks = _apply_filters(all_chunks, filters)

    # Deduplicate before counting independent confirmation
    unique_chunks = [c for c in candidate_chunks if not c.get("is_duplicate")]
    if not unique_chunks:
        return {
            "question": question,
            "retrieved_count": 0,
            "retrieved_evidence": [],
            "primary_evidence": [],
            "secondary_evidence": [],
            "duplicate_chunks_detected": chunk_bundle["duplicate_chunks_detected"],
            "independent_confirmations": 0,
            "status": "no_evidence_found",
        }

    # Expand query tokens with ESG synonyms
    q_tokens = _tokenize(question)
    expanded_tokens = list(q_tokens)
    for tok in q_tokens:
        if tok in synonyms:
            expanded_tokens.extend(synonyms[tok])

    # 1. BM25 / Keyword Ranking
    corpus_tokens = [_tokenize(f"{c.get('keyword') or ''} {c['text']} {c.get('category') or ''}") for c in unique_chunks]
    if BM25Okapi is not None and len(unique_chunks) >= 1:
        bm25 = BM25Okapi(corpus_tokens)
        bm25_scores = bm25.get_scores(expanded_tokens)
    else:
        exp_set = set(expanded_tokens)
        bm25_scores = [float(len(exp_set & set(toks))) for toks in corpus_tokens]

    bm25_ranked = sorted(range(len(unique_chunks)), key=lambda i: bm25_scores[i], reverse=True)
    bm25_rank_pos = {idx: rank + 1 for rank, idx in enumerate(bm25_ranked)}

    # 2. Vector Semantic Search via Ephemeral ChromaDB Collection
    vec_rank_pos: Dict[int, int] = {}
    try:
        client = _get_chroma_client()
        coll_name = new_id("esg_rag")
        collection = client.create_collection(name=coll_name)
        embeddings = [_text_fingerprint_embedding(c["text"]) for c in unique_chunks]
        collection.add(
            ids=[str(i) for i in range(len(unique_chunks))],
            embeddings=embeddings,
            documents=[c["text"] for c in unique_chunks],
        )
        q_emb = _text_fingerprint_embedding(" ".join(expanded_tokens) or question)
        res = collection.query(query_embeddings=[q_emb], n_results=len(unique_chunks))
        res_ids = res.get("ids", [[]])[0]
        for rank, str_idx in enumerate(res_ids):
            vec_rank_pos[int(str_idx)] = rank + 1
    except Exception:
        for i in range(len(unique_chunks)):
            vec_rank_pos[i] = i + 1

    # 3. Reciprocal Rank Fusion (RRF) + Primary Source Boost
    scored_results: List[Dict[str, Any]] = []
    q_set = set(expanded_tokens)
    for idx, chunk in enumerate(unique_chunks):
        r_bm25 = bm25_rank_pos.get(idx, len(unique_chunks))
        r_vec = vec_rank_pos.get(idx, len(unique_chunks))
        rrf_score = (1.0 / (60.0 + r_bm25)) + (1.0 / (60.0 + r_vec))
        kw_overlap = len(q_set & set(corpus_tokens[idx]))
        # Separate & prioritize primary evidence over secondary web sources
        primary_boost = 0.015 if chunk["source_type"] == "primary" else 0.0
        final_score = round((rrf_score * 100.0) + kw_overlap + primary_boost, 4)

        scored_results.append(
            {
                "chunk_id": chunk["chunk_id"],
                "category": chunk.get("category"),
                "keyword": chunk.get("keyword"),
                "value": chunk.get("value"),
                "unit": chunk.get("unit"),
                "page": chunk.get("page"),
                "page_or_cell_ref": chunk.get("page_or_cell_ref"),
                "source_type": chunk["source_type"],
                "source_title": chunk.get("source_title"),
                "source_url": chunk.get("source_url"),
                "company": chunk.get("company"),
                "period": chunk.get("period"),
                "facility": chunk.get("facility"),
                "evidence": chunk["text"],
                "content_hash": chunk["content_hash"],
                "relevance_score": final_score,
            }
        )

    scored_results.sort(key=lambda item: item["relevance_score"], reverse=True)
    top_results = scored_results[: max(0, top_k)]
    primary_ev = [r for r in top_results if r["source_type"] == "primary"]
    secondary_ev = [r for r in top_results if r["source_type"] == "secondary"]

    return {
        "question": question,
        "filters_applied": filters or {},
        "total_unique_chunks": len(unique_chunks),
        "duplicate_chunks_detected": chunk_bundle["duplicate_chunks_detected"],
        "independent_confirmations": len({r["content_hash"] for r in primary_ev}),
        "retrieved_count": len(top_results),
        "retrieved_evidence": top_results,
        "primary_evidence": primary_ev,
        "secondary_evidence": secondary_ev,
        "all_chunks": all_chunks,
        "status": "found" if top_results else "no_evidence_found",
    }


class HybridESGIndex:
    """Reusable in-memory BM25 + ChromaDB vector index for sub-millisecond batch questionnaire RAG."""

    def __init__(
        self,
        esg_records: List[Dict[str, Any]],
        page_evidence: Optional[List[Dict[str, Any]]] = None,
        web_sources: Optional[List[Dict[str, Any]]] = None,
    ):
        bundle = build_and_deduplicate_chunks(esg_records, page_evidence, web_sources)
        self.all_chunks = bundle["chunks"]
        self.unique_chunks = [c for c in self.all_chunks if not c.get("is_duplicate")]
        self.duplicate_count = bundle["duplicate_chunks_detected"]
        self.corpus_tokens = [
            _tokenize(f"{c.get('keyword') or ''} {c['text']} {c.get('category') or ''}")
            for c in self.unique_chunks
        ]
        self.bm25 = BM25Okapi(self.corpus_tokens) if (BM25Okapi is not None and self.unique_chunks) else None
        self.embeddings = [_text_fingerprint_embedding(c["text"]) for c in self.unique_chunks]

    def query(self, question: str, esg_records: Optional[List[Dict[str, Any]]] = None, top_k: int = 3) -> Dict[str, Any]:
        if not self.unique_chunks:
            return {"question": question, "retrieved_count": 0, "retrieved_evidence": [], "status": "no_evidence_found"}
        q_tokens = _tokenize(question)
        if self.bm25 is not None:
            bm25_scores = self.bm25.get_scores(q_tokens)
        else:
            q_set = set(q_tokens)
            bm25_scores = [float(len(q_set & set(toks))) for toks in self.corpus_tokens]
        bm25_ranked = sorted(range(len(self.unique_chunks)), key=lambda i: bm25_scores[i], reverse=True)
        bm25_pos = {idx: r + 1 for r, idx in enumerate(bm25_ranked)}

        q_emb = _text_fingerprint_embedding(question)
        cos_scores = [sum(a * b for a, b in zip(q_emb, emb)) for emb in self.embeddings]
        vec_ranked = sorted(range(len(self.unique_chunks)), key=lambda i: cos_scores[i], reverse=True)
        vec_pos = {idx: r + 1 for r, idx in enumerate(vec_ranked)}

        q_set = set(q_tokens)
        hits = []
        for idx, c in enumerate(self.unique_chunks):
            rrf = (1.0 / (60.0 + bm25_pos[idx])) + (1.0 / (60.0 + vec_pos[idx]))
            kw_overlap = len(q_set & set(self.corpus_tokens[idx]))
            boost = 0.015 if c["source_type"] == "primary" else 0.0
            score = round((rrf * 100.0) + kw_overlap + boost, 4)
            hits.append(
                {
                    "chunk_id": c["chunk_id"],
                    "category": c.get("category"),
                    "keyword": c.get("keyword"),
                    "value": c.get("value"),
                    "unit": c.get("unit"),
                    "page": c.get("page"),
                    "page_or_cell_ref": c.get("page_or_cell_ref"),
                    "source_type": c["source_type"],
                    "evidence": c["text"],
                    "relevance_score": score,
                }
            )
        hits.sort(key=lambda x: x["relevance_score"], reverse=True)
        top_hits = hits[: max(0, top_k)]
        return {
            "question": question,
            "retrieved_count": len(top_hits),
            "retrieved_evidence": top_hits,
            "status": "found" if top_hits else "no_evidence_found",
        }
