"""Task 3 - Combine & Rerank.

1. Hybrid of BM25 + best dense model: compares Reciprocal Rank Fusion (RRF) vs min-max
   score interpolation on val nDCG@10, picks the winner -> t3_hybrid.trec
2. Reranks the best first-stage system's (BM25 / general / scientific / hybrid) top-k with a
   cross-encoder, tuning k on val nDCG@10 -> t3_rerank.trec

Usage: python code/task3_hybrid_rerank.py   (run inside the `scifact` conda env)
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.data import load_corpus, load_claims, PRED_DIR
from common.trec_io import write_trec
from common.metrics import evaluate_run

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
RESULTS_JSON = os.path.join(ROOT, "results.json")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def minmax(arr):
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def full_scores_for_claims(score_fn, claims, doc_ids):
    """score_fn(tokens_or_text) -> np.array aligned with doc_ids. Returns {claim_id: np.array}"""
    out = {}
    for c in claims:
        out[c["id"]] = score_fn(c)
    return out


def topk_from_scores(score_vec, doc_ids, k=100):
    idx = np.argsort(-score_vec)[:k]
    return [(doc_ids[i], float(score_vec[i])) for i in idx]


def rrf_fuse(bm25_scores, dense_scores, doc_ids, k_rrf=60):
    """Both score dicts: claim_id -> np.array aligned with doc_ids. Returns claim_id -> fused np.array
    (not literal scores, but a rank-based fused value, higher=better) over the full doc_ids index space."""
    n = len(doc_ids)
    fused = {}
    for cid in bm25_scores:
        bm_rank = np.empty(n, dtype=np.int64)
        bm_rank[np.argsort(-bm25_scores[cid])] = np.arange(1, n + 1)
        de_rank = np.empty(n, dtype=np.int64)
        de_rank[np.argsort(-dense_scores[cid])] = np.arange(1, n + 1)
        fused[cid] = 1.0 / (k_rrf + bm_rank) + 1.0 / (k_rrf + de_rank)
    return fused


def weighted_fuse(bm25_scores, dense_scores, alpha):
    fused = {}
    for cid in bm25_scores:
        fused[cid] = alpha * minmax(bm25_scores[cid]) + (1 - alpha) * minmax(dense_scores[cid])
    return fused


def eval_fused(fused_scores, doc_ids, claims):
    run = {cid: [d for d, s in topk_from_scores(vec, doc_ids, 100)] for cid, vec in fused_scores.items()}
    ndcg10, recall100, mrr_, _ = evaluate_run(run, claims)
    return ndcg10, recall100, mrr_, run


def main():
    t_start = time.time()
    corpus = load_corpus()
    doc_ids = list(corpus.keys())
    val_claims = load_claims("val")
    eval_claims = load_claims("eval")

    with open(RESULTS_JSON) as f:
        rj = json.load(f)
    with open(os.path.join(CODE_DIR, "task1_bm25_params.json")) as f:
        bm25_params = json.load(f)

    # ---------- BM25 full scores ----------
    tokenized = [tokenize(corpus[d]["text"]) for d in doc_ids]
    bm25 = BM25Okapi(tokenized, k1=bm25_params["k1"], b=bm25_params["b"])

    def bm25_score(c):
        return np.array(bm25.get_scores(tokenize(c["claim"])))

    bm25_val = full_scores_for_claims(bm25_score, val_claims, doc_ids)
    bm25_eval = full_scores_for_claims(bm25_score, eval_claims, doc_ids)

    # ---------- pick best dense model from task2 results ----------
    t2 = rj["task2"]
    best_dense_tag = "general" if t2["val_ndcg10_general"] >= t2["val_ndcg10_scientific"] else "scientific"
    best_dense_model = t2["general_model"] if best_dense_tag == "general" else t2["scientific_model"]
    print(f"Best dense model for hybrid: {best_dense_tag} ({best_dense_model})")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dense_model = SentenceTransformer(best_dense_model, device=device)
    texts = [corpus[d]["text"] for d in doc_ids]
    doc_emb = dense_model.encode(texts, batch_size=64, convert_to_numpy=True,
                                  normalize_embeddings=True, show_progress_bar=True)

    def dense_score(c):
        q = dense_model.encode([c["claim"]], convert_to_numpy=True, normalize_embeddings=True)[0]
        return doc_emb @ q

    dense_val = full_scores_for_claims(dense_score, val_claims, doc_ids)
    dense_eval = full_scores_for_claims(dense_score, eval_claims, doc_ids)

    # ---------- compare RRF vs weighted interpolation on val ----------
    rrf_val = rrf_fuse(bm25_val, dense_val, doc_ids)
    rrf_ndcg, rrf_recall, rrf_mrr, _ = eval_fused(rrf_val, doc_ids, val_claims)
    print(f"RRF: val_ndcg10={rrf_ndcg:.4f} recall100={rrf_recall:.4f} mrr={rrf_mrr:.4f}")

    best_alpha, best_w_ndcg = None, -1
    for alpha in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        w_val = weighted_fuse(bm25_val, dense_val, alpha)
        ndcg, recall, mrr_, _ = eval_fused(w_val, doc_ids, val_claims)
        print(f"weighted alpha={alpha}: val_ndcg10={ndcg:.4f} recall100={recall:.4f} mrr={mrr_:.4f}")
        if ndcg > best_w_ndcg:
            best_w_ndcg, best_alpha = ndcg, alpha

    if rrf_ndcg >= best_w_ndcg:
        hybrid_method = f"RRF (k={60})"
        hybrid_val_fused = rrf_val
        hybrid_eval_fused = rrf_fuse(bm25_eval, dense_eval, doc_ids)
        hybrid_val_ndcg = rrf_ndcg
    else:
        hybrid_method = f"weighted score interpolation (alpha={best_alpha}, minmax-normalized)"
        hybrid_val_fused = weighted_fuse(bm25_val, dense_val, best_alpha)
        hybrid_eval_fused = weighted_fuse(bm25_eval, dense_eval, best_alpha)
        hybrid_val_ndcg = best_w_ndcg

    print(f"\nHybrid method chosen: {hybrid_method} (val_ndcg10={hybrid_val_ndcg:.4f})")

    hybrid_val_run = {cid: topk_from_scores(v, doc_ids, 100) for cid, v in hybrid_val_fused.items()}
    hybrid_eval_run = {cid: topk_from_scores(v, doc_ids, 100) for cid, v in hybrid_eval_fused.items()}
    write_trec(os.path.join(PRED_DIR, "t3_hybrid.trec"), "hybrid", hybrid_eval_run)

    # ---------- pick best first-stage system to rerank ----------
    candidates = {
        "bm25": (rj["task1"]["val_ndcg10"], {cid: [d for d, s in topk_from_scores(bm25_val[cid], doc_ids, 100)] for cid in bm25_val},
                 {cid: [d for d, s in topk_from_scores(bm25_eval[cid], doc_ids, 100)] for cid in bm25_eval}),
        "general": (t2["val_ndcg10_general"], None, None),
        "scientific": (t2["val_ndcg10_scientific"], None, None),
        "hybrid": (hybrid_val_ndcg,
                   {cid: [d for d, s in docs] for cid, docs in hybrid_val_run.items()},
                   {cid: [d for d, s in docs] for cid, docs in hybrid_eval_run.items()}),
    }
    # load general/scientific val+eval runs from task2_cache.json (saved by task2_dense.py)
    with open(os.path.join(CODE_DIR, "task2_cache.json")) as f:
        t2_cache = json.load(f)
    for tag in ["general", "scientific"]:
        val_run = {int(cid): [d for d, s in docs] for cid, docs in t2_cache[tag]["val"].items()}
        eval_run = {int(cid): [d for d, s in docs] for cid, docs in t2_cache[tag]["eval"].items()}
        score, _, _ = candidates[tag]
        candidates[tag] = (score, val_run, eval_run)

    best_system_name = max(candidates, key=lambda k: candidates[k][0])
    best_score, best_val_run, best_eval_run = candidates[best_system_name]
    print(f"\nBest first-stage system to rerank: {best_system_name} (val_ndcg10={best_score:.4f})")

    # ---------- cross-encoder rerank, tune k ----------
    cross_encoder = CrossEncoder(RERANKER_MODEL, device=device)

    def rerank_run(run, claims_by_id, k, measure_latency=False):
        out = {}
        latencies = []
        for c in claims_by_id:
            cid = c["id"]
            top100 = run[cid]
            topk_docs = top100[:k]
            rest = top100[k:]
            pairs = [(c["claim"], corpus[d]["text"]) for d in topk_docs]
            t0 = time.time()
            scores = cross_encoder.predict(pairs, batch_size=32)
            if measure_latency:
                latencies.append((time.time() - t0) * 1000)
            order = np.argsort(-scores)
            reranked_topk = [topk_docs[i] for i in order]
            out[cid] = [(d, 0.0) for d in reranked_topk] + [(d, 0.0) for d in rest]
        return out, latencies

    val_claims_by_id = val_claims
    best_k, best_rerank_ndcg, best_latency = None, -1, None
    for k in [10, 20, 30, 50]:
        reranked_val, lat = rerank_run(best_val_run, val_claims_by_id, k, measure_latency=True)
        reranked_val_ids = {cid: [d for d, s in docs] for cid, docs in reranked_val.items()}
        ndcg, recall, mrr_, _ = evaluate_run(reranked_val_ids, val_claims)
        avg_lat = sum(lat) / len(lat)
        print(f"rerank k={k}: val_ndcg10={ndcg:.4f} recall100={recall:.4f} avg_latency_ms={avg_lat:.1f}")
        if ndcg > best_rerank_ndcg:
            best_rerank_ndcg, best_k, best_latency = ndcg, k, avg_lat

    print(f"\nBest rerank k={best_k} val_ndcg10={best_rerank_ndcg:.4f} latency_ms={best_latency:.1f}")

    reranked_eval, _ = rerank_run(best_eval_run, eval_claims, best_k, measure_latency=False)
    write_trec(os.path.join(PRED_DIR, "t3_rerank.trec"), "rerank", reranked_eval)

    # ---------- persist results ----------
    rj["task3"]["hybrid_method"] = hybrid_method
    rj["task3"]["reranker_model"] = RERANKER_MODEL
    rj["task3"]["rerank_top_k"] = best_k
    rj["task3"]["val_ndcg10_hybrid"] = hybrid_val_ndcg
    rj["task3"]["val_ndcg10_rerank"] = best_rerank_ndcg
    rj["task3"]["rerank_query_latency_ms"] = best_latency
    with open(RESULTS_JSON, "w") as f:
        json.dump(rj, f, indent=2)

    meta = {
        "best_dense_for_hybrid": best_dense_tag,
        "hybrid_method": hybrid_method,
        "best_system_for_rerank": best_system_name,
        "best_system_val_ndcg10": best_score,
        "rerank_k": best_k,
    }
    with open(os.path.join(CODE_DIR, "task3_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # cache hybrid + reranked val/eval run doc-lists for Task 5 to reuse without recomputation
    reranked_val, _ = rerank_run(best_val_run, val_claims_by_id, best_k, measure_latency=False)
    cache = {
        "hybrid": {
            "val": {str(cid): [d for d, s in docs] for cid, docs in hybrid_val_run.items()},
            "eval": {str(cid): [d for d, s in docs] for cid, docs in hybrid_eval_run.items()},
        },
        "rerank": {
            "val": {str(cid): [d for d, s in docs] for cid, docs in reranked_val.items()},
            "eval": {str(cid): [d for d, s in docs] for cid, docs in reranked_eval.items()},
        },
    }
    with open(os.path.join(CODE_DIR, "task3_cache.json"), "w") as f:
        json.dump(cache, f)

    print(f"\nDone in {time.time()-t_start:.1f}s. Wrote t3_hybrid.trec, t3_rerank.trec, updated results.json")


if __name__ == "__main__":
    main()
