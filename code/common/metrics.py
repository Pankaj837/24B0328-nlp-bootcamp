"""Retrieval metrics for internal validation (nDCG@10, Recall@100, MRR).
Doc-level relevance: a doc is relevant to a claim iff doc_id is in claim's gold evidence dict.
(NEI claims have empty gold; per the problem statement, eval metrics over eval claims only count
claims with >=1 gold doc. We apply the same convention here for consistency.)
"""
import math


def ndcg_at_k(ranked_doc_ids, gold_doc_ids, k=10):
    if not gold_doc_ids:
        return None
    dcg = 0.0
    for i, doc_id in enumerate(ranked_doc_ids[:k], 1):
        rel = 1.0 if doc_id in gold_doc_ids else 0.0
        if rel:
            dcg += rel / math.log2(i + 1)
    ideal_hits = min(len(gold_doc_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked_doc_ids, gold_doc_ids, k=100):
    if not gold_doc_ids:
        return None
    hit = len(set(ranked_doc_ids[:k]) & gold_doc_ids)
    return hit / len(gold_doc_ids)


def mrr(ranked_doc_ids, gold_doc_ids, k=100):
    if not gold_doc_ids:
        return None
    for i, doc_id in enumerate(ranked_doc_ids[:k], 1):
        if doc_id in gold_doc_ids:
            return 1.0 / i
    return 0.0


def evaluate_run(run, claims):
    """run: dict claim_id -> [doc_id,...] ranked (len>=100). claims: list with "gold" dict (may be empty/missing).
    Returns (macro_ndcg10, macro_recall100, macro_mrr, per_claim_ndcg10 dict) averaged only over claims
    with non-empty gold (matches problem statement's eval convention)."""
    ndcgs, recalls, mrrs, per_claim = [], [], [], {}
    for c in claims:
        gold = set(c.get("gold", {}).keys())
        if not gold:
            continue
        ranked = run.get(c["id"], [])
        n = ndcg_at_k(ranked, gold, 10)
        r = recall_at_k(ranked, gold, 100)
        m = mrr(ranked, gold, 100)
        ndcgs.append(n)
        recalls.append(r)
        mrrs.append(m)
        per_claim[c["id"]] = n
    if not ndcgs:
        return None, None, None, {}
    return (sum(ndcgs) / len(ndcgs), sum(recalls) / len(recalls), sum(mrrs) / len(mrrs), per_claim)
