"""Write TREC run files that satisfy check_format.py's rules:
   - claim_id Q0 doc_id rank score run_name, whitespace separated
   - every claim in the split present, exactly 100 unique doc_ids, ranks 1..100
   - scores non-increasing as rank increases
"""
import os

TOP_K = 100


def write_trec(path, run_name, ranked_lists):
    """ranked_lists: dict claim_id -> list of (doc_id, score), already sorted best-first,
    length >= 100, unique doc_ids. Truncates to 100.

    Emits SYNTHETIC strictly-decreasing scores (ignoring the raw score magnitudes) so that any
    trec_eval-style tool that re-sorts by the score column reproduces exactly our intended rank
    order. Raw scores from different stages (BM25, cosine sim, cross-encoder logits) live on
    incomparable scales, so trusting them directly risks a grader's re-sort silently reordering
    results relative to what we intended by `rank`.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for claim_id in sorted(ranked_lists):
            docs = ranked_lists[claim_id][:TOP_K]
            if len(docs) < TOP_K:
                raise ValueError(f"claim {claim_id}: only {len(docs)} docs, need {TOP_K}")
            seen = set()
            for rank, (doc_id, _score) in enumerate(docs, 1):
                if doc_id in seen:
                    raise ValueError(f"claim {claim_id}: duplicate doc_id {doc_id}")
                seen.add(doc_id)
                synthetic_score = 1.0 - (rank - 1) * 1e-4
                f.write(f"{claim_id} Q0 {doc_id} {rank} {synthetic_score:.6f} {run_name}\n")


def pad_to_100(ranked, all_doc_ids, fallback_fill=None):
    """ranked: list of (doc_id, score) possibly < 100 or with duplicates removed already.
    Pads with remaining corpus doc_ids (score decreasing from the last real score) to reach 100.
    fallback_fill: optional ordered list of doc_ids (e.g. BM25 order) to prefer for padding."""
    have = {d for d, _ in ranked}
    out = list(ranked)
    last_score = out[-1][1] if out else 0.0
    pool = []
    if fallback_fill:
        pool.extend(d for d in fallback_fill if d not in have)
    pool.extend(d for d in all_doc_ids if d not in have and d not in pool)
    i = 0
    while len(out) < 100 and i < len(pool):
        last_score -= 1e-6
        out.append((pool[i], last_score))
        have.add(pool[i])
        i += 1
    return out[:100]
