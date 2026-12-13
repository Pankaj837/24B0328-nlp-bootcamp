"""Task 1 - Lexical baseline (BM25).

Builds a BM25 index over the corpus (title + abstract), tunes k1/b on val nDCG@10,
then writes predictions/t1_bm25.trec (eval claims) and predictions/val_bm25.trec (val claims).

Usage: python code/task1_bm25.py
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
from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def build_index(corpus):
    doc_ids = list(corpus.keys())
    tokenized = [tokenize(corpus[d]["text"]) for d in doc_ids]
    return doc_ids, tokenized


def rank_all(bm25, doc_ids, claims):
    run = {}
    for c in claims:
        q_tokens = tokenize(c["claim"])
        scores = bm25.get_scores(q_tokens)
        ranked = sorted(zip(doc_ids, scores), key=lambda x: -x[1])[:100]
        run[c["id"]] = ranked
    return run


def main():
    t0 = time.time()
    corpus = load_corpus()
    doc_ids, tokenized = build_index(corpus)
    train_claims = load_claims("train")
    val_claims = load_claims("val")
    eval_claims = load_claims("eval")
    print(f"Loaded corpus={len(corpus)} train={len(train_claims)} val={len(val_claims)} eval={len(eval_claims)}")

    # Grid search k1, b on val nDCG@10
    best = None
    grid = [(k1, b) for k1 in [0.9, 1.2, 1.5, 1.8, 2.0] for b in [0.3, 0.5, 0.65, 0.75, 0.9]]
    for k1, b in grid:
        bm25 = BM25Okapi(tokenized, k1=k1, b=b)
        run = rank_all(bm25, doc_ids, val_claims)
        run_ids_only = {cid: [d for d, s in docs] for cid, docs in run.items()}
        ndcg10, recall100, mrr_, _ = evaluate_run(run_ids_only, val_claims)
        print(f"k1={k1} b={b} val_ndcg10={ndcg10:.4f} recall100={recall100:.4f} mrr={mrr_:.4f}")
        if best is None or ndcg10 > best[0]:
            best = (ndcg10, recall100, mrr_, k1, b)

    ndcg10, recall100, mrr_, k1, b = best
    print(f"\nBEST k1={k1} b={b} val_ndcg10={ndcg10:.4f} recall100={recall100:.4f} mrr={mrr_:.4f}")

    bm25 = BM25Okapi(tokenized, k1=k1, b=b)

    val_run = rank_all(bm25, doc_ids, val_claims)
    eval_run = rank_all(bm25, doc_ids, eval_claims)

    write_trec(os.path.join(PRED_DIR, "val_bm25.trec"), "bm25", val_run)
    write_trec(os.path.join(PRED_DIR, "t1_bm25.trec"), "bm25", eval_run)

    cache = {
        "val": {str(cid): [d for d, s in docs] for cid, docs in val_run.items()},
        "eval": {str(cid): [d for d, s in docs] for cid, docs in eval_run.items()},
    }
    with open(os.path.join(os.path.dirname(PRED_DIR), "code", "task1_cache.json"), "w") as f:
        json.dump(cache, f)

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s. Wrote val_bm25.trec and t1_bm25.trec")

    out = {
        "k1": k1, "b": b,
        "val_ndcg10": ndcg10, "val_recall100": recall100, "val_mrr": mrr_,
    }
    with open(os.path.join(os.path.dirname(PRED_DIR), "code", "task1_bm25_params.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
