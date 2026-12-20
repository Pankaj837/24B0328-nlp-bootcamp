"""Task 2 - Dense retrieval with two pretrained bi-encoders (general + scientific).

For each model: encode corpus (index time), encode+score claims (query latency), write
predictions/{t2_general,t2_scientific}.trec (eval) + predictions/val_general.trec (val, for Q1).
Records index time, per-query latency, and peak memory into results.json.

Usage: python code/task2_dense.py
"""
import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.data import load_corpus, load_claims, PRED_DIR
from common.trec_io import write_trec
from common.metrics import evaluate_run

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODELS = {
    "general": "sentence-transformers/all-mpnet-base-v2",
    "scientific": "sentence-transformers/allenai-specter",
}

RESULTS_JSON = os.path.join(os.path.dirname(PRED_DIR), "results.json")


def process_rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        return None


def run_model(tag, model_name, corpus, doc_ids, val_claims, eval_claims):
    print(f"\n=== {tag}: {model_name} ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = SentenceTransformer(model_name, device=device)

    texts = [corpus[d]["text"] for d in doc_ids]
    t0 = time.time()
    doc_emb = model.encode(texts, batch_size=32, convert_to_numpy=True,
                            normalize_embeddings=True, show_progress_bar=True)
    index_time = time.time() - t0
    peak_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device == "cuda" else process_rss_mb()
    print(f"index_time={index_time:.2f}s peak_mem_mb={peak_mb:.1f}")

    def rank_claims(claims):
        run = {}
        latencies = []
        for c in claims:
            t1 = time.time()
            q_emb = model.encode([c["claim"]], convert_to_numpy=True, normalize_embeddings=True)  # noqa: F821
            scores = doc_emb @ q_emb[0]
            latencies.append((time.time() - t1) * 1000)
            top_idx = np.argsort(-scores)[:100]
            run[c["id"]] = [(doc_ids[i], float(scores[i])) for i in top_idx]
        return run, latencies

    val_run, val_lat = rank_claims(val_claims)
    eval_run, eval_lat = rank_claims(eval_claims)
    avg_latency_ms = sum(val_lat + eval_lat) / len(val_lat + eval_lat)

    val_run_ids = {cid: [d for d, s in docs] for cid, docs in val_run.items()}
    ndcg10, recall100, mrr_, _ = evaluate_run(val_run_ids, val_claims)
    print(f"val_ndcg10={ndcg10:.4f} recall100={recall100:.4f} mrr={mrr_:.4f} avg_query_latency_ms={avg_latency_ms:.2f}")

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "val_run": val_run, "eval_run": eval_run,
        "ndcg10": ndcg10, "recall100": recall100, "mrr": mrr_,
        "index_time": index_time, "peak_mem_mb": peak_mb, "avg_latency_ms": avg_latency_ms,
    }


def main():
    corpus = load_corpus()
    doc_ids = list(corpus.keys())
    val_claims = load_claims("val")
    eval_claims = load_claims("eval")
    print(f"corpus={len(corpus)} val={len(val_claims)} eval={len(eval_claims)} device={'cuda' if torch.cuda.is_available() else 'cpu'}")

    results = {}
    for tag, model_name in MODELS.items():
        results[tag] = run_model(tag, model_name, corpus, doc_ids, val_claims, eval_claims)

    write_trec(os.path.join(PRED_DIR, "t2_general.trec"), "general", results["general"]["eval_run"])
    write_trec(os.path.join(PRED_DIR, "t2_scientific.trec"), "scientific", results["scientific"]["eval_run"])
    write_trec(os.path.join(PRED_DIR, "val_general.trec"), "general", results["general"]["val_run"])

    # persist eval+val runs as npz-free json for downstream tasks (hybrid/rerank need scored lists)
    cache = {tag: {"val": {str(k): v for k, v in results[tag]["val_run"].items()},
                   "eval": {str(k): v for k, v in results[tag]["eval_run"].items()}}
             for tag in MODELS}
    with open(os.path.join(os.path.dirname(PRED_DIR), "code", "task2_cache.json"), "w") as f:
        json.dump(cache, f)

    with open(RESULTS_JSON) as f:
        rj = json.load(f)
    rj["task2"]["general_model"] = MODELS["general"]
    rj["task2"]["scientific_model"] = MODELS["scientific"]
    rj["task2"]["val_ndcg10_general"] = results["general"]["ndcg10"]
    rj["task2"]["val_ndcg10_scientific"] = results["scientific"]["ndcg10"]
    rj["task2"]["index_time_sec"] = {"general": results["general"]["index_time"], "scientific": results["scientific"]["index_time"]}
    rj["task2"]["query_latency_ms"] = {"general": results["general"]["avg_latency_ms"], "scientific": results["scientific"]["avg_latency_ms"]}
    rj["task2"]["memory_mb"] = {"general": results["general"]["peak_mem_mb"], "scientific": results["scientific"]["peak_mem_mb"]}
    with open(RESULTS_JSON, "w") as f:
        json.dump(rj, f, indent=2)

    print("\nDone. Wrote t2_general.trec, t2_scientific.trec, val_general.trec, task2_cache.json, updated results.json")


if __name__ == "__main__":
    main()
