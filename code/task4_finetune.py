"""Task 4 - Domain fine-tuning of a bi-encoder.

Fine-tunes `all-MiniLM-L6-v2` on train_claims twice with MultipleNegativesRankingLoss:
  (a) random negatives (random corpus docs, not the claim's gold docs)
  (b) hard negatives (the top 5 non-gold docs in Task 1 BM25's top 30; the Task 2 dense candidates
      come after them in the pool, so they are only used if 26+ of BM25's top 30 are gold)

Writes predictions/t4_random.trec and predictions/t4_hard.trec (eval claims), and records
val nDCG@10 for both into results.json, and compares train-claim with val nDCG@10 to look for overfitting
(report.md Q3).

Usage: python code/task4_finetune.py   (run inside the `scifact` conda env)
"""
import json
import os
import random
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
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
RESULTS_JSON = os.path.join(ROOT, "results.json")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 42
N_HARD_NEG = 5
EPOCHS = 3
BATCH_SIZE = 16


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_random_negative_examples(train_claims, corpus, doc_ids):
    """MultipleNegativesRankingLoss treats a 2-element InputExample(texts=[a, b]) as "b IS a
    correct match for a" -- there is no way to express a plain negative as a separate 2-tuple
    row (that would train the model to treat the negative doc as a positive!). Explicit
    negatives must be extra elements of the SAME example as their positive:
    InputExample(texts=[anchor, positive, negative, ...])."""
    examples = []
    all_ids = set(doc_ids)
    for c in train_claims:
        gold = set(c.get("gold", {}).keys())
        if not gold:
            continue
        for g in gold:
            if g not in corpus:
                continue
            neg_pool = list(all_ids - gold)
            neg_id = random.choice(neg_pool)
            examples.append(InputExample(texts=[c["claim"], corpus[g]["text"], corpus[neg_id]["text"]]))
    return examples


def hard_negative_pool(bm25_top, dense_top, gold):
    """BM25 candidates first, then dense ones, without gold docs and without repeats, in that order."""
    seen = set()
    return [d for d in bm25_top + dense_top if d not in gold and not (d in seen or seen.add(d))]


def build_hard_negative_examples(train_claims, corpus, doc_ids, bm25, dense_model, doc_emb):
    """Every example gets EXACTLY N_HARD_NEG negatives (padded with random non-gold docs if the
    mined pool is short). sentence-transformers' legacy fit() converts the whole InputExample
    list into a HF Dataset via a single dataset-wide zip(*all_examples_texts) -- if example text
    lengths vary, that zip silently truncates EVERY example down to the shortest one's length,
    so a fixed-length contract across all examples is required, not just encouraged."""
    all_ids = set(doc_ids)
    examples = []
    for c in train_claims:
        gold = set(c.get("gold", {}).keys())
        if not gold:
            continue
        q_tokens = tokenize(c["claim"])
        bm25_scores = np.array(bm25.get_scores(q_tokens))
        bm25_top = [doc_ids[i] for i in np.argsort(-bm25_scores)[:30]]
        q_emb = dense_model.encode([c["claim"]], convert_to_numpy=True, normalize_embeddings=True)[0]
        dense_scores = doc_emb @ q_emb
        dense_top = [doc_ids[i] for i in np.argsort(-dense_scores)[:30]]
        hard_pool_unique = hard_negative_pool(bm25_top, dense_top, gold)
        for g in gold:
            if g not in corpus:
                continue
            negs = list(hard_pool_unique[:N_HARD_NEG])
            if len(negs) < N_HARD_NEG:
                fallback_pool = list(all_ids - gold - set(negs))
                random.shuffle(fallback_pool)
                negs += fallback_pool[:N_HARD_NEG - len(negs)]
            neg_texts = [corpus[neg_id]["text"] for neg_id in negs]
            examples.append(InputExample(texts=[c["claim"], corpus[g]["text"]] + neg_texts))
    return examples


def finetune(base_model_name, examples, device, out_name):
    set_seed(SEED)
    model = SentenceTransformer(base_model_name, device=device)
    loader = DataLoader(examples, shuffle=True, batch_size=BATCH_SIZE)
    loss = losses.MultipleNegativesRankingLoss(model)
    t0 = time.time()
    model.fit(train_objectives=[(loader, loss)], epochs=EPOCHS, warmup_steps=int(0.1 * len(loader) * EPOCHS),
              show_progress_bar=True, use_amp=(device == "cuda"))
    print(f"[{out_name}] fine-tuned in {time.time()-t0:.1f}s on {len(examples)} examples")
    return model


def encode_and_rank(model, corpus, doc_ids, claims):
    texts = [corpus[d]["text"] for d in doc_ids]
    doc_emb = model.encode(texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True,
                            show_progress_bar=True)
    run = {}
    for c in claims:
        q_emb = model.encode([c["claim"]], convert_to_numpy=True, normalize_embeddings=True)[0]
        scores = doc_emb @ q_emb
        top_idx = np.argsort(-scores)[:100]
        run[c["id"]] = [(doc_ids[i], float(scores[i])) for i in top_idx]
    return run


def main():
    set_seed(SEED)
    corpus = load_corpus()
    doc_ids = list(corpus.keys())
    train_claims = load_claims("train")
    val_claims = load_claims("val")
    eval_claims = load_claims("eval")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} train={len(train_claims)} (with gold: {sum(1 for c in train_claims if c.get('gold'))})")

    with open(os.path.join(CODE_DIR, "task1_bm25_params.json")) as f:
        bm25_params = json.load(f)
    tokenized = [tokenize(corpus[d]["text"]) for d in doc_ids]
    bm25 = BM25Okapi(tokenized, k1=bm25_params["k1"], b=bm25_params["b"])

    with open(RESULTS_JSON) as f:
        rj = json.load(f)
    general_model_name = rj["task2"]["general_model"]
    mining_model = SentenceTransformer(general_model_name, device=device)
    mining_texts = [corpus[d]["text"] for d in doc_ids]
    mining_doc_emb = mining_model.encode(mining_texts, batch_size=64, convert_to_numpy=True,
                                          normalize_embeddings=True, show_progress_bar=True)

    # ---------------- random negatives ----------------
    rand_examples = build_random_negative_examples(train_claims, corpus, doc_ids)
    print(f"random-negative examples: {len(rand_examples)}")
    model_rand = finetune(BASE_MODEL, rand_examples, device, "random")
    val_run_rand = encode_and_rank(model_rand, corpus, doc_ids, val_claims)
    eval_run_rand = encode_and_rank(model_rand, corpus, doc_ids, eval_claims)
    val_run_rand_ids = {cid: [d for d, s in docs] for cid, docs in val_run_rand.items()}
    ndcg_rand, recall_rand, mrr_rand, _ = evaluate_run(val_run_rand_ids, val_claims)
    print(f"RANDOM negatives: val_ndcg10={ndcg_rand:.4f} recall100={recall_rand:.4f} mrr={mrr_rand:.4f}")
    write_trec(os.path.join(PRED_DIR, "t4_random.trec"), "ft_random", eval_run_rand)

    del model_rand
    if device == "cuda":
        torch.cuda.empty_cache()

    # ---------------- hard negatives ----------------
    hard_examples = build_hard_negative_examples(train_claims, corpus, doc_ids, bm25, mining_model, mining_doc_emb)
    print(f"hard-negative examples: {len(hard_examples)}")
    del mining_model
    if device == "cuda":
        torch.cuda.empty_cache()
    model_hard = finetune(BASE_MODEL, hard_examples, device, "hard")
    val_run_hard = encode_and_rank(model_hard, corpus, doc_ids, val_claims)
    eval_run_hard = encode_and_rank(model_hard, corpus, doc_ids, eval_claims)
    val_run_hard_ids = {cid: [d for d, s in docs] for cid, docs in val_run_hard.items()}
    ndcg_hard, recall_hard, mrr_hard, _ = evaluate_run(val_run_hard_ids, val_claims)
    print(f"HARD negatives: val_ndcg10={ndcg_hard:.4f} recall100={recall_hard:.4f} mrr={mrr_hard:.4f}")
    write_trec(os.path.join(PRED_DIR, "t4_hard.trec"), "ft_hard", eval_run_hard)

    # ---------------- overfitting check: train-set nDCG vs val-set nDCG ----------------
    train_with_gold = [c for c in train_claims if c.get("gold")]
    train_run_hard = encode_and_rank(model_hard, corpus, doc_ids, train_with_gold)
    train_run_hard_ids = {cid: [d for d, s in docs] for cid, docs in train_run_hard.items()}
    ndcg_train_hard, _, _, _ = evaluate_run(train_run_hard_ids, train_with_gold)
    print(f"HARD negatives: TRAIN nDCG@10={ndcg_train_hard:.4f} vs VAL nDCG@10={ndcg_hard:.4f} "
          f"(gap={ndcg_train_hard - ndcg_hard:.4f})")

    with open(RESULTS_JSON) as f:
        rj = json.load(f)
    rj["task4"]["base_model"] = BASE_MODEL
    rj["task4"]["val_ndcg10_random_negatives"] = ndcg_rand
    rj["task4"]["val_ndcg10_hard_negatives"] = ndcg_hard
    with open(RESULTS_JSON, "w") as f:
        json.dump(rj, f, indent=2)

    meta = {
        "val_ndcg10_random": ndcg_rand, "val_ndcg10_hard": ndcg_hard,
        "train_ndcg10_hard": ndcg_train_hard, "overfit_gap_hard": ndcg_train_hard - ndcg_hard,
        "n_random_examples": len(rand_examples), "n_hard_examples": len(hard_examples),
    }
    with open(os.path.join(CODE_DIR, "task4_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    cache = {
        "random": {
            "val": {str(cid): [d for d, s in docs] for cid, docs in val_run_rand.items()},
            "eval": {str(cid): [d for d, s in docs] for cid, docs in eval_run_rand.items()},
        },
        "hard": {
            "val": {str(cid): [d for d, s in docs] for cid, docs in val_run_hard.items()},
            "eval": {str(cid): [d for d, s in docs] for cid, docs in eval_run_hard.items()},
        },
    }
    with open(os.path.join(CODE_DIR, "task4_cache.json"), "w") as f:
        json.dump(cache, f)

    print("\nDone. Wrote t4_random.trec, t4_hard.trec, updated results.json")


if __name__ == "__main__":
    main()
