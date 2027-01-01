"""Task 5 - Claim Verification & Error Analysis.

1. Picks the overall best retriever (highest val nDCG@10 across all runs built in Tasks 1-4).
2. For each claim's top-N retrieved docs, scores (sentence, claim) pairs with an NLI model
   (fine-tuned on the training claims first, see build_nli_finetune_examples), aggregates to a per-doc SUPPORT/CONTRADICT/neutral verdict, tunes a confidence
   threshold on val (claim,doc,label) F1, and emits up to 3 (doc,label) rows per claim.
3. On validation claims, tags every claim whose predicted (doc,label) set doesn't exactly match
   gold with one rule-based error category.

Usage: python code/task5_verify.py   (run inside the `scifact` conda env)
"""
import csv
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.data import load_corpus, load_claims, read_jsonl, PRED_DIR, DATA_DIR

import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from rank_bm25 import BM25Okapi

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
RESULTS_JSON = os.path.join(ROOT, "results.json")
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
TOP_N_CANDIDATES = 10  # docs per claim considered for verification
TOP_N_SENTENCES = 3  # most claim-relevant sentences per doc scored by NLI (reduces spurious
# high-confidence NLI errors on off-topic sentences within an otherwise-relevant abstract --
# both NLI checkpoints tested confidently mislabel unrelated premise/hypothesis pairs as
# "contradiction" instead of "neutral", so scoring every sentence multiplies that risk)
NEUTRAL_MARGIN = 0.15  # winning class prob must exceed neutral prob by this much
SEED = 42
FT_EPOCHS = 2
FT_BATCH_SIZE = 8
FT_LR = 2e-5
BM25_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
NUM_RE = re.compile(r"\d")
WORD_RE = re.compile(r"[a-z]{3,}")
STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "that", "this", "with", "from", "have",
    "has", "had", "not", "but", "can", "its", "all", "also", "may", "than", "such", "been",
    "into", "more", "most", "these", "those", "which", "their", "after", "between", "both",
}


def claim_relevant_sentences(claim_text, sentences, top_n=TOP_N_SENTENCES):
    if len(sentences) <= top_n:
        return sentences
    claim_words = {w for w in WORD_RE.findall(claim_text.lower()) if w not in STOPWORDS}
    if not claim_words:
        return sentences[:top_n]
    scored = []
    for s in sentences:
        s_words = {w for w in WORD_RE.findall(s.lower()) if w not in STOPWORDS}
        overlap = len(claim_words & s_words)
        scored.append((overlap, s))
    scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored[:top_n]]


def load_all_caches():
    caches = {}
    for name, fname in [("task1", "task1_cache.json"), ("task2", "task2_cache.json"),
                         ("task3", "task3_cache.json"), ("task4", "task4_cache.json")]:
        path = os.path.join(CODE_DIR, fname)
        if os.path.exists(path):
            with open(path) as f:
                caches[name] = json.load(f)
    return caches


def ranked_ids(run):
    """{claim_id: [doc_id, ...]} from a cached run. task2_cache.json stores [doc_id, score] pairs, the others plain ids."""
    return {int(cid): [d[0] if isinstance(d, list) else d for d in docs] for cid, docs in run.items()}


def pick_best_retriever(rj, caches):
    """Returns (name, val_run{int cid -> [doc_ids]}, eval_run{...})"""
    scored = []
    t1, t2, t3, t4 = rj["task1"], rj["task2"], rj["task3"], rj["task4"]
    if t1.get("val_ndcg10") is not None and "task1" in caches:
        scored.append(("bm25", t1["val_ndcg10"], caches["task1"]["val"], caches["task1"]["eval"]))
    if t2.get("val_ndcg10_general") is not None and "task2" in caches:
        scored.append(("general", t2["val_ndcg10_general"], caches["task2"]["general"]["val"], caches["task2"]["general"]["eval"]))
    if t2.get("val_ndcg10_scientific") is not None and "task2" in caches:
        scored.append(("scientific", t2["val_ndcg10_scientific"], caches["task2"]["scientific"]["val"], caches["task2"]["scientific"]["eval"]))
    if t3.get("val_ndcg10_hybrid") is not None and "task3" in caches:
        scored.append(("hybrid", t3["val_ndcg10_hybrid"], caches["task3"]["hybrid"]["val"], caches["task3"]["hybrid"]["eval"]))
    if t3.get("val_ndcg10_rerank") is not None and "task3" in caches:
        scored.append(("rerank", t3["val_ndcg10_rerank"], caches["task3"]["rerank"]["val"], caches["task3"]["rerank"]["eval"]))
    if t4.get("val_ndcg10_random_negatives") is not None and "task4" in caches:
        scored.append(("ft_random", t4["val_ndcg10_random_negatives"], caches["task4"]["random"]["val"], caches["task4"]["random"]["eval"]))
    if t4.get("val_ndcg10_hard_negatives") is not None and "task4" in caches:
        scored.append(("ft_hard", t4["val_ndcg10_hard_negatives"], caches["task4"]["hard"]["val"], caches["task4"]["hard"]["eval"]))
    if not scored:
        raise RuntimeError("No retriever runs found in caches — run tasks 1-4 first.")
    name, score, val_run_raw, eval_run_raw = max(scored, key=lambda x: x[1])
    val_run, eval_run = ranked_ids(val_run_raw), ranked_ids(eval_run_raw)
    print(f"Best retriever for verification: {name} (val_ndcg10={score:.4f})")
    return name, val_run, eval_run


class NLIScorer:
    def __init__(self, model_name, device, model=None, tokenizer=None):
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.model = model or AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.model.eval()
        self.device = device
        # label mapping for this checkpoint: 0=entailment,1=neutral,2=contradiction
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.entail_idx = [i for i, l in id2label.items() if "entail" in l][0]
        self.contra_idx = [i for i, l in id2label.items() if "contra" in l][0]
        self.neutral_idx = 3 - self.entail_idx - self.contra_idx

    @torch.no_grad()
    def score_pairs(self, premises, hypotheses, batch_size=32):
        """Returns (entail_probs, contra_probs, neutral_probs) arrays."""
        entail, contra, neutral = [], [], []
        neutral_idx = self.neutral_idx
        for i in range(0, len(premises), batch_size):
            batch_p = premises[i:i + batch_size]
            batch_h = hypotheses[i:i + batch_size]
            enc = self.tokenizer(batch_p, batch_h, padding=True, truncation=True, max_length=256,
                                  return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            entail.extend(probs[:, self.entail_idx].tolist())
            contra.extend(probs[:, self.contra_idx].tolist())
            neutral.extend(probs[:, neutral_idx].tolist())
        return np.array(entail), np.array(contra), np.array(neutral)


def doc_level_verdict(scorer, claim_text, doc):
    """Scores the claim's most lexically-relevant sentences in doc (not all of them, to limit
    spurious high-confidence NLI errors on off-topic sentences -- see TOP_N_SENTENCES comment).
    Returns (label, confidence) with label in {SUPPORT, CONTRADICT}, or (None, 0) if no sentence
    clears NEUTRAL_MARGIN over the neutral class for either entailment or contradiction."""
    all_sentences = doc["abstract"] or [doc["text"]]
    sentences = claim_relevant_sentences(claim_text, all_sentences)
    premises = sentences
    hypotheses = [claim_text] * len(sentences)
    entail, contra, neutral = scorer.score_pairs(premises, hypotheses)
    best_entail_i, best_contra_i = int(np.argmax(entail)), int(np.argmax(contra))
    entail_conf = entail[best_entail_i] if (entail[best_entail_i] - neutral[best_entail_i]) > NEUTRAL_MARGIN else -1.0
    contra_conf = contra[best_contra_i] if (contra[best_contra_i] - neutral[best_contra_i]) > NEUTRAL_MARGIN else -1.0
    if entail_conf < 0 and contra_conf < 0:
        return None, 0.0
    if entail_conf >= contra_conf:
        return "SUPPORT", float(entail_conf)
    else:
        return "CONTRADICT", float(contra_conf)


def predict_claims(scorer, corpus, claims, retriever_run, threshold, top_n=TOP_N_CANDIDATES):
    """Returns dict claim_id -> list of (doc_id, label) up to 3, sorted by confidence desc."""
    out = {}
    for c in claims:
        cand_docs = retriever_run.get(c["id"], [])[:top_n]
        scored = []
        for d in cand_docs:
            if d not in corpus:
                continue
            label, conf = doc_level_verdict(scorer, c["claim"], corpus[d])
            if label is not None and conf >= threshold:
                scored.append((d, label, conf))
        scored.sort(key=lambda x: -x[2])
        out[c["id"]] = [(d, lab) for d, lab, conf in scored[:3]]
    return out


def f1_against_gold(predictions, claims):
    tp = fp = fn = 0
    for c in claims:
        gold = {(c["id"], did, lab) for did, lab in c.get("gold", {}).items()}
        pred = {(c["id"], did, lab) for did, lab in predictions.get(c["id"], [])}
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def write_verification_csv(path, predictions):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "doc_id", "label"])
        for cid in sorted(predictions):
            for doc_id, label in predictions[cid]:
                w.writerow([cid, doc_id, label])


def categorize_error(claim, pred_pairs, retriever_candidates):
    gold = claim.get("gold", {})
    gold_docs = set(gold.keys())
    pred_docs = {d for d, _ in pred_pairs}

    if gold_docs and not (gold_docs & set(retriever_candidates)):
        return "retrieval_miss"
    if len(gold_docs) >= 2 and gold_docs != pred_docs:
        return "needs_multiple_docs"
    shared_docs = gold_docs & pred_docs
    for d in shared_docs:
        if gold[d] != dict(pred_pairs).get(d):
            return "negation"
    if NUM_RE.search(claim["claim"]):
        return "numerical"
    if gold_docs and pred_docs and gold_docs != pred_docs:
        return "entity_mismatch"
    return "other"


def bm25_tokenize(text):
    return BM25_TOKEN_RE.findall(text.lower())


def build_nli_finetune_examples(corpus, bm25, doc_ids, entail_idx, contra_idx, neutral_idx):
    """Builds (premise, hypothesis, label_idx) triples from train_claims.jsonl's sentence-level
    evidence: positives (actual gold sentence, claim) -> entailment/contradiction; negatives
    (non-evidence sentence from the same gold doc, or a BM25 hard-negative doc's sentence,
    claim) -> neutral. The neutral examples directly target the failure mode we measured: the
    base NLI checkpoint confidently calls topically-related-but-irrelevant sentences
    "contradiction" instead of "neutral"."""
    raw = read_jsonl(os.path.join(DATA_DIR, "train_claims.jsonl"))
    examples = []
    rng = random.Random(SEED)
    for r in raw:
        claim_text = r["claim"]
        evidence = r.get("evidence", [])
        gold_doc_ids = {int(ev["doc_id"]) for ev in evidence}
        for ev in evidence:
            doc_id = int(ev["doc_id"])
            if doc_id not in corpus:
                continue
            sentences = corpus[doc_id]["abstract"]
            label_idx = entail_idx if ev["label"] == "SUPPORT" else contra_idx
            evidence_sent_idx = set(ev["sentences"])
            for si in ev["sentences"]:
                if 0 <= si < len(sentences):
                    examples.append((sentences[si], claim_text, label_idx))
            # neutral: other sentences in the same (relevant!) doc that are NOT evidence
            other_idx = [i for i in range(len(sentences)) if i not in evidence_sent_idx]
            for si in rng.sample(other_idx, min(2, len(other_idx))):
                examples.append((sentences[si], claim_text, neutral_idx))

        # neutral from a BM25 hard-negative doc (topically close, not gold) -- covers NEI claims too
        q_tokens = bm25_tokenize(claim_text)
        scores = bm25.get_scores(q_tokens)
        top_ids = [doc_ids[i] for i in np.argsort(-scores)[:15]]
        hard_neg_docs = [d for d in top_ids if d not in gold_doc_ids][:3]
        for d in hard_neg_docs:
            sentences = corpus[d]["abstract"]
            if not sentences:
                continue
            si = rng.randrange(len(sentences))
            examples.append((sentences[si], claim_text, neutral_idx))

    rng.shuffle(examples)
    return examples


def finetune_nli(model_name, examples, device):
    set_seed = random.seed
    set_seed(SEED)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.train()
    optimizer = AdamW(model.parameters(), lr=FT_LR)

    n = len(examples)
    for epoch in range(FT_EPOCHS):
        total_loss = 0.0
        random.shuffle(examples)
        for i in range(0, n, FT_BATCH_SIZE):
            batch = examples[i:i + FT_BATCH_SIZE]
            premises = [b[0] for b in batch]
            hyps = [b[1] for b in batch]
            labels = torch.tensor([b[2] for b in batch], device=device)
            enc = tokenizer(premises, hyps, padding=True, truncation=True, max_length=256,
                             return_tensors="pt").to(device)
            optimizer.zero_grad()
            logits = model(**enc).logits
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        print(f"  epoch {epoch+1}/{FT_EPOCHS}: avg_loss={total_loss/n:.4f}")

    model.eval()
    return model, tokenizer


def main():
    t_start = time.time()
    corpus = load_corpus()
    val_claims = load_claims("val")
    eval_claims = load_claims("eval")

    with open(RESULTS_JSON) as f:
        rj = json.load(f)
    caches = load_all_caches()
    retriever_name, val_run, eval_run = pick_best_retriever(rj, caches)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # zero-shot base model just to read off this checkpoint's label index mapping
    base_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
    id2label = {int(k): v.lower() for k, v in base_model.config.id2label.items()}
    entail_idx = [i for i, l in id2label.items() if "entail" in l][0]
    contra_idx = [i for i, l in id2label.items() if "contra" in l][0]
    neutral_idx = 3 - entail_idx - contra_idx
    del base_model

    with open(os.path.join(CODE_DIR, "task1_bm25_params.json")) as f:
        bm25_params = json.load(f)
    doc_ids = list(corpus.keys())
    tokenized_corpus = [bm25_tokenize(corpus[d]["text"]) for d in doc_ids]
    bm25 = BM25Okapi(tokenized_corpus, k1=bm25_params["k1"], b=bm25_params["b"])

    print("\nBuilding NLI fine-tuning examples from train_claims.jsonl sentence-level evidence...")
    ft_examples = build_nli_finetune_examples(corpus, bm25, doc_ids, entail_idx, contra_idx, neutral_idx)
    print(f"NLI fine-tune examples: {len(ft_examples)}")

    print("Fine-tuning NLI classifier...")
    ft_model, ft_tokenizer = finetune_nli(NLI_MODEL, ft_examples, device)
    scorer = NLIScorer(NLI_MODEL, device, model=ft_model, tokenizer=ft_tokenizer)

    # tune confidence threshold on val F1
    best_thr, best_f1, best_pred = None, -1, None
    # pre-score once at a low threshold sweep: we just rerun predict_claims per threshold (small val set, fine)
    for thr in [0.5, 0.6, 0.7, 0.8, 0.9]:
        pred_val = predict_claims(scorer, corpus, val_claims, val_run, thr)
        p, r, f1 = f1_against_gold(pred_val, val_claims)
        print(f"threshold={thr}: precision={p:.4f} recall={r:.4f} f1={f1:.4f}")
        if f1 > best_f1:
            best_f1, best_thr, best_pred = f1, thr, pred_val

    print(f"\nBest threshold={best_thr} val_f1={best_f1:.4f}")

    pred_eval = predict_claims(scorer, corpus, eval_claims, eval_run, best_thr)
    write_verification_csv(os.path.join(PRED_DIR, "t5_verification.csv"), pred_eval)
    write_verification_csv(os.path.join(PRED_DIR, "t5_val_verification.csv"), best_pred)

    # ---------------- error analysis on val claims ----------------
    error_rows = []
    for c in val_claims:
        gold_pairs = set(c.get("gold", {}).items())
        pred_pairs = set(best_pred.get(c["id"], []))
        if gold_pairs != pred_pairs:
            cat = categorize_error(c, best_pred.get(c["id"], []), val_run.get(c["id"], [])[:TOP_N_CANDIDATES])
            error_rows.append((c["id"], cat))

    err_path = os.path.join(PRED_DIR, "t5_val_errors.csv")
    with open(err_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "category"])
        for cid, cat in error_rows:
            w.writerow([cid, cat])

    from collections import Counter
    cat_counts = Counter(cat for _, cat in error_rows)
    print(f"\n{len(error_rows)} validation claims with verification errors out of {len(val_claims)}")
    print("Error category counts:", dict(cat_counts))
    retrieval_miss_frac = cat_counts.get("retrieval_miss", 0) / len(error_rows) if error_rows else 0.0
    print(f"retrieval_miss fraction: {retrieval_miss_frac:.4f}")

    rj["task5"]["retriever_used"] = retriever_name
    rj["task5"]["nli_model"] = NLI_MODEL
    rj["task5"]["zero_shot_or_finetuned"] = "fine-tuned"
    rj["task5"]["val_f1"] = best_f1
    with open(RESULTS_JSON, "w") as f:
        json.dump(rj, f, indent=2)

    meta = {
        "retriever_used": retriever_name, "threshold": best_thr, "val_f1": best_f1,
        "n_val_errors": len(error_rows), "error_category_counts": dict(cat_counts),
        "retrieval_miss_fraction": retrieval_miss_frac,
    }
    with open(os.path.join(CODE_DIR, "task5_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nDone in {time.time()-t_start:.1f}s. Wrote t5_verification.csv, t5_val_verification.csv, t5_val_errors.csv")


if __name__ == "__main__":
    main()
