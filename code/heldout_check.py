"""Held-out check, done after the submission: scores the committed runs against the public SciFact labels.

The bootcamp's 300 evaluation claims are exactly the official SciFact dev claims, and its 162 validation claims come
from the official train split. The official labels therefore give (a) a score on the evaluation claims, which no
setting was chosen on, and (b) which validation claims share a gold abstract with a training claim (SciFact has
claim/negation pairs that cite the same abstract), so the fine-tuned retriever may have seen their answers.

Usage: python code/heldout_check.py PATH/TO/scifact/data   (the folder with claims_train.jsonl and claims_dev.jsonl
from the official release, https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz)
Writes code/heldout_check.json. Nothing here changes any choice made for the submission.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common.metrics import evaluate_run  # noqa: E402

CODE = os.path.dirname(os.path.abspath(__file__))
SYSTEMS = {"bm25": ("task1_cache", None), "general": ("task2_cache", "general"), "scientific": ("task2_cache", "scientific"),
           "hybrid": ("task3_cache", "hybrid"), "rerank": ("task3_cache", "rerank"),
           "ft_random": ("task4_cache", "random"), "ft_hard": ("task4_cache", "hard")}


def official_claims(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = {"id": r["id"], "gold": {int(d): ev[0]["label"] for d, ev in r["evidence"].items()}}
    return out


def ranked(run):
    return {int(c): [int(x[0] if isinstance(x, list) else x) for x in docs] for c, docs in run.items()}


def paired_bootstrap(a, b, n=10000, seed=0):
    """Mean of a - b over the same claims, with a 95% percentile interval."""
    d = [a[k] - b[k] for k in sorted(a)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return [sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n) - 1]]


def verification_f1(pred_csv, claims):
    import csv
    pred = {}
    with open(pred_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pred.setdefault(int(row["claim_id"]), set()).add((int(row["doc_id"]), row["label"]))
    tp = fp = fn = 0
    for c in claims.values():
        g, p = set(c["gold"].items()), pred.get(c["id"], set())
        tp, fp, fn = tp + len(g & p), fp + len(p - g), fn + len(g - p)
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec)}


def main(data_dir):
    train, dev = official_claims(os.path.join(data_dir, "claims_train.jsonl")), official_claims(os.path.join(data_dir, "claims_dev.jsonl"))
    caches = {f: json.load(open(os.path.join(CODE, f + ".json"), encoding="utf-8")) for f in {v[0] for v in SYSTEMS.values()}}
    runs = {n: (caches[f] if k is None else caches[f][k]) for n, (f, k) in SYSTEMS.items()}
    val_ids = {int(c) for c in runs["bm25"]["val"]}
    eval_ids = {int(c) for c in runs["bm25"]["eval"]}
    assert val_ids <= set(train) and eval_ids == set(dev), "not the split this script was written for"
    val = {i: train[i] for i in val_ids}
    seen = {d for i in train if i not in val_ids for d in train[i]["gold"]}      # gold abstracts of the training claims
    out = {"note": "after the submission; no setting was chosen on these numbers", "systems": {}, "differences": {}}
    per = {}
    for name, run in runs.items():
        out["systems"][name] = {}
        for split, claims, key in (("val", val, "val"), ("eval", dev, "eval")):
            ndcg, _, _, per_claim = evaluate_run(ranked(run[key]), list(claims.values()))
            per[(name, split)] = per_claim
            s = [v for c, v in per_claim.items() if set(claims[c]["gold"]) & seen]
            u = [v for c, v in per_claim.items() if not set(claims[c]["gold"]) & seen]
            out["systems"][name][split] = {"ndcg10": ndcg, "claims": len(per_claim), "gold_seen_in_training": sum(s) / len(s),
                                           "n_seen": len(s), "gold_not_seen": sum(u) / len(u), "n_not_seen": len(u)}
    for a, b in (("ft_hard", "ft_random"), ("hybrid", "bm25"), ("rerank", "hybrid"), ("ft_hard", "rerank")):
        out["differences"][f"{a} - {b}"] = {s: paired_bootstrap(per[(a, s)], per[(b, s)]) for s in ("val", "eval")}
    out["verification_eval"] = verification_f1(os.path.join(os.path.dirname(CODE), "predictions", "t5_verification.csv"), dev)
    with open(os.path.join(CODE, "heldout_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    for name, v in out["systems"].items():
        print(f"{name:10s} val {v['val']['ndcg10']:.3f}  eval {v['eval']['ndcg10']:.3f}  eval, gold not seen {v['eval']['gold_not_seen']:.3f}")
    print("verification on eval: F1 {f1:.3f}".format(**out["verification_eval"]))


if __name__ == "__main__":
    main(sys.argv[1])
