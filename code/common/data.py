"""Loading SciFact corpus/claims shared by every task script."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "data")
PRED_DIR = os.path.join(ROOT, "predictions")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus():
    """Returns dict doc_id -> {"title": str, "abstract": [sent, ...], "text": joined str}"""
    docs = {}
    for d in read_jsonl(os.path.join(DATA_DIR, "corpus.jsonl")):
        doc_id = int(d["doc_id"])
        abstract = d.get("abstract", [])
        text = (d.get("title", "") + " " + " ".join(abstract)).strip()
        docs[doc_id] = {"title": d.get("title", ""), "abstract": abstract, "text": text}
    return docs


def load_claims(split):
    """split in {"train", "val", "eval"}. Returns list of dicts with normalized fields.

    train/val claims have "evidence": [{"doc_id": ..., "sentences": [...], "label": ...}] (doc_id an int here)
    eval claims only have id + claim text.
    """
    path = os.path.join(DATA_DIR, f"{split}_claims.jsonl")
    raw = read_jsonl(path)
    out = []
    for r in raw:
        item = {"id": int(r["id"]), "claim": r["claim"]}
        if "evidence" in r:
            gold = {}
            for ev in r["evidence"]:
                doc_id = int(ev["doc_id"])
                gold[doc_id] = ev["label"]
            item["gold"] = gold  # doc_id -> SUPPORT/CONTRADICT
        out.append(item)
    return out
