"""Metrics against hand calculations, and consistency of the committed runs, caches and results. Needs no data, GPU or models."""
import csv
import json
import math
import os
import sys
from unittest.mock import MagicMock

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, "code")
PRED = os.path.join(ROOT, "predictions")
sys.path.insert(0, CODE)

from common.metrics import evaluate_run, mrr, ndcg_at_k, recall_at_k  # noqa: E402
from common.trec_io import pad_to_100, write_trec  # noqa: E402


@pytest.fixture()
def task5(monkeypatch):
    """task5_verify without torch and transformers, which only the model code needs."""
    for name in ("torch", "torch.nn", "torch.nn.functional", "torch.optim", "transformers", "rank_bm25"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.delitem(sys.modules, "task5_verify", raising=False)
    import task5_verify
    yield task5_verify
    sys.modules.pop("task5_verify", None)


def _json(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return json.load(f)


def _trec(name):
    run = {}
    with open(os.path.join(PRED, name), encoding="utf-8") as f:
        for line in f:
            cid, q0, doc, rank, score, _ = line.split()
            assert q0 == "Q0"
            run.setdefault(int(cid), []).append((int(doc), int(rank), float(score)))
    return run


# ---------------------------------------------------------------- metrics
def test_ndcg_by_hand():
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k([1, 9, 2], {1, 2}) == pytest.approx((1 + 1 / math.log2(4)) / ideal)
    assert ndcg_at_k([1, 2, 9], {1, 2}) == pytest.approx(1.0)
    assert ndcg_at_k([9] * 10 + [1], {1}) == 0.0           # rank 11 does not count
    assert ndcg_at_k([1], set()) is None


def test_recall_and_mrr_by_hand():
    assert recall_at_k([5, 1, 6], {1, 2}) == 0.5
    assert mrr([5, 1, 6], {1, 2}) == 0.5
    assert mrr([5, 6], {1}) == 0.0


def test_claims_without_evidence_are_left_out_and_missing_claims_score_zero():
    claims = [{"id": 1, "gold": {7: "SUPPORT"}}, {"id": 2, "gold": {}}, {"id": 3, "gold": {8: "SUPPORT"}}]
    ndcg, recall, rr, per_claim = evaluate_run({1: [7]}, claims)
    assert (ndcg, recall, rr) == (0.5, 0.5, 0.5) and per_claim == {1: 1.0, 3: 0.0}


# ---------------------------------------------------------------- run files
def test_written_runs_keep_the_order_and_refuse_bad_input(tmp_path):
    path = str(tmp_path / "out" / "x.trec")
    docs = [(d, 0.0) for d in range(120)]
    write_trec(path, "x", {3: docs})
    rows = [line.split() for line in open(path, encoding="utf-8")]
    assert [int(r[2]) for r in rows] == list(range(100))
    scores = [float(r[4]) for r in rows]
    assert all(a > b for a, b in zip(scores, scores[1:]))
    with pytest.raises(ValueError, match="duplicate"):
        write_trec(path, "x", {3: [(1, 0.0)] * 100})
    with pytest.raises(ValueError, match="need 100"):
        write_trec(path, "x", {3: docs[:99]})


def test_padding_fills_up_without_repeats():
    out = [d for d, _ in pad_to_100([(5, 1.0)], list(range(200)), fallback_fill=[7, 5, 6])]
    assert len(out) == len(set(out)) == 100 and out[:3] == [5, 7, 6]


@pytest.mark.parametrize("name", sorted(f for f in os.listdir(PRED) if f.endswith(".trec")))
def test_every_committed_run_is_well_formed(name):
    run = _trec(name)
    assert len(run) == (162 if name.startswith("val_") else 300)
    for rows in run.values():
        assert [r for _, r, _ in rows] == list(range(1, 101))
        assert len({d for d, _, _ in rows}) == 100
        assert all(a[2] >= b[2] for a, b in zip(rows, rows[1:]))


@pytest.mark.parametrize("name,task,keys", [
    ("val_bm25.trec", 1, ["val"]), ("t1_bm25.trec", 1, ["eval"]),
    ("val_general.trec", 2, ["general", "val"]), ("t2_general.trec", 2, ["general", "eval"]),
    ("t2_scientific.trec", 2, ["scientific", "eval"]), ("t3_hybrid.trec", 3, ["hybrid", "eval"]),
    ("t3_rerank.trec", 3, ["rerank", "eval"]), ("t4_random.trec", 4, ["random", "eval"]), ("t4_hard.trec", 4, ["hard", "eval"])])
def test_committed_runs_match_the_cached_rankings(task5, name, task, keys):
    cached = _json("code", f"task{task}_cache.json")
    for key in keys:
        cached = cached[key]
    assert {cid: [d for d, _, _ in rows] for cid, rows in _trec(name).items()} == task5.ranked_ids(cached)


# ---------------------------------------------------------------- task 5
def test_the_best_retriever_is_the_one_reported(task5):
    results = _json("results.json")
    name, val_run, eval_run = task5.pick_best_retriever(results, task5.load_all_caches())
    assert name == results["task5"]["retriever_used"] == "ft_hard"
    assert len(val_run) == 162 and len(eval_run) == 300


def test_a_dense_winner_gives_document_ids_not_pairs(task5):
    results = _json("results.json")
    results["task2"]["val_ndcg10_general"] = 0.99
    name, val_run, _ = task5.pick_best_retriever(results, task5.load_all_caches())
    assert name == "general"
    assert all(isinstance(d, int) for docs in val_run.values() for d in docs)


def test_f1_by_hand(task5):
    claims = [{"id": 1, "gold": {10: "SUPPORT", 11: "CONTRADICT"}}, {"id": 2, "gold": {}}]
    p, r, f1 = task5.f1_against_gold({1: [(10, "SUPPORT"), (11, "SUPPORT")], 2: [(12, "SUPPORT")]}, claims)
    assert p == pytest.approx(1 / 3) and r == 0.5 and f1 == pytest.approx(0.4)


def test_verification_files_are_valid_and_match_the_summary():
    runs = {"t5_verification.csv": ("t4_hard.trec", "eval"), "t5_val_verification.csv": (None, "val")}
    for name, (trec, split) in runs.items():
        ranked = {int(c): d for c, d in _json("code", "task4_cache.json")["hard"][split].items()}
        with open(os.path.join(PRED, name), encoding="utf-8", newline="") as f:
            rows = [(int(r["claim_id"]), int(r["doc_id"]), r["label"]) for r in csv.DictReader(f)]
        assert len({r[:2] for r in rows}) == len(rows) and {r[2] for r in rows} <= {"SUPPORT", "CONTRADICT"}
        for cid, doc, _ in rows:
            assert doc in ranked[cid][:10]                  # only the top 10 retrieved papers are judged
            assert sum(r[0] == cid for r in rows) <= 3
    meta = _json("code", "task5_meta.json")
    with open(os.path.join(PRED, "t5_val_errors.csv"), encoding="utf-8", newline="") as f:
        cats = [r["category"] for r in csv.DictReader(f)]
    assert {c: cats.count(c) for c in set(cats)} == meta["error_category_counts"] and len(cats) == meta["n_val_errors"]


def test_the_report_counts_the_abstentions_right():
    with open(os.path.join(PRED, "t5_val_verification.csv"), encoding="utf-8", newline="") as f:
        predicted = {int(r["claim_id"]) for r in csv.DictReader(f)}
    with open(os.path.join(PRED, "t5_val_errors.csv"), encoding="utf-8", newline="") as f:
        errors = [(int(r["claim_id"]), r["category"]) for r in csv.DictReader(f)]
    total = {c: sum(cat == c for _, cat in errors) for _, c in errors}
    none = {c: sum(cat == c and cid not in predicted for cid, cat in errors) for c in total}
    text = " ".join(open(os.path.join(ROOT, "report.md"), encoding="utf-8").read().split())
    assert f"{sum(none.values())} of the {len(errors)} errors" in text
    for cat in ("numerical", "other"):
        assert f"{none[cat]} of the {total[cat]} `{cat}`" in text
    for cat in ("needs_multiple_docs", "retrieval_miss"):
        assert f"{none[cat]} `{cat}`" in text


def test_the_readme_shows_the_saved_scores():
    r = _json("results.json")
    text = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    for value in (r["task1"]["val_ndcg10"], r["task2"]["val_ndcg10_general"], r["task2"]["val_ndcg10_scientific"],
                  r["task3"]["val_ndcg10_hybrid"], r["task3"]["val_ndcg10_rerank"], r["task4"]["val_ndcg10_random_negatives"],
                  r["task4"]["val_ndcg10_hard_negatives"], r["task5"]["val_f1"]):
        assert f"{value:.3f}" in text
