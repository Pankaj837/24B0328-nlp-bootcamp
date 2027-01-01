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


# ---------------------------------------------------------------- cut-offs and rules
def test_recall_and_mrr_stop_at_k():
    assert recall_at_k([9, 9, 1], {1}, k=2) == 0.0
    assert mrr([9, 9, 1], {1}, k=2) == 0.0
    assert ndcg_at_k([1] + [99] * 9, set(range(1, 21))) == pytest.approx(1 / sum(1 / math.log2(i + 1) for i in range(1, 11)))


def test_error_tags_follow_the_rules_in_order(task5):
    cat = task5.categorize_error
    claim = {"claim": "Drug X lowers blood pressure.", "gold": {1: "SUPPORT"}}
    assert cat(claim, [], [7, 8]) == "retrieval_miss"
    assert cat({"claim": "c", "gold": {1: "SUPPORT", 2: "SUPPORT"}}, [(1, "SUPPORT")], [1, 2]) == "needs_multiple_docs"
    assert cat(claim, [(1, "CONTRADICT")], [1]) == "negation"
    assert cat({"claim": "Dose of 5 mg works.", "gold": {1: "SUPPORT"}}, [], [1]) == "numerical"
    assert cat(claim, [(3, "SUPPORT")], [1, 3]) == "entity_mismatch"
    assert cat(claim, [], [1]) == "other"


class FakeScorer:
    """(entail, contra, neutral) per sentence from a table, so the verdict rules can be checked by hand."""
    def __init__(self, table):
        self.table = table

    def score_pairs(self, premises, hypotheses):
        import numpy as np
        rows = [self.table[p] for p in premises]
        return tuple(np.array([r[i] for r in rows]) for i in range(3))


def test_doc_verdict_needs_a_margin_over_neutral(task5, monkeypatch):
    import numpy as np
    monkeypatch.setattr(task5, "np", np)
    doc = lambda s: {"abstract": [s], "text": s}   # noqa: E731
    table = {"clear": (0.80, 0.05, 0.15), "close": (0.55, 0.05, 0.42), "against": (0.10, 0.70, 0.20)}
    s = FakeScorer(table)
    assert task5.doc_level_verdict(s, "claim", doc("clear")) == ("SUPPORT", pytest.approx(0.80))
    assert task5.doc_level_verdict(s, "claim", doc("close")) == (None, 0.0)       # 0.55 - 0.42 < 0.15
    assert task5.doc_level_verdict(s, "claim", doc("against"))[0] == "CONTRADICT"


def test_predictions_keep_the_three_most_confident_above_the_threshold(task5, monkeypatch):
    conf = {1: 0.9, 2: 0.5, 3: 0.8, 4: 0.7, 5: 0.95, 6: 0.65}
    monkeypatch.setattr(task5, "doc_level_verdict", lambda scorer, text, doc: ("SUPPORT", conf[doc["id"]]))
    corpus = {d: {"id": d} for d in conf}
    out = task5.predict_claims(None, corpus, [{"id": 7, "claim": "c"}], {7: [1, 2, 3, 4, 5, 6, 99]}, threshold=0.6)
    assert out[7] == [(5, "SUPPORT"), (1, "SUPPORT"), (3, "SUPPORT")]
    few = task5.predict_claims(None, corpus, [{"id": 7, "claim": "c"}], {7: [2, 6]}, threshold=0.6)
    assert few[7] == [(6, "SUPPORT")]


def test_the_most_relevant_sentences_come_first(task5):
    sents = ["nothing here at all", "aspirin reduces stroke risk", "aspirin is a drug", "weather report"]
    assert task5.claim_relevant_sentences("Aspirin reduces stroke risk", sents, top_n=2) == [sents[1], sents[2]]


@pytest.fixture()
def task3(monkeypatch):
    for name in ("torch", "rank_bm25", "sentence_transformers"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.delitem(sys.modules, "task3_hybrid_rerank", raising=False)
    import task3_hybrid_rerank
    yield task3_hybrid_rerank
    sys.modules.pop("task3_hybrid_rerank", None)


def test_fusion_by_hand(task3):
    import numpy as np
    bm, de = {1: np.array([3.0, 1.0, 2.0])}, {1: np.array([0.1, 0.9, 0.5])}
    np.testing.assert_allclose(task3.minmax(np.array([2.0, 4.0, 3.0])), [0.0, 1.0, 0.5])
    np.testing.assert_allclose(task3.minmax(np.array([5.0, 5.0])), [0.0, 0.0])
    # ranks: BM25 (1, 3, 2), dense (3, 1, 2)
    np.testing.assert_allclose(task3.rrf_fuse(bm, de, [10, 11, 12], k_rrf=60)[1],
                               [1 / 61 + 1 / 63, 1 / 63 + 1 / 61, 2 / 62])
    np.testing.assert_allclose(task3.weighted_fuse(bm, de, 0.3)[1], 0.3 * np.array([1.0, 0.0, 0.5]) + 0.7 * np.array([0.0, 1.0, 0.5]))


def test_hard_negatives_never_include_gold_and_keep_bm25_first(monkeypatch):
    for name in ("torch", "torch.utils", "torch.utils.data", "rank_bm25", "sentence_transformers"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.delitem(sys.modules, "task4_finetune", raising=False)
    import task4_finetune
    try:
        assert task4_finetune.hard_negative_pool([5, 1, 6, 7], [8, 6, 2, 9], {1, 2}) == [5, 6, 7, 8, 9]
    finally:
        sys.modules.pop("task4_finetune", None)


def test_the_readme_shows_the_heldout_check():
    h = _json("code", "heldout_check.json")
    text = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    for v in h["systems"].values():
        for key in (v["val"]["ndcg10"], v["eval"]["ndcg10"], v["eval"]["gold_not_seen"]):
            assert f"{key:.3f}" in text
    assert f"F1 {h['verification_eval']['f1']:.3f}" in text
    for name in ("ft_hard - ft_random", "hybrid - bm25", "rerank - hybrid"):
        assert f"{h['differences'][name]['val'][0]:+.3f}" in text
