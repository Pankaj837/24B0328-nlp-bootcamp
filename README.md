# Scientific claim retrieval and verification (SciFact)

My submission for the NLP bootcamp of Inter-IIT Tech Meet 15.0. For each scientific claim, the system finds
the supporting or refuting abstracts among 5,183 papers, then decides whether the evidence supports the claim,
contradicts it, or is not enough. Only encoder models of at most 400M parameters were allowed, with no
generative LLMs.

## Results (validation claims)

| Task | Method | Score |
|---|---|---|
| 1 | BM25, k1 and b grid-searched (best k1 = 0.9, the smallest value tried) | nDCG@10 0.842 |
| 2 | Dense retrieval: general bi-encoder / scientific bi-encoder | 0.830 / 0.693 |
| 3 | Hybrid BM25 + dense fusion, then cross-encoder reranking of the top 10 (10 was the smallest depth tried) | 0.872, then 0.882 |
| 4 | Bi-encoder fine-tuned on the training claims: 1 random / 5 hard negatives per example | 0.859 / 0.882 |
| 5 | Fine-tuned NLI model for claim verification | F1 0.569 |

The retrieval scores are averages over the 106 validation claims that have evidence (the other 56 have none). The BM25
settings, the fusion weight, the reranking depth and the verification threshold were chosen on these same claims, so the
scores are optimistic. With so few claims the differences are small against the noise: in a paired bootstrap the 95%
intervals of hard minus random negatives (+0.023, from −0.007 to +0.054), hybrid minus BM25 (+0.030, from −0.005 to +0.070)
and reranking minus hybrid (+0.010, from −0.025 to +0.045) all include zero. The last two retrieval systems (both 0.882)
are tied.

## Held-out check (done after the submission)

The bootcamp data has no answers for the 300 evaluation claims, but they turned out to be exactly the public SciFact dev
claims, whose labels are published (the 162 validation claims come from SciFact's train split). Scoring the committed
evaluation runs against those labels (`code/heldout_check.py`, results in `code/heldout_check.json`) gives a score that no
setting was chosen on:

| System | Validation (106 claims) | Evaluation (188 claims with evidence) | Evaluation, gold abstract not in training (94) |
|---|---|---|---|
| BM25 | 0.842 | 0.812 | 0.814 |
| General bi-encoder | 0.830 | 0.800 | 0.780 |
| Scientific bi-encoder | 0.693 | 0.575 | 0.557 |
| Hybrid | 0.872 | 0.870 | 0.845 |
| Hybrid + rerank | 0.882 | 0.871 | 0.847 |
| Fine-tuned, random negatives | 0.859 | 0.811 | 0.772 |
| Fine-tuned, hard negatives | 0.882 | 0.853 | 0.796 |

- Hybrid fusion and hard negatives hold up: on the evaluation claims hybrid beats BM25 by +0.059 (95% interval +0.028 to
  +0.090) and hard beats random negatives by +0.042 (+0.018 to +0.066).
- Reranking adds nothing measurable (+0.001, −0.025 to +0.026).
- The fine-tuned retriever that Task 5 chose (best on validation) is 0.018 behind the reranked hybrid on the evaluation
  claims (interval −0.055 to +0.017). Part of its validation score came from abstracts it had been trained on: SciFact has
  pairs of a claim and its negation that cite the same abstract, and 61 of the 106 validation claims share a gold abstract
  with a training claim. On claims whose gold abstract it never saw, it scores 0.796 on evaluation against 0.845 for the
  untrained hybrid. Choosing the retriever on those claims would have picked the hybrid.
- Verification on the evaluation claims: F1 0.538 (precision 0.556, recall 0.522), against 0.569 on validation.

`report.md` discusses where each method wins or fails. `results.json` holds the scores above, plus index time,
query latency and memory (`memory_mb` is the peak GPU memory torch allocated while indexing, not the memory of the
process); the chosen settings and the error counts are in `code/task1_bm25_params.json` and
`code/task*_meta.json`.

## Layout

```
code/          one script per task, plus shared data, metric and TREC helpers in code/common/
predictions/   TREC run files for every retrieval system and the verification outputs
tests/         metric checks by hand, and checks that the saved runs, caches and results agree (`pytest`)
results.json   the main metrics
report.md      written answers
```

`code/README.md` lists the exact package versions and the command for each task. The data is not
included: it came with the bootcamp (`corpus.jsonl` and `train/val/eval_claims.jsonl`, the bootcamp's own split of
SciFact, with evidence as a list of `{doc_id, sentences, label}`). Put those files in `data/`. The official SciFact
release uses other file names and evidence format, so it does not work here as it is; its labels are used only by
`code/heldout_check.py` (see above).
