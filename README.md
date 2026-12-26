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
| 3 | Hybrid BM25 + dense fusion, then cross-encoder reranking of the top 10 | 0.872, then 0.882 |
| 4 | Bi-encoder fine-tuned on the training claims: 1 random / 5 hard negatives per example | 0.859 / 0.882 |
| 5 | Fine-tuned NLI model for claim verification | F1 0.569 |

The BM25 settings, the fusion weight, the reranking depth and the verification threshold were chosen on these same 162
validation claims, so the scores are slightly optimistic. The last two retrieval systems (both 0.882) are tied. The
predictions for the 300 evaluation claims are included but not scored, because the bootcamp data has no answers for them.

`report.md` discusses where each method wins or fails. `results.json` holds the scores above, plus index time,
query latency and memory; the chosen settings and the error counts are in `code/task1_bm25_params.json` and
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
release uses other file names, splits and evidence format, so it does not work here as it is.
