# Scientific claim retrieval and verification (SciFact)

My submission for the NLP bootcamp of Inter-IIT Tech Meet 15.0. For each scientific claim, the system finds
the supporting or refuting abstracts among 5,183 papers, then decides whether the evidence supports the claim,
contradicts it, or is not enough. Only encoder models of at most 400M parameters were allowed, with no
generative LLMs.

## Results (validation claims)

| Task | Method | Score |
|---|---|---|
| 1 | BM25 with tuned k1 and b | nDCG@10 0.842 |
| 2 | Dense retrieval: general bi-encoder / scientific bi-encoder | 0.830 / 0.693 |
| 3 | Hybrid BM25 + dense fusion, then cross-encoder reranking of the top 10 | 0.872, then 0.882 |
| 4 | Bi-encoder fine-tuned on the training claims: random / hard negatives | 0.859 / 0.882 |
| 5 | Fine-tuned NLI model for claim verification | F1 0.569 |

`report.md` discusses where each method wins or fails, and `results.json` holds every number, including
index time, query latency and memory.

## Layout

```
code/          one script per task, plus shared data, metric and TREC helpers in code/common/
predictions/   TREC run files for every retrieval system and the verification outputs
results.json   all metrics
report.md      written answers
```

`code/README.md` lists the exact package versions and the command for each task. The SciFact data is not
included; download it from the official SciFact release into `data/`.
