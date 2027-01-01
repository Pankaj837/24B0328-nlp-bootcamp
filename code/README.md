# SciFact Retrieval & Verification — Reproduction Guide

All scripts assume they are run from the project root (the folder containing `data/`, `code/`,
`predictions/`). Task 1 only needs CPU/pure-Python deps; Tasks 2-5 need the GPU-enabled conda
environment.

## Environment setup

```bash
# Task 1 only (no GPU needed):
pip install rank_bm25 numpy tqdm

# Tasks 2-5 (GPU env). Version pins matter: a plain `pip install transformers
# sentence-transformers` pulls transformers 5.x, which calls a torch 2.6+-only API
# (`torch.accelerator`) and breaks on torch 2.5.x. These exact versions are verified
# mutually compatible:
conda create -n scifact python=3.11
conda run -n scifact pip install torch --index-url https://download.pytorch.org/whl/cu121
conda run -n scifact pip install "transformers==4.46.3" "sentence-transformers==3.3.1" \
    "huggingface_hub>=0.25,<0.26" "datasets<3.0" "accelerate>=0.26.0" \
    rank_bm25 scikit-learn pandas tqdm psutil numpy
```

## Reproduce each task

```bash
# Task 1 - BM25 baseline (grid-searches k1/b on val nDCG@10)
python code/task1_bm25.py

# Task 2 - Dense retrieval (general + scientific bi-encoders)
conda run -n scifact python code/task2_dense.py

# Task 3 - Hybrid fusion (RRF vs weighted interpolation) + cross-encoder rerank
conda run -n scifact python code/task3_hybrid_rerank.py

# Task 4 - Bi-encoder fine-tuning (random negatives, then hard negatives)
conda run -n scifact python code/task4_finetune.py

# Task 5 - NLI claim verification + rule-based error analysis
conda run -n scifact python code/task5_verify.py
```

After the submission: `python code/heldout_check.py PATH/TO/scifact/data` scores the committed runs against the public
SciFact labels (no GPU, models or bootcamp data needed; see the README's "Held-out check").

Run them in order — each later task reads cache files (`code/task*_cache.json`,
`code/task1_bm25_params.json`) written by the earlier ones.

## Outputs
- `predictions/*.trec`, `predictions/t5_*.csv` — required submission files.
- `results.json` (project root) — Tasks 2-5 fill in their own entries. `task1_bm25.py` writes its
  tuned k1/b and val scores to `code/task1_bm25_params.json` instead; the `task1` entry (and
  `report_q1`) in `results.json` is not written by any script, and Task 3 reads
  `task1.val_ndcg10` from it.
- `code/task*_meta.json` / `code/task*_cache.json` — intermediate artifacts (method choices,
  tuning sweeps, cached top-100 lists) consumed by downstream tasks; not required for grading.

## Reproducibility
`seed=42` is set in both `task4_finetune.py` (bi-encoder fine-tuning: `random`, `numpy`, `torch`,
`torch.cuda`) and `task5_verify.py` (NLI classifier fine-tuning) before each training run.
BM25/dense/hybrid/rerank stages are deterministic given fixed model weights (no training
randomness involved).

## Note on Task 5's NLI model
The zero-shot base checkpoint (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`) is miscalibrated
out of the box: it confidently labels unrelated claim/sentence pairs "contradiction" instead of
"neutral" (verified on two separate NLI checkpoints), which tanks verification precision.
`task5_verify.py` fixes this by fine-tuning the classifier on `train_claims.jsonl`'s
sentence-level evidence before using it (`results.json` records `zero_shot_or_finetuned:
"fine-tuned"`). This takes a few extra minutes over a pure zero-shot run but raised val F1 from
0.22 to 0.57 (`results.json` holds the fine-tuned 0.569; the zero-shot 0.22 is from an earlier
run and is not saved in the repo).

## Validation (internal)
`code/common/metrics.py` implements nDCG@10 / Recall@100 / MRR over `data/val_claims.jsonl` gold
evidence (doc-level), used by every task script to report `val_ndcg10` etc. and select the "best"
system at each stage, per the problem statement's selection rule.

## Format check
`check_format.py` came with the bootcamp's problem files and is not in this repo; with it in the repo root:
```bash
python check_format.py .
```
