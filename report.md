# Report

All analysis below is on the **validation** claims. Numbers are also recorded in `results.json`.

## Q1. BM25 vs t2_general: two wins each way, and why

**BM25 wins:** claim 1156 ("The DESMOND program caused substantial weight loss...", BM25
nDCG@10=1.0 vs general=0.0) and claim 61 ("ART substantially reduces infectiveness of
HIV-positive people.", BM25=0.5 vs general=0.0). Both hinge on rare, specific
tokens/acronyms (DESMOND, ART/HIV) that exact lexical match finds directly but dense
embeddings dilute among generic semantic neighbors.

**t2_general wins:** claim 1246 ("one-child policy ... hospitable environment for female
infants.", BM25=0.0 vs general=1.0) and claim 55 (AMPK/inflammation-fibrosis, BM25=0.289 vs
general=1.0). Both are paraphrased far from the abstracts' wording, so embedding similarity
finds the abstract while lexical overlap is too sparse for BM25.

(`val_bm25.trec`, `val_general.trec` included in `predictions/`.)

## Q2. Largest Task 3 gain and its latency cost

The **hybrid fusion** step gave the larger gain: val nDCG@10 rose from BM25's 0.8419 to
0.8718 (+0.0299), essentially free in latency since it just combines scores already
computed by BM25 and the dense model (weighted interpolation, alpha=0.3, minmax-normalized,
beat reciprocal rank fusion 0.8718 vs 0.8559). **Reranking** added a smaller further gain
(0.8718 → 0.8818, +0.0100) but at a real cost: 156ms/query for the cross-encoder over the
top-10, versus near-zero added latency for fusion.

## Q3. Did hard negatives help? Overfitting?

Yes, clearly: hard negatives mined with our Task 1 BM25 system (the top 5 non-gold docs in
its top 30; the Task 2 dense candidates queued behind them are only reached if 26+ of those
30 are gold) reached val nDCG@10=0.8820
versus 0.8589 for random negatives (+0.023) — hard negatives force the model to separate
topically-similar-but-wrong abstracts, which random sampling rarely surfaces. This model is
now our single best retriever overall, edging out even the reranked hybrid (0.8818). We saw
mild overfitting: train-claim nDCG@10 reached 0.9463, 0.064 above val's 0.8820, detected by
directly comparing the two post-training. 3 epochs over 440 examples is enough to start
memorizing; fewer epochs or more training claims would likely narrow the gap.

## Q4. Fraction of validation verification errors that are retrieval_miss

3 of 68 validation verification errors (4.4%) are tagged `retrieval_miss`. The large
majority of errors happen downstream of retrieval — in the NLI classification step itself
(`numerical`: 19, `entity_mismatch`: 18, `other`: 13, `needs_multiple_docs`: 11,
`negation`: 4) — confirming that our best retriever (fine-tuned hard-negative bi-encoder,
val nDCG@10=0.8820) is not the bottleneck; claim verification is.

## Q5. Single next change

I'd augment NLI fine-tuning with synthetic contrastive examples that swap numbers and named
entities in gold evidence sentences to create "same topic, wrong number/entity" hard
negatives. `numerical` and `entity_mismatch` are the two largest error categories (19+18 =
54% of all 68 validation errors), meaning the model currently treats "same topic" as good
enough evidence for entailment/contradiction without checking that the specific number or
entity actually matches the claim. Targeted contrastive fine-tuning directly attacks that
exact failure mode instead of general-purpose NLI data, where such perturbations are rare.
