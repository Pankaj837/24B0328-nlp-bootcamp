# Report

All analysis below is on the **validation** claims (106 of the 162 have evidence; the retrieval scores average over
those). A check on the evaluation claims, made after the submission, is in the README's "Held-out check"; where it
changes an answer below, that is said. The overall scores are also recorded in
`results.json` or `code/task*_meta.json`. The Q1 per-claim scores come from the validation run
files, the RRF score in Q2 (0.8559) appeared only in the run's console output, and the Q4
abstention counts are counted from the files in `predictions/`.

## Q1. BM25 vs t2_general: two wins each way, and why

**BM25 wins:** claim 1156 ("The DESMOND program caused substantial weight loss...", BM25
nDCG@10=1.0 vs general=0.0) and claim 61 ("ART substantially reduces infectiveness of
HIV-positive people.", BM25=0.5 vs general=0.0). Both hinge on rare, specific
tokens/acronyms (DESMOND, ART/HIV) that exact lexical match finds directly but dense
embeddings dilute among generic semantic neighbors.

**t2_general wins:** claim 1246 ("one-child policy ... hospitable environment for female
infants.", BM25=0.0 vs general=1.0) and claim 55 (AMPK/inflammation-fibrosis, BM25=0.289 vs
general=1.0). The words are not the problem: claim 55 shares "AMPK", "activation", "fibrosis" and "lungs" with its gold
abstract, and claim 1246 shares "one-child policy". BM25 loses because other papers use the same words more often. For
claim 55 its top 4 are other AMPK papers (JAK1, Nrf2, fatty liver, metformin), and the gold abstract, a metformin and lung
fibrosis study, is 10th. For claim 1246 its top 4 are about infant and maternal health in general, and the gold abstract,
perinatal mortality in rural China, is 11th. The dense model matches what the claim is about (AMPK against fibrosis; a
policy's effect on infants) rather than how often its words occur.

(`val_bm25.trec`, `val_general.trec` included in `predictions/`.)

## Q2. Largest Task 3 gain and its latency cost

The **hybrid fusion** step gave the larger gain: val nDCG@10 rose from BM25's 0.8419 to 0.8718
(+0.0299), using weighted interpolation (alpha=0.3, minmax-normalized), which beat reciprocal
rank fusion (0.8718 vs 0.8559). Combining the two score lists is cheap, but compared with BM25
alone, fusion also needs the dense model's query encoding and search, about 27ms/query for the
general model (Task 2's `query_latency_ms`); the combination step itself was not timed.
These are validation scores, and the gains are small for 106 claims: the paired bootstrap 95% interval of hybrid minus BM25
is −0.005 to +0.070. On the evaluation claims the fusion gain is clear (+0.059, interval +0.028 to +0.090).
**Reranking** added a smaller further gain on validation (0.8718 → 0.8818, +0.0100; interval −0.025 to +0.045) and
nothing measurable on the evaluation claims (+0.001), at a higher cost:
156ms/query for the cross-encoder over the top-10. That figure is probably too high: k=10 was
the first setting timed, right after the cross-encoder was loaded and with no untimed warm-up
call, so the first queries include start-up cost. The steady-state cost was not measured.

## Q3. Did hard negatives help? Overfitting?

They helped in this comparison, but the comparison changes two things at once. Training with
hard negatives mined with our Task 1 BM25 system (the top 5 non-gold docs in its top 30; the
Task 2 dense candidates queued behind them are only reached if 26+ of those 30 are gold)
reached val nDCG@10=0.8820 versus 0.8589 for random negatives (+0.023), but each hard-negative
training example carries 5 explicit negatives (`N_HARD_NEG`) while each random-negative
example carries 1 (both runs also use the other examples in the batch as negatives). Part of
the gain may therefore come from the extra negatives rather than their hardness; a random run
with 5 negatives per example would separate the two, and we did not run one. A likely reason
hardness helps is that it forces the model to separate topically-similar-but-wrong abstracts,
which random sampling rarely surfaces. On validation the +0.023 is within noise (paired bootstrap 95% interval −0.007 to
+0.054); on the evaluation claims it holds (+0.042, +0.018 to +0.066).

On validation this model tied the reranked hybrid (0.8820 vs 0.8818), so Task 5 used it. That tie was flattered by
abstracts it had trained on. SciFact pairs a claim with its negation, citing the same abstract, and 61 of the 106
validation claims share a gold abstract with a training claim. The train-claim nDCG@10 of 0.9463 (0.064 above
validation) measures the same thing. Split by whether the gold abstract was seen in training:

| | gold seen | gold not seen |
|---|---|---|
| validation, fine-tuned (hard) | 0.889 | 0.873 |
| validation, hybrid | 0.825 | 0.935 |
| evaluation, fine-tuned (hard) | 0.910 | 0.796 |
| evaluation, hybrid | 0.895 | 0.845 |

On abstracts it never saw, the fine-tuned model is clearly worse than the untrained hybrid, so it memorised abstracts
more than it learnt the task. Choosing the retriever on those claims would have picked the hybrid or the reranked hybrid.
Fewer epochs, or a split that keeps claims citing the same abstract together, would show how much of the gain is real.

## Q4. Fraction of validation verification errors that are retrieval_miss

3 of 68 validation verification errors (4.4%) are tagged `retrieval_miss`: none of the
claim's gold docs is in the retriever's top 10. The other tags come from simple rules in
`categorize_error` (`code/task5_verify.py`), tried in this order, and are coarser than their
names: `needs_multiple_docs` (11) means the claim has 2+ gold docs and the predicted doc set
differs; `negation` (4) means a gold doc was predicted with the wrong label; `numerical` (19)
only means the claim text contains a digit and no earlier rule matched, not that a number
caused the error; `entity_mismatch` (18) means the claim has no digit and docs were predicted,
but not exactly the gold ones (a wrong or an extra doc); `other` (13) is the rest. Counted from
`predictions/t5_val_errors.csv` and `predictions/t5_val_verification.csv`, 23 of the 68 errors
are claims with gold evidence for which no doc passed the confidence checks, so nothing was
predicted: 7 of the 19 `numerical`, 12 of the 13 `other`, 2 `needs_multiple_docs` and 2
`retrieval_miss`. False positives on claims with no gold evidence also land in `numerical` or
`other`. So the large majority of errors happen downstream of retrieval, in the verification
step, which suggests that our retriever (fine-tuned hard-negative bi-encoder, val
nDCG@10=0.8820) is not the bottleneck; claim verification is. Its top 10 holds 118 of the 124 gold (claim, abstract)
pairs.

## Q5. Single next change

I'd augment NLI fine-tuning with synthetic contrastive examples that swap numbers and named
entities in gold evidence sentences to create "same topic, wrong number/entity" hard
negatives. The error tags cannot show how often a wrong number or entity is really the cause:
`numerical` and `entity_mismatch` (19+18 of the 68 errors) only record that the claim has a
digit, or that the predicted docs differ from the gold ones (Q4). So this change rests on a
guess that should be checked by reading those errors, not on the counts. If the guess holds,
targeted contrastive fine-tuning attacks that failure mode directly, unlike general-purpose NLI
data, where such perturbations are rare. The counts point more clearly at abstention: 23 of
the 68 errors are claims with gold evidence where nothing was predicted, so the neutral margin
(0.15, not tuned; the threshold was) is the other change worth trying.
