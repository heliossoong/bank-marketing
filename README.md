# Bank marketing under a $24,000 budget

A bank can call at most 1,200 of 8,000 prospects about a term deposit. Should a better ranking model change who gets a call?

**The search selected a new ranker and kept the original contact policy.** In five-fold nested cross-validation, the new search improved mean ROC AUC by 0.00121. The best inner gain in estimated profit was $152.40 per 8,000, below the $240 required to replace the targeting model. The two versions made identical contact decisions on all 26,246 out-of-fold observations.

| Mean | V1 | R2 |
| --- | ---: | ---: |
| AUC | 0.80276 | 0.80397 |
| Net/8k | $20,074.71 | $20,074.71 |

Net profit is an estimate per 8,000 prospects from the labeled course data. The campaign counter includes the latest call, so a bank would need to rebuild it as of list selection before using this model. [Read the leakage audit](methods.md#what-was-known-before-the-call).

## Reproduce the decision

Run from the repository root with Python 3.11 or newer. The replay uses the standard library to check model choices and final recipe IDs, compare 32 contact rules and recalculate fold profits. It needs no customer records or model files.

```sh
python3 replay.py
```

[Replay code](replay.py) · [Feature and policy code](pipeline.py) · [Search results](results/inner.csv) · [Contact rules](results/policies.csv) · [Outer folds](results/outer.csv)

## Where the budget stops paying off

Each call costs $20. A subscription adds $80, so a call breaks even at a calibrated probability of 25%. I compared 31 contact rates in half-point steps from 0% to 15% with a rule that calls only above break-even, subject to the same cap.

Inner validation selected 14.5% for four outer folds and 15% for one. Moving from 14.5% to 15% adds 26 calls in each validation fold. Those calls need seven subscriptions to cover their $520 cost.

![Moving to the full cap gained $40, $40 and $120 in folds 1–3 and lost $200 and $120 in folds 4–5.](figures/marginal.png)

The extra calls paid off in three folds. Across all five, moving from a fixed 14.5% to a fixed 15% reduced estimated profit by **$36.58 per 8,000** on average. This comparison uses held-out labels to explain the trade-off. It played no part in policy selection.

## Why the models differ

Ranking rewards ordering across all positive–negative pairs. Targeting depends on who crosses the contact cutoff. Across 89 matched comparisons, the four extra features raised AUC in 50 cases. In 27 of those, estimated profit per 8,000 also rose on an equal-fold basis. Three of the 27 had no change in total unscaled profit. Unequal fold sizes gave them gains of about $0.003 to $0.011 per 8,000.

The final ranking blend gave 75% weight to a three-seed CatBoost average and 25% to native-categorical LightGBM. Targeting retained an equal CatBoost and XGBoost blend with a 15% contact rate. For this final targeting model, 15% beat 14.5% by $317.01 per 8,000 during selection on all labeled data. That comparison uses different training splits and has no independent validation score.

[Feature comparisons, nested selection and tests](methods.md) · [Selected parameters](results/selected.json)

This individual project was part of MDS5020 Data Mining. AI assistance supported implementation, experiment review and preparation of this public replay. The original training runs are summarized here. The repository omits customer data, row-level predictions and fitted models.
