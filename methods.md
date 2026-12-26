# From scores to a contact list

[Overview](README.md) · [Model pipelines](pipeline.py) · [Aggregate replay](replay.py)

## What was known before the call?

The decision point is the moment the bank builds its contact list. The labeled course data contain 19 predictors and a subscription label, with 3,122 positives among 26,246 observations. Call duration is absent. I checked the recorded pipeline against the following timing risks.

| Inputs | Decision-time assessment |
| --- | --- |
| Age, job, marital status, education, default, housing, loan | Use a customer snapshot taken before selection. The file has no field-level timestamps. |
| Contact channel, month, weekday | The recorded contact may differ from the plan. Use only a channel and date fixed before selection. |
| Current campaign count | Includes the last contact. Recompute from prior events or drop it and its log transform. |
| Previous contacts, days since contact, prior outcome | Require a completed previous campaign and an as-of history cutoff. |
| Employment, prices, confidence, interest rates | Use the most recent values published by the decision date. Release times and revisions are unavailable. |

**Split integrity.** A replay of the stratified row assignments checked 3,471 inner fit records and 210 calibration splits against them. Recorded fit and validation row IDs were disjoint. Imputation, scaling and category dictionaries were fitted on the training side. Calibration used predictions made inside that training partition.

**Customer overlap remains possible.** All 96 repeated profiles had conflicting labels. Of those, 71 appeared in multiple outer folds, covering 142 rows. A profile matches on all 19 features. The file has no stable customer ID, so a match cannot identify a repeat customer. All rows were retained.

The estimates describe shuffled observations. A deployment study would need customer-grouped and forward-in-time evaluation with timestamped inputs. Reusing the same dataset for R2 after inspecting V1 also limits independence. Subscription propensity alone cannot establish whether a call caused a subscription.

## What changed with four extra features?

The enhanced pipeline kept the original columns. It added a prior-contact flag, days since contact with sentinel 999 masked, and log(1 + count) for current and previous contacts. The literal category `unknown` stayed distinct from missing and unseen values.

Logistic regression used median imputation and scaling for numeric inputs. It shared one-hot encoding with XGBoost. Histogram boosting used ordinal codes marked as categorical. CatBoost handled categories directly. LightGBM tried both one-hot and native categorical inputs.

![Each diamond is a matched pair with higher inner AUC and profit. The other points show how the two objectives can diverge.](figures/features.png)

The 178 uncalibrated configurations form 89 matched pairs in the full-data inner search. Each pair shares model parameters, seed and encoding. Each variant chooses its own contact rule. Of the 50 AUC gains, 27 accompanied higher equal-fold profit per 8,000, 22 lower profit and one no change. Three of the 27 gains had zero change in the sum of unscaled fold profits. Fold sizes of 8,749, 8,749 and 8,748 account for their $0.003 to $0.011 gains after equal-fold scaling. Summing unscaled fold profits instead gives 24 pairs that improve both outcomes. These comparisons reuse folds and reflect both features and policy selection.

## How selection stayed inside each outer fold

1. Hold out one of five stratified outer folds. Split the remaining rows into three inner folds. Within that scope, compare each model on the same validation rows. Use the same contact rule across all three folds.
2. V1 searched 88 uncalibrated configurations across logistic regression, histogram gradient boosting, CatBoost, LightGBM and XGBoost. It shortlisted up to four for sigmoid and isotonic calibration with another three training-side folds. It compared blends of two different families at 25%, 50% and 75% weights.
3. R2 retained V1 singles and expanded to 178 uncalibrated configurations. It added native LightGBM categories, booster variants and three-seed averages of shortlisted models. It rebuilt the blends separately for each objective.
4. Compare every candidate with the V1 winner on that same training partition. Require a mean improvement of at least 0.0005 AUC for ranking or $240 per 8,000 for targeting, with gains in at least two of three inner folds for the relevant objective. If none qualifies, keep the V1 choice.
5. Evaluate the selected recipes once on the outer fold. Repeat selection on all labeled rows for the final recipes. The full-data search does not enter the five-fold average.

| Held-out fold | Eligible rankers | Eligible targeting models |
| --- | ---: | ---: |
| 1 | 0 | 0 |
| 2 | 10 | 0 |
| 3 | 9 | 0 |
| 4 | 1 | 0 |
| 5 | 0 | 0 |
| Full-data selection | 2 | 0 |

Passing the inner threshold did not guarantee an outer gain. In fold 4 the one qualifying ranker gained 0.000515 AUC in inner validation but lost 0.000536 on the outer fold. The largest inner profit improvement in any scope was $152.40 per 8,000.

## Check the numbers

For fold 1 the policy called 761 people. Of those, 349 subscribed and 412 did not. Net profit was 349 × $60 − 412 × $20 = $12,700. Dividing by **all 5,250 observations** and scaling to 8,000 gives $19,352.38.

| Fold | TP / FP | Net per 8,000 |
| --- | ---: | ---: |
| 1 | 349 / 412 | $19,352.38 |
| 2 | 363 / 398 | $21,063.06 |
| 3 | 356 / 405 | $20,209.56 |
| 4 | 346 / 415 | $18,990.28 |
| 5 | 367 / 420 | $20,758.24 |

Each fold casts an equal weight in the reported mean. Averaging unrounded per-8,000 estimates gives **$20,074.71** with a sample standard deviation of **$888.82** across folds. Pooling all clients before scaling would weight larger folds more. The spread describes variation across folds. Actual campaign revenue and performance on unseen customers remain unknown.

- [Outer counts](results/outer.csv) store twice the concordant pair count plus tied pairs for each ranker. Divide by twice the positive–negative pair count to recover fold AUC. The two targeting score vectors and actions matched row for row in the private validation records. Only counts appear here. `shared_rows` counts observations with a matching profile in another outer fold. The final two columns count positives at fixed 14.5% and 15% cutoffs.
- [Inner results](results/inner.csv) cover 1,183 R2 candidate evaluations across six searches plus two V1 reference rows per search. Each row records the model’s best policy across 32 rules. The three cash columns are scaled fold profits. `policy` is in basis points or `margin` for the break-even rule. The pair key identifies the raw counterpart. In recipes, `+` marks enhanced features, `x3` a seed average and `@` the first model's weight.
- [Contact rules](results/policies.csv) give the number of observations, calls and subscriptions among those called in each inner fold for the six selected targeting models. The replay checks every rule against the winner. In the full-data search, increasing the rate added 44 calls per fold and 10, 17 and 19 subscriptions respectively. This compares two rates for the same model. The $240 gate compares different models at their own best rates.
- Ties in contact scores favor the earlier input row. Policy ties favor smaller profit dispersion, fewer contacts and then a stable digest. Eligible model ties favor lower fold dispersion, fewer base models, fewer iterations, fewer calibrators and finally the stable identifier. Numerical comparisons for replacement use a tolerance of 10⁻¹².

## Code and verification

[Pipeline code](pipeline.py) consolidates the project's feature transforms, estimator constructors, split logic and policy search. [Selected recipes](results/selected.json) preserve final parameters, seeds and weights. Split seeds were 20261110, 20261111 and 20261114 for outer, inner and calibration folds. The private audit checked 610 V1 and 1,183 R2 candidate evaluations against training-side prediction caches, including all 32 policies for each. The public replay verifies aggregate arithmetic, model replacement decisions and final recipe IDs without fitting models. It rejects impossible class counts, AUC pair counts, and differences between nested contact cutoffs.

For optional [tests](test_project.py), use a clean Python 3.13 environment with the [direct dependencies](requirements.txt) and [transitive pins](requirements.lock) recorded on macOS arm64. From the repository root run `python -m pip install -r requirements.txt`, then `python -m unittest -v test_project`. These checks exercise synthetic inputs, fold membership, budget limits and the recorded model choices. They construct the selected estimators without training them.
