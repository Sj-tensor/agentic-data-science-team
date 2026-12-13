# Adult income (1994 census): who earns more than 50K USD?

## 1. Answer first

The task is to predict, from the answers on the 1994 census form and before income is known, whether a person earns more than 50K USD a year. The chosen model is `hgb_small`, a small histogram gradient-boosting model (learning rate 0.05, depth 4, 200 iterations). It was scored once on 9758 hold-out rows (`harness/results.json`).

- **Hold-out ROC AUC 0.9249** (95 % interval 0.9195 to 0.9308).
- The simple baseline, a raw logistic regression, gets 0.9052 (0.8987 to 0.9115).
- The majority-class baseline gets 0.5.
- **The gain over the simple baseline is small in absolute terms.** The AUC gain is 0.0197 (interval 0.0169 to 0.0226), and the interval excludes zero. Plain logistic regression already does well on this problem.
- At the threshold of 0.39, chosen on the training rows, F1 is 0.7178 (0.7027 to 0.7328). The baseline's F1 is 0.6486 (0.6317 to 0.6656).

## 2. Data

- There are 39032 training rows. The positive rate is 0.2394. The hold-out has 9758 rows and was not available to the team.
- Exact duplicates were removed before the split (52 rows, `artifacts/audit.json`). The training file hash did not change during the project.
- Two columns were excluded (`artifacts/audit.json`):
  - `fnlwgt` is a census sampling weight, not a fact the person reports. Its single-column AUC is 0.518.
  - `education-num` is a numeric copy of `education`.
- The leak scan flagged no column. The strongest single column is `relationship` (AUC 0.777), and it is a legitimate form answer.
- Blanks in `workclass`, `occupation` and `native-country` are kept as their own category and are not dropped.

## 3. Features and models

- The features are row-safe: each row's features depend on that row only (`artifacts/features.json`). Examples are an education rank from a fixed lookup, a married flag, capital gain/loss flags and logs, an age squared term, a full-time flag and a US flag. The 12 raw columns are also passed through.
- Four model settings were tried in total, all on the ledger: two logistic regressions (C=1 and C=0.1), a random forest (depth 12) and the boosted model. Selection used 5-fold stratified CV with one repeat and the one-standard-error rule (`harness/cv_results.json`).
- `hgb_small` was the only candidate within one standard error of the best. Its CV AUC is 0.9248 (SE 0.0024). `rf_depth12` is 0.9162 and `logit_c1` is 0.9138.

## 4. Results

| Metric | CV, hgb_small | Hold-out, hgb_small | Hold-out, raw logistic | Hold-out, majority |
|---|---|---|---|---|
| ROC AUC | 0.9248 | 0.9249 | 0.9052 | 0.5 |
| PR AUC | 0.8227 | 0.8208 | 0.7635 | 0.2394 |
| Log loss | 0.2848 | 0.2845 | 0.3201 | 0.5504 |
| Brier | 0.0901 | 0.0904 | 0.1029 | 0.1821 |
| Accuracy | 0.8708 | 0.8651 | 0.8471 | 0.7606 |
| Balanced accuracy | 0.7851 | 0.8142 | 0.7588 | 0.5 |
| Precision | 0.7946 | 0.7191 | 0.7209 | 0.0 |
| Recall | 0.6209 | 0.7166 | 0.5895 | 0.0 |
| F1 | 0.697 | 0.7178 | 0.6486 | 0.0 |

The CV column for the threshold-dependent metrics uses the default 0.5 cut-off. The hold-out column uses the 0.39 threshold. These columns are therefore not comparable for accuracy, balanced accuracy, precision, recall and F1. The threshold-free metrics (AUC, PR AUC, log loss, Brier) are comparable.

Hold-out confusion matrix: 6768 true negatives, 654 false positives, 662 false negatives, 1674 true positives.

![Hold-out against baselines](figures/final_holdout_vs_baselines.png)

## 5. Can you trust it?

- All 15 gates pass (0 warn, 0 fail) in `harness/gates.json`. The checks include:
  - unchanged training data;
  - row-safe features;
  - a reproducible score;
  - shuffled labels giving AUC 0.5052;
  - a train-minus-CV AUC gap of 0.0060;
  - all 4 settings on record.
- CV AUC 0.9248 and hold-out AUC 0.9249 agree. The CV value lies inside the hold-out interval.
- The skeptic's verdict is "go" (`artifacts/verdict.json`), with three minor issues:
  - CV used only one repeat of 5 folds, so the standard error is rough.
  - 4 near-duplicate rows could fall on both sides of a fold. The effect is probably negligible.
  - Per-slice AUCs were missing before the hold-out. They are reported below.

![Calibration](figures/final_calibration.png)

## 6. Where it fails

Slice results on the hold-out (`harness/results.json`):

| Slice | Rows | Positive rate | Recall | False positive rate | AUC |
|---|---|---|---|---|---|
| Female | 3262 | 0.1128 | 0.6304 | 0.0259 | 0.9474 |
| Male | 6496 | 0.303 | 0.7327 | 0.1279 | 0.9053 |
| White | 8326 | 0.2576 | 0.7189 | 0.0956 | 0.9204 |
| Black | 946 | 0.1036 | 0.6735 | 0.0354 | 0.9604 |
| Asian-Pac-Islander | 314 | 0.2357 | 0.7297 | 0.125 | 0.8996 |
| Amer-Indian-Eskimo | 92 | 0.1196 | 0.5455 | 0.0123 | 0.8687 |
| Other | 80 | 0.1 | not reported | not reported | not reported |

- Recall is lower for women (0.6304) than for men (0.7327). Men have a much higher false positive rate (0.1279 against 0.0259). Part of this follows the different base rates, 0.303 for men and 0.1128 for women.
- The Amer-Indian-Eskimo (92 rows) and Other (80 rows) groups are too small for firm conclusions.
- Permutation importance is highest for `marital-status` (AUC drop 0.0961), then `capital-gain` (0.0513), `age` (0.0375) and `education` (0.0325). These columns are linked to high income in this data. The analysis does not show they cause it.

![Slices](figures/final_slices.png)

## 7. Limits and next steps

- The data are from the 1994 US census. The split is random, so drift over time and new populations were not tested. The model should not be used on current data without re-checking.
- The 0.39 threshold was chosen to balance precision and recall, not for a business cost. A real use needs a cost-based threshold.
- The tuning was small (4 settings). More tuning or repeated CV may add a little. The gain from the model over logistic regression is real but modest.
- Sex and race are inputs, and the error rates differ between groups. Check fairness requirements before any use that affects people.
