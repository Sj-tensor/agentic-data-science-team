# Titanic survival: report

## 1. Answer first

**Question:** which passengers survive, predicted when the ship leaves its last port.

**Model:** logistic regression (C = 1.0, `logit_c1`) on 10 row-wise features. The one-standard-error rule picked it.

**Hold-out result (262 rows, read once):** ROC AUC **0.8369**, 95 % interval 0.7745 to 0.8883. The raw logistic baseline scores 0.8309 (0.7719 to 0.8847). The majority baseline scores 0.5.

**The gain over the simple baseline is small and not clear.** The AUC gain is 0.006, with an interval of -0.0251 to 0.0358. `results.json` marks `clearly_better` as false. The two models are statistically indistinguishable here. Brier score and log loss are slightly better for the chosen model (Brier 0.1373 vs 0.1486, log loss 0.4347 vs 0.466). The Brier intervals overlap (0.1122 to 0.1659 vs 0.1218 to 0.1755), and no paired test was run.

![Hold-out vs baselines](figures/final_holdout_vs_baselines.png)

## 2. Data

- 1047 training rows and 262 hold-out rows. The positive rate in training is 0.382.
- `boat` and `body` were excluded. They are facts from after the sinking and not known at departure. `boat` alone had a single-column AUC of 0.9648 in `leakscan.json`.
- `cabin` and `home.dest` were not used as features. Their blanks may reflect later record keeping.
- `train.csv` is unchanged (SHA gate passes).

## 3. Features and models

- Features: pclass, sex, age, embarked, log_fare, title (from name), family_size, is_alone, is_child, sex_pclass. Each is computed from one row only (the row-safety gate passes).
- Rejected: ticket group size and surname groups (they need other rows), cabin and home.dest flags.
- Models: 4 settings in one round: logistic C = 1 and C = 0.1, random forest, small gradient boosting. No tuning rounds followed.
- Gradient boosting had the best CV AUC (0.8673). All four were within one standard error of it, so the simplest model, `logit_c1`, was chosen. Gradient boosting overfit more (train AUC 0.9231 vs CV 0.8673).

## 4. Results

CV is 5-fold × 3 repeats on the training rows. The hold-out uses threshold 0.38, set from training out-of-fold predictions.

| Metric | CV, chosen | Hold-out, chosen | Hold-out, raw logistic | Hold-out, majority |
| --- | --- | --- | --- | --- |
| ROC AUC | 0.8614 | 0.8369 | 0.8309 | 0.5 |
| PR AUC | 0.8268 | 0.8398 | 0.8312 | 0.3817 |
| Log loss | 0.4381 | 0.4347 | 0.466 | 0.6649 |
| Brier | 0.1381 | 0.1373 | 0.1486 | 0.236 |
| Accuracy | 0.8099 | 0.7939 | 0.7939 | 0.6183 |
| Balanced accuracy | 0.7886 | 0.7855 | 0.7759 | 0.5 |
| Precision | 0.7843 | 0.7212 | 0.7447 | 0.0 |
| Recall | 0.6983 | 0.75 | 0.7 | 0.0 |
| F1 | 0.7377 | 0.7353 | 0.7216 | 0.0 |

The CV precision and recall use the default 0.5 cut. The hold-out uses 0.38 for the chosen model, so those two columns are not directly comparable. Hold-out confusion matrix: TN 133, FP 29, FN 25, TP 75.

## 5. Can you trust it?

- All 16 gates pass (0 warn, 0 fail). They include: shuffled-label AUC 0.4955, ticket-grouped folds AUC 0.8574 vs 0.8614 normal, train-minus-CV AUC gap 0.0116, and a reproducible score.
- The skeptical review gave a "go" with only minor issues. It flagged that no paired standard error was computed for the gain over the baseline. It also noted that the model-builder tried to edit `features.py`, which it doesn't own. The harness blocked the edit and the final features are unchanged.
- CV AUC 0.8614 vs hold-out AUC 0.8369. The hold-out is 0.0245 lower, and the CV value is inside the hold-out interval. With 262 rows the hold-out is noisy.
- The permutation importance is largest for sex (AUC drop 0.0943), name/title (0.0541) and pclass (0.0487). These are links, not causes.

## 6. Where it fails

![Errors by group](figures/final_slices.png)

| Group | Rows | AUC | Recall | False positive rate |
| --- | --- | --- | --- | --- |
| female | 91 | 0.9097 | 0.9848 | 0.72 |
| male | 171 | 0.6288 | 0.2941 | 0.0803 |
| pclass 1 | 73 | 0.9255 | 0.881 | 0.2903 |
| pclass 2 | 53 | 0.8932 | 0.8462 | 0.0741 |
| pclass 3 | 136 | 0.6532 | 0.5 | 0.1731 |

- Within men and within third class, the model ranks passengers poorly (AUC 0.6288 and 0.6532).
- It predicts survival for most women (0.9121 predicted positive rate against 0.7253 actual), so many women who died are flagged as survivors. The false positive rate for women is 0.72.
- Group sizes are small (53 to 171 rows), so these slice figures are uncertain. No intervals were computed for them.

## 7. Limits and next steps

- The data is one historical event with about 1300 rows. The model mostly recovers "women and first/second class survived more".
- The gain from feature work over raw logistic is within noise. A larger sample or a paired comparison would be needed to confirm a gain.
- Ideas, not tried: separate treatment of men and third class, where the signal is weakest. Any change would need a new hold-out, because this one has been used.
