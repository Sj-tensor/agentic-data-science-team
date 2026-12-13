# Which tumours are benign? Hold-out report

## Answer first

The task is to flag benign tumours (`benign` = 1) after the biopsy image is measured and before diagnosis. The chosen model is a logistic regression (`logit_c1`, C = 1.0) on 8 image measurements plus 3 engineered features.

On the 114 hold-out rows it reached ROC AUC 0.9835 (95 % CI 0.958 to 0.9984), accuracy 0.9386 (0.8947 to 0.9825) and F1 0.9517 (0.9116 to 0.9855). The majority-class baseline has AUC 0.5 and accuracy 0.6316.

**The gain over the simple baseline is small.** A raw logistic regression with no engineered features got hold-out AUC 0.9802 (0.9532 to 0.9977). The AUC difference is 0.0033, with a 95 % interval of -0.0059 to 0.0134. That interval includes zero, and `results.json` marks `clearly_better` as false. The engineered features did not measurably help. Most of the performance comes from the raw measurements.

## Data

- 455 training rows in `data/train.csv` and 114 hold-out rows. The hold-out was scored once.
- Positive rate in training is 0.6264. In the hold-out, the majority-class accuracy is 0.6316.
- There are 8 numeric columns, all measured from the biopsy image and so available at decision time (`audit.json`). There are no blanks, no duplicates and no ID or group column.
- No columns were excluded. The leak scan flagged 5 columns (single-column AUC 0.9242 to 0.9615; flag line 0.85). They were kept after review because they are legal image measurements. Missingness AUC is 0.5 for every column (`leakscan.json`).
- `mean_radius`, `mean_perimeter` and `mean_area` carry near-duplicate information, so do not read their importances separately.

## Features and models

- Three row-wise features were added: `log_area`, `perim_sq_over_area` and `concave_share`. Each depends on its own row only (gate `features_are_row_safe` passes). None was tested on its own (no ablation).
- Four model settings were tried in total, all on record in the ledger: logistic C = 1.0, logistic C = 0.1, random forest (300 trees) and a small gradient-boosting model. CV was 5-fold stratified, run once.
- All four are within one standard error of the best CV AUC. `logit_c1` has the highest mean and is the simplest, so it was chosen by the one-SE rule. The forest and boosting models have train AUC 0.9988 and 1.0 with no CV gain, so they memorise.
- The decision threshold of 0.49 was set from training out-of-fold predictions.

## Results

| Metric | CV (5-fold), chosen | Hold-out, chosen | Hold-out, raw logistic | Hold-out, majority |
| --- | --- | --- | --- | --- |
| ROC AUC | 0.9887 | 0.9835 | 0.9802 | 0.5 |
| PR AUC | 0.9928 | 0.99 | 0.9872 | 0.6316 |
| Log loss | 0.1315 | 0.1608 | 0.1733 | 0.6582 |
| Brier | 0.0395 | 0.0471 | 0.0531 | 0.2327 |
| Accuracy | 0.9451 | 0.9386 | 0.9298 | 0.6316 |
| Balanced accuracy | 0.9383 | 0.9315 | 0.9246 | 0.5 |
| Precision | 0.9495 | 0.9452 | 0.9444 | 0.6316 |
| Recall (benign) | 0.9649 | 0.9583 | 0.9444 | 1.0 |
| Specificity (malignant caught) | 0.9118 | 0.9048 | 0.9048 | 0.0 |
| F1 | 0.9566 | 0.9517 | 0.9444 | 0.7742 |

CV AUC for the raw logistic baseline is 0.9869 (SE 0.0031). It is 0.9887 (SE 0.0029) for the chosen model.

Hold-out confusion matrix: 38 true negatives, 4 false positives, 3 false negatives, 69 true positives. The 4 false positives are malignant tumours called benign, the more costly error in this setting. Specificity is about 0.90, which is lower than benign recall.

Figures: `figures/final_holdout_vs_baselines.png`, `figures/final_curves.png` and `figures/final_calibration.png`.

![Hold-out vs baselines](figures/final_holdout_vs_baselines.png)
![Curves](figures/final_curves.png)

## Can you trust it?

- `ds gates`: 13 pass, 2 warn, 0 fail. Training data is unchanged, the score reproduces exactly, and a shuffled-label run gives AUC 0.5033.
- Warning 1: the model is not clearly above raw logistic regression (see above).
- Warning 2: the AUC is very high. The review found no leak path: every column is an image measurement, missingness is uninformative, and the shuffle test gives a coin flip. The simple raw baseline reaches a similar score. This is consistent with an easy problem with strong shape signal, not proof that no leak exists.
- CV against hold-out: CV AUC 0.9887, hold-out 0.9835, a difference of -0.0052. The CV value lies inside the hold-out interval. Train AUC minus CV AUC is 0.0026, so the overfit gap is small.
- The skeptical review gave a "go".
- A missing patient ID means a group leak (several rows from one patient) cannot be ruled out.

## Where it fails

`results.json` contains no subgroup slices (`slices` is empty), so subgroup performance was not measured. The only error breakdown is the confusion matrix above: 4 malignant tumours were called benign and 3 benign tumours were called malignant, out of 114. With so few errors, the intervals are wide.

Permutation importance (AUC drop) puts `mean_area` first at 0.6953, then `mean_perimeter` at 0.1174 and `mean_concavity` at 0.1111. Area, perimeter and radius are collinear, so these numbers are not separate effects. Larger measured area is linked to the prediction, not shown to cause it.

![Importance](figures/final_importance.png)

## Limits and next steps

- The hold-out has only 114 rows, so the intervals are wide (AUC 0.958 to 0.9984).
- Only 4 settings were tried, in one CV round.
- The engineered features were never ablated and added no measurable gain. A simpler model on raw columns would serve equally well.
- No subgroup analysis was done, and group leakage cannot be checked without a patient ID.
- The threshold of 0.49 treats both errors alike. A real deployment should pick it from the cost of missing a malignant tumour and should keep a human diagnosis step.
- This is a development smoke test, not a clinical validation.
