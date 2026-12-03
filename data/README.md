# Original synthetic samples

MIT licensed, generated entirely by `model.py` and `evaluate.py`. No external data or personal records.

- `sample_teacher_train.csv`: first 100 of 1,000 teacher-training rows with generated duration labels.
- `sample_distillation.csv`: first 100 of 600 separate student-training profiles and teacher predictions as targets; these are not observed outcomes.
- `sample_test_predictions.csv`: first 100 of 400 evaluation profiles with synthetic outcome, both predictions and their absolute gap.
- `metrics.json`: metrics for all 400 test rows at each of three fixed depths.
- `student_rules_depth3.txt`: complete default student rules, rounded to six decimals.

Row IDs encode seed and row number. Seeds 17, 23 and 31 separate training, distillation and test. CSV floats are saved to six decimal places; fit and metric calculations use full precision. Regenerate with `python evaluate.py`. The README documents the formula and bounds. These samples illustrate the protocol, not real print performance.
