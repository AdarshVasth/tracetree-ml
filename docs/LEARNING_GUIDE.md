# Learning guide: explain a student without overclaiming

1. **Run the app.** Keep depth 3 and change pages. Observe teacher and student predictions. The teacher is a fitted ensemble; the student is one shallow tree. Both are actual learned regressors.
2. **Follow the data.** In `setup`, find the three independent seeds. Only the teacher sees the 1,000 observed labels. In `distill`, `teacher.predict` creates targets for 600 separate profiles. That target substitution is the essential distillation step.
3. **Trace a prediction.** Read the student path table from top to bottom. Each condition selects a child node; the final leaf holds the mean teacher target of distillation rows in that leaf. Compare the leaf value with the student's displayed estimate. Rounded rule text has less precision than the path table.
4. **Separate the questions.** Outcome MAE asks how close predictions are to noisy simulated outcomes. Fidelity MAE asks how closely the student imitates the teacher. A perfect mimic would copy teacher errors too.
5. **Explore complexity.** Compare depth 2 and 4. More leaves permit more detailed approximation, but require more rules to inspect. Do not describe one test table as evidence that deeper is always better.
6. **Read a meaningful test.** `test_teacher_and_student_training_boundaries` uses spies to confirm what is actually fitted. Tests also compare leaf values with teacher-target means and compare traced nodes with the estimator's own path. Run all tests before editing.

## Internship discussion prompts

- Why use unlabeled rows for student training? They expose teacher behavior without requiring extra true labels.
- Why separate distillation and test data? Otherwise the fidelity estimate can reward memorization of teacher targets.
- Does the tree reveal the teacher's true reasoning? No. It provides an interpretable approximation with measured disagreement.
- Why can the student be worse than the teacher? Limited tree depth and finite sampled teacher queries lose detail.
- What would real validation need? Redistributable real profiles and outcomes, appropriate split strategy, robust feature validation, fresh final evaluation, and measured runtime/memory if claiming compression benefits.

## Small extensions to implement yourself

Try varying the number of distillation profiles while reserving a fresh test seed. Plot fidelity against leaf count, keeping outcome error separately named. Compare against a tree trained directly on observed labels. Document protocol changes and report all results, including failures. None of these extensions is claimed as implemented here.
