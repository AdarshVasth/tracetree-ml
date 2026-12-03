# Validation record

Performed locally on 3 December 2026 with Python 3.12.16, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, Streamlit 1.68.0 and pytest 9.2.0. Full environment is pinned in `requirements-tested.txt`.

- `python -m pytest -q`: **11 passed**. One environment warning: joblib could not detect physical cores and used logical cores instead; it did not prevent fitting or tests.
- `python -m pip check`: no broken requirements.
- `python evaluate.py`: actual teacher and student fits at depths 2, 3 and 4, finite predictions on 400 separate test rows. Saved full metrics and first-100-row samples.
- AppTest executes the default interface, changes student depth, pages and duplex, checks changed predictions, path size, rules and absence of app exceptions.

Tests additionally check reproducibility, distinct partition IDs, exact teacher/student fitting boundaries, teacher-target use, leaf means, node/leaf/path consistency, aligned targets, rejected invalid inputs and teacher performance against a constant baseline on this fixed simulation. These do not establish real-world usefulness.

- Streamlit loopback health: HTTP 200 with `ok` from `/_stcore/health` on port 8533; process terminated after check.
- `python -m compileall -q app.py model.py evaluate.py tests`: passed. No public deployment or manual visual browser audit is claimed.
