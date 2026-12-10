# Extended evaluation

Follow [the repro instructions in the README](README.md#reproduce-the-final-report) to install the pinned dependencies, retrieve the external inputs, and rerun the experiments.

The extended experiment keeps the original UCI held-out split. It records 15 outer-fold scores per model, Wilson intervals for held-out precision and recall, bootstrap intervals for held-out F1, and recall with Wilson intervals on a separate corpus of reported scams. The desktop app uses the original stemmed word model.

The external corpus contains reported scams. Its recall estimates measure detection coverage, and evaluating precision or false positives would require legitimate messages from a comparable source.
