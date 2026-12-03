# Modeling Cognitive-Score Trajectories with Multi-Task Linear Regression

**MATH:4840 — Final Project · Hwanhee Byun & Liam Campbell**

Can sharing information between related prediction tasks improve predictions
at 6, 12, and 18 months? This project will compare independent ridge regressions
with a multi-task linear model that encourages neighboring time points to have
similar coefficients.

**Current status: step 1 is complete.** The synthetic data and reproducible
training/validation/test split are ready. Model fitting, comparisons, and figures
are the next steps; there are no model-performance results yet.

## Get started

Use Python 3.10 or newer. The generated data are already included, so you can
inspect them without running any code.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build_experiment.py
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.
Run commands from the repository folder. The script recreates the data in
`data/` using seed **4840**. It overwrites the generated files.

## What is in the experiment?

| Item | Specification |
| --- | --- |
| Subjects | 200 synthetic people |
| Inputs | Three independent standard-normal baseline features |
| Outcomes | Continuous synthetic scores at 6, 12, and 18 months |
| Training set | 120 people (60%) |
| Validation set | 40 people (20%) |
| Test set | 40 people (20%) |
| Random seed | 4840 |
| Noise | Independent Gaussian errors; standard deviation 2 |

All outcomes for a person stay in the same split. Features are generic unitless
values, and the scores do not represent a validated clinical scale. No patient
records are used.

The generating rules are:

```text
score_6m  = 25 + 2.0*x1 - 1.5*x2 + 1.0*x3 + noise
score_12m = 24 + 2.2*x1 - 1.4*x2 + 0.9*x3 + noise
score_18m = 23 + 2.4*x1 - 1.3*x2 + 0.8*x3 + noise
```

Each noise term is drawn independently. Neighboring coefficient vectors are
similar but not identical. These are illustrative design choices, fixed before
model evaluation. Scores are not rounded or clipped.

## Files

- [`build_experiment.py`](build_experiment.py): data generator and split checks.
- [`data/subjects.json`](data/subjects.json): readable data, one record per person.
- [`data/dataset.npz`](data/dataset.npz): NumPy arrays for fitting the models.
- [`data/simulation_parameters.json`](data/simulation_parameters.json): exact
  parameters, assumptions, and NumPy version.
- [`README.txt`](README.txt): additional explanation and a methods paragraph.

## Load the data

```python
import numpy as np

with np.load("data/dataset.npz", allow_pickle=False) as data:
    X_train, Y_train = data["X_train"], data["Y_train"]
    X_val, Y_val = data["X_validation"], data["Y_validation"]
    X_test, Y_test = data["X_test"], data["Y_test"]

print(X_train.shape, Y_train.shape)  # (120, 3), (120, 3)
```

Each row is one person. The columns of `X` are features 1, 2, and 3; the columns
of `Y` are scores at 6, 12, and 18 months. Subject IDs are also saved in the archive.

## Remaining work

- [x] Generate the synthetic data and subject-level split.
- [ ] Derive and review the gradient of the proposed objective.
- [ ] Fit independent ridge regressions (`gamma = 0`) using gradient descent.
- [ ] Fit the shared multi-task model (`gamma > 0`).
- [ ] Select penalty settings using validation data.
- [ ] Compare final test mean squared error by follow-up time.
- [ ] Plot example observed and predicted trajectories.
- [ ] Write the report and prepare the presentation.

Both methods must use the same splits. Estimate any feature scaling from the
training set only. Use only baseline features as predictors. Do not use subject
IDs, split labels, future scores, or known generating parameters as inputs.
Reserve the test set for the final comparison and report the result whichever
model performs better.

Liam leads implementation and figures; Hwanhee leads clinical motivation and
mathematical explanation. Both review the derivation and present the findings.
