# Modeling Cognitive-Score Trajectories with Multi-Task Linear Regression

**MATH:4840 — Final Project · Hwanhee Byun & Liam Campbell**

Can sharing information between related prediction tasks improve predictions
at 6, 12, and 18 months? This project compares independent ridge regressions
with a multi-task linear model that encourages neighboring time points to have
similar coefficients.

**Current status: steps 1–3 are complete.** The data, gradient-descent models,
validation search, test comparison, and two figures are included below.

## Results

**The two approaches performed almost identically on this test split.**
Independent ridge had a slightly lower average test MSE: **4.237 vs. 4.245**.
The shared model's MSE was about **0.20% higher** overall, despite having lower
validation error. Sharing improved test predictions at 12 and 18 months, but
the increase in error at 6 months outweighed those gains.

| Model | Selected λ | Selected γ | Validation MSE | Test MSE, all times |
| --- | ---: | ---: | ---: | ---: |
| Independent ridge | 0.03 | 0 | 3.770 | 4.237 |
| Multi-task (shared) | 0.03 | 1 | 3.731 | 4.245 |

### Figure 1: Test error by follow-up time

![Grouped bar chart comparing test MSE for independent ridge and multi-task models at 6, 12, and 18 months.](figures/test_error_by_time.png)

| Follow-up time | Independent ridge MSE | Shared MSE |
| --- | ---: | ---: |
| 6 months | 5.487 | 5.644 |
| 12 months | 3.226 | 3.164 |
| 18 months | 3.997 | 3.928 |

Each value averages squared prediction error over the same 40 test subjects.
The overall MSE averages all 120 test outcomes. Lower values are better.

### Figure 2: Example observed and predicted trajectories

![Four panels showing observed synthetic scores and predictions from both models for test subjects S002, S011, S015, and S018.](figures/example_trajectories.png)

These are the first four test subjects in ascending ID order, selected without
looking at their outcomes or prediction errors. The prediction curves largely
overlap. Lines simply connect the three follow-up times; we do not fit a
continuous-time disease model. Observed values include random noise, so a
prediction need not follow every observed rise or fall.

**Interpretation:** the shared penalty made neighboring coefficient vectors
more similar: the sum of squared adjacent coefficient differences fell from
0.3895 to 0.0320. That did not translate into better overall test error here.
This illustrates the tradeoff: sharing can reduce estimation variability while
introducing bias when the true tasks differ. One small synthetic split does
not establish that either method is generally better; we have not estimated
uncertainty or established statistical significance. These are not clinically
validated predictions or treatment-effect estimates.

Download report-ready PDFs: [test error](figures/test_error_by_time.pdf) ·
[example trajectories](figures/example_trajectories.pdf).

## Get started

Use Python 3.11 or newer. The data, results, and figures are already included,
so you can inspect them without running any code.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build_experiment.py
python fit_models.py
python -m unittest -v test_models
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.
Run commands from the repository folder. The first script recreates `data/`
using seed **4840**. The second fits both models and writes `results/` and
`figures/`. These scripts overwrite their generated files. The tests check the
gradients and fitted coefficients against independent numerical calculations.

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

## Model and fitting procedure

For task $t$, the prediction is $\hat y_{it}=x_i^T w_t+b_t$.
The columns of $W$ are $w_1,w_2,w_3$, corresponding to 6, 12, and 18 months.
Both methods minimize the proposal's objective:

$$
J(W,b)=\frac{1}{2n}\sum_{i=1}^{n}\sum_{t=1}^{3}
(y_{it}-x_i^T w_t-b_t)^2
+\frac{\lambda}{2}\sum_{t=1}^{3}\lVert w_t\rVert_2^2
+\frac{\gamma}{2}\sum_{t=1}^{2}\lVert w_{t+1}-w_t\rVert_2^2.
$$

- **Independent ridge:** γ = 0. The three coefficient vectors are fitted
  independently, using one common λ chosen across the three tasks.
- **Multi-task:** γ > 0 adds the penalty on adjacent coefficient differences.
  Intercepts are unpenalized in both methods.

For $R=XW+\mathbf{1}b^T-Y$, the gradients are

$$
\nabla_W J=\frac{X^T R}{n}+\lambda W+\gamma W L,
\qquad
L=\begin{pmatrix}1&-1&0\\-1&2&-1\\0&-1&1\end{pmatrix}.
$$

The temporal-gradient contributions for the three tasks are, respectively,
$\gamma(w_1-w_2)$, $\gamma(2w_2-w_1-w_3)$, and $\gamma(w_3-w_2)$.
The intercept gradient is the mean residual for each task.

Training means center $X$ and $Y$. For any $W$, the optimal intercept is
$b=\bar y-W^T\bar x$, so centering eliminates the intercept analytically
without changing the original optimization problem. Gradient descent updates
$W$ from zero using the centered data. The step size is the reciprocal of
$\lambda_{\max}(X_c^T X_c/n)+\lambda+3\gamma$, the largest Hessian eigenvalue.
The solver stops when the coefficient-gradient Frobenius norm is at most
$10^{-9}$, or raises an error after 100,000 updates.

### Validation and test protocol

1. Keep the original 120/40/40 subject split and seed fixed.
2. Fit every candidate on the 120 training subjects only. Use training means
   for centering; do not rescale feature variances.
3. Search λ in `{0, 0.001, 0.01, 0.03, 0.1, 0.3, 1}` for both methods.
   Independent ridge fixes γ = 0; the shared model searches γ in
   `{0.01, 0.03, 0.1, 0.3, 1, 3, 10}`. The shared comparison deliberately uses
   strictly positive γ. This gives 7 independent and 49 shared candidates.
4. Select the lowest mean validation squared error across subjects and times
   separately for each method. Exact ties retain the first grid entry.
5. Freeze those settings and evaluate on the 40 test subjects. There is no
   refit on training plus validation data. No test result changes the grids,
   seed, example-selection rule, or fitted models.

All 56 candidate fits converged. The selected independent and shared fits
used 24 and 116 gradient-descent updates, respectively. Finite-difference
gradient checks, separate closed-form ridge solutions, and the joint linear
system all agree with the implementation; intercept-shift invariance also
passes. The direct solutions are verification only: the reported models are
fitted by gradient descent.

## Files

- [`build_experiment.py`](build_experiment.py): data generator and split checks.
- [`fit_models.py`](fit_models.py): gradient descent, validation search, evaluation,
  and figure generation.
- [`test_models.py`](test_models.py): four numerical correctness tests.
- [`data/subjects.json`](data/subjects.json): readable data, one record per person.
- [`data/dataset.npz`](data/dataset.npz): NumPy arrays for fitting the models.
- [`data/simulation_parameters.json`](data/simulation_parameters.json): exact
  parameters, assumptions, and NumPy version.
- [`README.txt`](README.txt): additional explanation and a methods paragraph.
- [`results/metrics.json`](results/metrics.json): full-precision results, fitted
  coefficients, selected settings, and convergence information.
- [`results/validation_search.json`](results/validation_search.json): all 56
  validation candidates, including their errors and convergence diagnostics.
- [`results/test_predictions.npz`](results/test_predictions.npz): observed scores,
  both models' predictions, months, and test-subject IDs.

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
- [x] Implement and numerically verify the objective and gradients.
- [x] Fit independent ridge regressions (`gamma = 0`) using gradient descent.
- [x] Fit the shared multi-task model (`gamma > 0`).
- [x] Select penalty settings using validation data.
- [x] Compare final test mean squared error by follow-up time.
- [x] Plot example observed and predicted trajectories.
- [ ] Both partners review the derivation and interpretation.
- [ ] Write the report and prepare the presentation.

Both methods must use the same splits. Estimate any feature scaling from the
training set only. Use only baseline features as predictors. Do not use subject
IDs, split labels, future scores, or known generating parameters as inputs.
Reserve the test set for the final comparison and report the result whichever
model performs better.

Liam leads implementation and figures; Hwanhee leads clinical motivation and
mathematical explanation. Both review the derivation and present the findings.
