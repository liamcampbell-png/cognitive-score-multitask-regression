"""Fit and compare the proposed models; generate figures and auditable results.

Run: python fit_models.py
The hyperparameter grids and example-selection rule are fixed below, before
test evaluation. The original synthetic dataset is never modified.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
# One common ridge penalty across the three tasks, as in the proposal.
LAMBDAS = [0.0, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0]
GAMMAS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
LAPLACIAN = np.array([[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]])
GRAD_TOL = 1e-9
MAX_ITER = 100_000
COLORS = {"independent": "#2563a6", "shared": "#c45b20", "observed": "#303846"}
LABELS = {"independent": "Independent ridge", "shared": "Multi-task (shared)"}


def objective(X, Y, W, b, lam, gamma):
    """The proposal's loss: divide squared residuals by 2*n, not 2*n*3."""
    residual = X @ W + b - Y
    return float(
        np.sum(residual**2) / (2 * len(X))
        + lam * np.sum(W**2) / 2
        + gamma * np.sum(np.diff(W, axis=1)**2) / 2
    )


def gradient(X, Y, W, b, lam, gamma):
    residual = X @ W + b - Y
    grad_W = X.T @ residual / len(X) + lam * W + gamma * W @ LAPLACIAN
    grad_b = residual.mean(axis=0)
    return grad_W, grad_b


def fit_gradient_descent(X, Y, lam, gamma):
    """Center using training means, optimize W by GD, recover unpenalized b.

    For each W, the optimal intercept is b = mean(Y) - mean(X) @ W.
    Eliminating b this way gives exactly the original objective, with centered
    X and Y. No feature rescaling or test/validation means are used.
    """
    if lam < 0 or gamma < 0:
        raise ValueError("Penalty strengths must be nonnegative.")
    X_mean, Y_mean = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - X_mean, Y - Y_mean
    gram = Xc.T @ Xc / len(X)
    cross = Xc.T @ Yc / len(X)
    # Largest Hessian eigenvalue gives a convergent step size for this quadratic.
    lipschitz = np.linalg.eigvalsh(gram)[-1] + lam + gamma * np.linalg.eigvalsh(LAPLACIAN)[-1]
    if lipschitz <= 0:
        raise ValueError("Training features must have variation or a positive penalty.")
    step_size = 1.0 / lipschitz
    W = np.zeros((X.shape[1], 3))
    for iteration in range(MAX_ITER + 1):
        grad_W = gram @ W - cross + lam * W + gamma * W @ LAPLACIAN
        grad_norm = float(np.linalg.norm(grad_W))
        if grad_norm <= GRAD_TOL:
            break
        if iteration == MAX_ITER:
            raise RuntimeError("Gradient descent did not reach the convergence tolerance.")
        W -= step_size * grad_W
    b = Y_mean - X_mean @ W
    return {
        "W": W, "b": b, "lambda": lam, "gamma": gamma,
        "iterations": iteration, "step_size": float(step_size),
        "gradient_norm": grad_norm, "training_objective": objective(X, Y, W, b, lam, gamma),
    }


def predict(model, X):
    return X @ model["W"] + model["b"]


def choose_model(X_train, Y_train, X_val, Y_val, gammas):
    """Only validation MSE chooses the model; ties keep the first grid entry."""
    best, trials = None, []
    for lam in LAMBDAS:
        for gamma in gammas:
            model = fit_gradient_descent(X_train, Y_train, lam, gamma)
            val_mse = float(np.mean((predict(model, X_val) - Y_val)**2))
            model["validation_mse"] = val_mse
            trials.append({key: value for key, value in model.items() if key not in ("W", "b")})
            if best is None or val_mse < best["validation_mse"]:
                best = model
    return best, trials


def make_figures(months, Y_test, predictions, subject_ids, results, destination):
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "savefig.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(8.8, 5.1), layout="constrained")
    locations = np.arange(len(months))
    for name, offset in [("independent", -0.19), ("shared", 0.19)]:
        bars = ax.bar(locations + offset, results[name]["test_mse_by_month"],
                      width=0.35, color=COLORS[name], label=LABELS[name])
        ax.bar_label(bars, fmt="%.3f", padding=5, fontsize=10)
    ax.set_xticks(locations, [f"{month} months" for month in months])
    ax.set_xlabel("Follow-up time")
    ax.set_ylabel("Test mean squared error (score units²)")
    ax.set_ylim(0, max(max(result["test_mse_by_month"]) for result in results.values()) * 1.3)
    ax.set_title("Prediction error on 40 held-out subjects", loc="left", pad=34)
    ax.text(0, 1.03, "Lower is better · settings selected using validation data only",
            transform=ax.transAxes, color="#586270", fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False, loc="upper left")
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"test_error_by_time.{extension}", dpi=180)
    plt.close(fig)

    # Selection depends only on IDs, never on outcomes or prediction errors.
    selected = np.argsort(subject_ids)[:4]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2), sharex=True, sharey=True)
    for ax, index in zip(axes.flat, selected):
        ax.plot(months, Y_test[index], color=COLORS["observed"], marker="o",
                linewidth=2, label="Observed (synthetic)")
        ax.plot(months, predictions["independent"][index], color=COLORS["independent"],
                marker="s", linestyle="--", linewidth=2, label=LABELS["independent"])
        ax.plot(months, predictions["shared"][index], color=COLORS["shared"],
                marker="^", linestyle=":", linewidth=2, label=LABELS["shared"])
        ax.set_title(f"Subject {subject_ids[index]}", loc="left", fontsize=12)
        ax.set_xticks(months)
        ax.grid(alpha=0.18)
    fig.suptitle("Example observed and predicted trajectories", x=0.09, ha="left",
                 fontsize=17, fontweight="bold", y=0.98)
    fig.text(0.09, 0.925, "First four test subjects by ID · lines connect the three follow-up times",
             fontsize=10, color="#586270")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.52, 0.01))
    fig.supxlabel("Follow-up time (months)", y=0.09)
    fig.supylabel("Synthetic cognitive score", x=0.02)
    fig.subplots_adjust(top=0.85, bottom=0.19, left=0.09, right=0.98, hspace=0.30, wspace=0.14)
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"example_trajectories.{extension}", dpi=180)
    plt.close(fig)
    return subject_ids[selected].tolist()


def main():
    with np.load(ROOT / "data/dataset.npz", allow_pickle=False) as data:
        X_train, Y_train = data["X_train"], data["Y_train"]
        X_val, Y_val = data["X_validation"], data["Y_validation"]
        models, searches = {}, {}
        for name, gammas in [("independent", [0.0]), ("shared", GAMMAS)]:
            models[name], searches[name] = choose_model(X_train, Y_train, X_val, Y_val, gammas)

        # Only access test arrays after both sets of hyperparameters are locked.
        X_test, Y_test = data["X_test"], data["Y_test"]
        months, subject_ids = data["months"], data["subject_ids_test"]

    results, predictions = {}, {}
    for name, model in models.items():
        predictions[name] = predict(model, X_test)
        errors = (predictions[name] - Y_test)**2
        results[name] = {
            **{key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in model.items()},
            "test_mse_by_month": errors.mean(axis=0).tolist(),
            "test_mse_overall": float(errors.mean()),
        }
    example_ids = make_figures(months, Y_test, predictions, subject_ids, results, ROOT / "figures")
    independent_mse = results["independent"]["test_mse_overall"]
    shared_mse = results["shared"]["test_mse_overall"]
    summary = {
        "months": months.tolist(), "lambda_grid": LAMBDAS,
        "shared_gamma_grid": GAMMAS, "independent_gamma": 0.0,
        "selection_metric": "Mean validation squared error across all 40 subjects and all 3 tasks.",
        "preprocessing": "Center with training means only; no variance scaling. Intercepts recovered analytically.",
        "fit_policy": "Fit on 120 training subjects only; no train-plus-validation refit.",
        "solver": "Gradient descent on W; step 1/L; Frobenius gradient tolerance 1e-9; max 100000 updates.",
        "models": results,
        "shared_test_mse_reduction_percent": 100 * (independent_mse - shared_mse) / independent_mse,
        "example_subjects": example_ids,
        "example_selection": "First four test subjects in ascending subject-ID order, independent of outcomes.",
        "limitations": "One synthetic dataset and split; no uncertainty estimate or clinical generalizability.",
        "versions": {"numpy": np.__version__, "matplotlib": matplotlib.__version__},
    }
    destination = ROOT / "results"
    destination.mkdir(exist_ok=True)
    (destination / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (destination / "validation_search.json").write_text(json.dumps(searches, indent=2) + "\n")
    np.savez_compressed(destination / "test_predictions.npz", subject_ids=subject_ids,
                        months=months, observed=Y_test, **predictions)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
