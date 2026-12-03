"""Step 1: reproducible synthetic data for the MATH:4840 project.

Run: python3 build_experiment.py
Requires Python 3.10+ and NumPy. No patient data are used.
"""

import argparse
import json
from pathlib import Path

import numpy as np


SEED = 4840
N_SUBJECTS = 200
MONTHS = [6, 12, 18]
FEATURE_NAMES = ["baseline_feature_1", "baseline_feature_2", "baseline_feature_3"]
# Columns are time points; rows are baseline features.
TRUE_W = np.array([[2.0, 2.2, 2.4], [-1.5, -1.4, -1.3], [1.0, 0.9, 0.8]])
TRUE_B = np.array([25.0, 24.0, 23.0])
NOISE_SD = 2.0


def generate_data(seed=SEED):
    """Return observations and disjoint subject indices for each split."""
    # Separate random streams keep the split independent of data-generation draws.
    data_seed, split_seed = np.random.SeedSequence(seed).spawn(2)
    data_rng = np.random.default_rng(data_seed)
    split_rng = np.random.default_rng(split_seed)

    # Each subject has three independent standard-normal baseline features.
    X = data_rng.normal(0.0, 1.0, size=(N_SUBJECTS, 3))
    noise = data_rng.normal(0.0, NOISE_SD, size=(N_SUBJECTS, 3))
    # Y[i, t] = X[i] @ TRUE_W[:, t] + TRUE_B[t] + noise[i, t].
    Y = X @ TRUE_W + TRUE_B + noise

    order = split_rng.permutation(N_SUBJECTS)
    splits = {"train": order[:120], "validation": order[120:160], "test": order[160:]}
    validate_data(X, Y, splits)
    return X, Y, splits


def validate_data(X, Y, splits):
    """Check dimensions, finite numbers, and complete, non-overlapping splits."""
    assert X.shape == Y.shape == (200, 3)
    assert np.isfinite(X).all() and np.isfinite(Y).all()
    assert [len(splits[name]) for name in ("train", "validation", "test")] == [120, 40, 40]
    combined = np.concatenate(list(splits.values()))
    assert np.array_equal(np.sort(combined), np.arange(N_SUBJECTS))


def save_data(destination, seed=SEED):
    X, Y, splits = generate_data(seed)
    destination.mkdir(parents=True, exist_ok=True)
    subject_ids = np.array([f"S{i + 1:03d}" for i in range(N_SUBJECTS)])
    labels = np.empty(N_SUBJECTS, dtype="U10")
    arrays = {"months": np.array(MONTHS), "feature_names": np.array(FEATURE_NAMES)}
    for name, indices in splits.items():
        labels[indices] = name
        arrays[f"X_{name}"] = X[indices]
        arrays[f"Y_{name}"] = Y[indices]
        arrays[f"subject_ids_{name}"] = subject_ids[indices]

    # Model-ready arrays contain observations only, not the generating coefficients.
    np.savez_compressed(destination / "dataset.npz", **arrays)

    # Readable copy: one record per subject, with every follow-up kept together.
    records = []
    for i in range(N_SUBJECTS):
        records.append({
            "subject_id": str(subject_ids[i]),
            "split": str(labels[i]),
            **{name: float(X[i, j]) for j, name in enumerate(FEATURE_NAMES)},
            **{f"score_{month}m": float(Y[i, t]) for t, month in enumerate(MONTHS)},
        })
    (destination / "subjects.json").write_text(json.dumps(records, indent=2) + "\n")

    metadata = {
        "purpose": "Synthetic teaching demonstration; not clinical data or a validated cognitive scale.",
        "seed": seed,
        "numpy_version": np.__version__,
        "random_generator": "default_rng / PCG64, two SeedSequence.spawn streams",
        "subjects": N_SUBJECTS,
        "months": MONTHS,
        "features": FEATURE_NAMES,
        "feature_distribution": "Independent N(0, 1) entries; generic unitless baseline features.",
        "equation": "Y = X @ W + b + noise",
        "W_orientation": "Rows: features; columns: months 6, 12, 18.",
        "true_W": TRUE_W.tolist(),
        "true_b": TRUE_B.tolist(),
        "noise_distribution": "Independent Gaussian errors across subjects and times, independent of X.",
        "noise_standard_deviation": NOISE_SD,
        "split_sizes": {name: len(indices) for name, indices in splits.items()},
        "split_method": "Random permutation of subject indices using a separate seeded stream.",
        "preprocessing": "None applied. Estimate any centering/scaling from training subjects only.",
        "design_notes": [
            "All parameters and the seed were fixed before fitting or evaluating any model.",
            "Adjacent coefficient vectors are similar but not identical.",
            "Intercepts decline over time, but individual observed scores need not decline.",
            "Scores are continuous and unbounded; they are not rounded or clipped.",
            "The true parameters document the simulation; do not supply them to the fitted models.",
        ],
    }
    (destination / "simulation_parameters.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved data to {destination.resolve()}")
    for name, indices in splits.items():
        print(f"{name}: {len(indices)} subjects; X and Y shapes {X[indices].shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    save_data(args.output_dir, args.seed)
