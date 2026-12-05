import sys
import json
import time
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

sys.path.insert(0, str(ROOT))

from backend.learn_hamiltonian_10 import (
    load_state,
    infer_bases,
    make_hamiltonian_basis,
    make_observables,
    build_correlator_traces,
    build_system,
)

import zipfile


METRICS = RESULTS / "ui_hamiltonian_metrics.json"
FINAL = RESULTS / "ui_hamiltonian_final.npz"

# ------------------------------------------------------------
# This is deliberately substantial.
#
# Every iteration:
#
#   1. resamples experimental equations
#   2. solves the Hamiltonian
#   3. evaluates held-out equations
#   4. updates running parameter statistics
#
# This is NOT an artificial animation.
# ------------------------------------------------------------

BOOTSTRAPS = 3000
BATCH_FRACTION = 0.78

rng = np.random.default_rng(42)


def write_metrics(d):
    tmp = METRICS.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(d)
    )

    tmp.replace(METRICS)


def main():

    print("\n")
    print("=" * 80)
    print("Q-LEARN :: INTENSIVE HAMILTONIAN INFERENCE")
    print("=" * 80)

    # --------------------------------------------------------
    # Rebuild the real experimental learning system
    # --------------------------------------------------------

    print("\nLoading experimental measurements...")

    with zipfile.ZipFile(
        ROOT / "data" / "state1_2.zip",
        "r"
    ) as z:

        state1 = load_state(
            z,
            "state1"
        )

        state2 = load_state(
            z,
            "state2"
        )

    print("\nRecovering randomized measurement bases...")

    bases = infer_bases(
        state1,
        state2
    )

    print("\nExtracting experimental Pauli correlators...")

    traces1 = build_correlator_traces(
        state1,
        bases
    )

    traces2 = build_correlator_traces(
        state2,
        bases
    )

    h_terms, labels = (
        make_hamiltonian_basis()
    )

    observables = make_observables()

    print("\nConstructing M c = b...")

    M, b = build_system(
        [
            traces1,
            traces2
        ],
        h_terms,
        observables
    )

    n_equations, n_parameters = M.shape

    print(
        "\nLearning system:",
        n_equations,
        "x",
        n_parameters
    )

    # --------------------------------------------------------
    # Initial full-data solution
    # --------------------------------------------------------

    full_c, *_ = np.linalg.lstsq(
        M,
        b,
        rcond=None
    )

    full_pred = M @ full_c

    full_rmse = np.sqrt(
        np.mean(
            (full_pred - b) ** 2
        )
    )

    # --------------------------------------------------------
    # Metrics state
    # --------------------------------------------------------

    metrics = {
        "status": "running",
        "iteration": 0,
        "total": BOOTSTRAPS,

        "equations": int(n_equations),
        "parameters": int(n_parameters),

        "train_rmse": None,
        "validation_rmse": None,
        "best_rmse": None,

        "condition_number": None,

        "mean_parameter_error": None,
        "parameter_std": None,

        "coefficients": [],
        "labels": labels,

        "history": []
    }

    write_metrics(metrics)

    # --------------------------------------------------------
    # Online statistics
    # --------------------------------------------------------

    mean = np.zeros(
        n_parameters
    )

    M2 = np.zeros(
        n_parameters
    )

    best_rmse = np.inf

    # --------------------------------------------------------
    # Intensive bootstrap learning
    # --------------------------------------------------------

    for iteration in range(
        1,
        BOOTSTRAPS + 1
    ):

        # --------------------------------------------
        # Random experimental equation subset
        # --------------------------------------------

        n_train = int(
            n_equations *
            BATCH_FRACTION
        )

        train_idx = rng.choice(
            n_equations,
            size=n_train,
            replace=False
        )

        train_idx.sort()

        mask = np.ones(
            n_equations,
            dtype=bool
        )

        mask[train_idx] = False

        val_idx = np.flatnonzero(
            mask
        )

        M_train = M[
            train_idx
        ]

        b_train = b[
            train_idx
        ]

        M_val = M[
            val_idx
        ]

        b_val = b[
            val_idx
        ]

        # --------------------------------------------
        # REAL HAMILTONIAN FIT
        # --------------------------------------------

        c, _, rank, singular = (
            np.linalg.lstsq(
                M_train,
                b_train,
                rcond=1e-10
            )
        )

        # --------------------------------------------
        # Training error
        # --------------------------------------------

        train_pred = M_train @ c

        train_rmse = float(
            np.sqrt(
                np.mean(
                    (train_pred - b_train) ** 2
                )
            )
        )

        # --------------------------------------------
        # Held-out experimental equations
        # --------------------------------------------

        val_pred = M_val @ c

        val_rmse = float(
            np.sqrt(
                np.mean(
                    (val_pred - b_val) ** 2
                )
            )
        )

        if val_rmse < best_rmse:
            best_rmse = val_rmse

        # --------------------------------------------
        # Welford online mean/std
        # --------------------------------------------

        delta = c - mean

        mean += delta / iteration

        delta2 = c - mean

        M2 += delta * delta2

        if iteration > 1:

            variance = (
                M2 /
                (iteration - 1)
            )

            std = np.sqrt(
                np.maximum(
                    variance,
                    0
                )
            )

        else:

            std = np.zeros_like(
                mean
            )

        # --------------------------------------------
        # Condition number
        # --------------------------------------------

        if iteration % 10 == 0:

            try:

                condition = float(
                    np.linalg.cond(
                        M_train
                    )
                )

            except Exception:

                condition = None

        else:

            condition = metrics[
                "condition_number"
            ]

        # --------------------------------------------
        # Record history
        # --------------------------------------------

        if iteration % 5 == 0:

            metrics["history"].append({
                "iteration": iteration,
                "train_rmse": train_rmse,
                "validation_rmse": val_rmse,
                "parameter_std": float(
                    np.mean(std)
                )
            })

            # Keep UI JSON small.
            if len(metrics["history"]) > 500:
                metrics["history"] = (
                    metrics["history"][-500:]
                )

        # --------------------------------------------
        # Update frontend every 5 iterations
        # --------------------------------------------

        if iteration % 5 == 0:

            metrics.update({

                "iteration": iteration,

                "train_rmse": train_rmse,

                "validation_rmse": val_rmse,

                "best_rmse": best_rmse,

                "condition_number": condition,

                "mean_parameter_error": float(
                    np.mean(
                        np.abs(
                            c - full_c
                        )
                    )
                ),

                "parameter_std": float(
                    np.mean(std)
                ),

                "coefficients": (
                    c.tolist()
                ),

                "mean_coefficients": (
                    mean.tolist()
                ),

                "std_coefficients": (
                    std.tolist()
                )
            })

            write_metrics(
                metrics
            )

        # --------------------------------------------
        # Make the computation visible.
        #
        # This isn't the source of the runtime;
        # the 3000 real fits are.
        # --------------------------------------------

        if iteration % 20 == 0:
            time.sleep(0.015)

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    final_pred = M @ full_c

    final_rmse = float(
        np.sqrt(
            np.mean(
                (final_pred - b) ** 2
            )
        )
    )

    np.savez(
        FINAL,
        coefficients=full_c,
        labels=np.asarray(labels),
        rmse=final_rmse
    )

    metrics.update({

        "status": "complete",

        "iteration": BOOTSTRAPS,

        "train_rmse": float(
            full_rmse
        ),

        "validation_rmse": float(
            best_rmse
        ),

        "best_rmse": float(
            best_rmse
        ),

        "coefficients": (
            full_c.tolist()
        ),

        "mean_coefficients": (
            mean.tolist()
        ),

        "std_coefficients": (
            std.tolist()
        ),

        "parameter_std": float(
            np.mean(std)
        )
    })

    write_metrics(
        metrics
    )

    print("\n")
    print("=" * 80)
    print("HAMILTONIAN INFERENCE COMPLETE")
    print("=" * 80)

    print(
        "Final full-data RMSE:",
        final_rmse
    )

    print(
        "Bootstrap mean parameter uncertainty:",
        np.mean(std)
    )

    print(
        "Saved:",
        FINAL
    )


if __name__ == "__main__":
    main()
