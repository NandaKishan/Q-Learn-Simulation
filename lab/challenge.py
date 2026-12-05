"""Fixed step-response test for the existing three-direction neural controller."""
import numpy as np

from .neural_control import D, SCALE, trajectory


def drift_challenge(base, seed, shots, observer, emit=lambda *_: None):
    # Fourteen cycles with a fixed, in-calibration injection on cycles 4 through 10.
    # Only the simulator receives the pulse. The observer gets measured features.
    series = np.zeros((14, 3))
    series[3:10] = [0.60, -0.40, 0.45]
    rows = []

    def record(_kind, value):
        injected = np.asarray(value["drift"])
        observed = np.asarray(value["observed"])
        row = {key: value[key] for key in (
            "cycle", "drift", "observed", "estimate", "command", "corrected",
            "estimate_rmse", "post_rmse", "before_overlap", "after_overlap"
        )}
        row["off_rmse"] = float(np.sqrt(np.mean((injected @ D) ** 2)))
        row["before_rmse"] = float(np.sqrt(np.mean((observed @ D) ** 2)))
        rows.append(row)
        emit("challenge_cycle", row)

    # Use a separate shot-noise stream from the ordinary varying-drift experiment.
    shot_seed = int(np.random.SeedSequence([seed, 83791]).generate_state(1)[0])
    trajectory(base, shot_seed, shots, observer, record, drifts=series, modes=("Direct neural",))
    return dict(rows=rows, seed=seed, shots_per_basis=shots, first_on=4, first_off=11,
                step_rad_s=(series[3] * SCALE).tolist())


def paired_evidence(benchmark):
    """Percent reduction of pooled RMS; bootstrap whole paired runs, never cycles."""
    seeds = benchmark["seeds"]
    trained = np.array([s["scores"]["Direct neural"]["rms"] for s in seeds])
    draws = np.random.default_rng(103019).integers(len(seeds), size=(10000, len(seeds)))
    results = {}
    for mode in ("Feedback off", "Direct raw", "Direct random"):
        baseline = np.array([s["open_rms"] if mode == "Feedback off" else
                             s["scores"][mode]["rms"] for s in seeds])
        def reduction(a, b, axis=None):
            return 100 * (1 - np.linalg.norm(a, axis=axis) / np.linalg.norm(b, axis=axis))
        interval = np.quantile(reduction(trained[draws], baseline[draws], 1), [.025, .975])
        results[mode] = dict(gain=float(reduction(trained, baseline)), ci=interval.tolist(),
                             wins=int(np.sum(trained < baseline)), runs=len(seeds))
    return results
