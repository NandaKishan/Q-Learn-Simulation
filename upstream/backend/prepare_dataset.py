from pathlib import Path
import zipfile
import re
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

RABI_RE = re.compile(r"(?P<duration>[0-9.]+)_?ms(?:\s*)\.xlsx$", re.I)
RAMSEY_RE = re.compile(
    r"step_(?P<step>[0-9.]+)_delay_(?P<delay>[0-9.]+)_ms"
    r"(?:_repetitions_(?P<repetitions>[0-9]+))?"
    r"(?:_\((?P<rep_index>[0-9]+)\))?\.xlsx$",
    re.I,
)

def numeric_frame(zf, name):
    with zf.open(name) as f:
        df = pd.read_excel(f)
    return df.apply(pd.to_numeric, errors="coerce").dropna(how="all")

def clean_pair(x, y):
    x = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    order = np.argsort(x)
    x, y = x[order], y[order]
    return x, y

def parse_rabi(zf, name):
    parts = Path(name).parts
    state = parts[-2]
    filename = parts[-1]
    m = RABI_RE.search(filename)
    if not m:
        raise ValueError(f"Could not parse Rabi filename: {name}")

    df = numeric_frame(zf, name)
    x, y = clean_pair(df.iloc[:, 0], df.iloc[:, 1])

    return {
        "experiment_id": f"rabi::{name}",
        "type": "rabi",
        "state": state,
        "condition_ms": float(m.group("duration")),
        "condition_name": "pulse_duration_label_ms",
        "x_name": "pulse_time_s",
        "x": x.tolist(),
        "y_name": "excitation_probability",
        "y": y.tolist(),
        "n_points": int(len(x)),
        "source_file": name,
    }

def parse_ramsey(zf, name):
    parts = Path(name).parts
    state = parts[-2]
    filename = parts[-1]
    m = RAMSEY_RE.search(filename)
    if not m:
        raise ValueError(f"Could not parse Ramsey filename: {name}")

    df = numeric_frame(zf, name)
    y = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
    y = y[np.isfinite(y)]

    step_deg = float(m.group("step"))
    phase_deg = np.arange(len(y), dtype=float) * step_deg

    return {
        "experiment_id": f"ramsey::{name}",
        "type": "ramsey",
        "state": state,
        "delay_ms": float(m.group("delay")),
        "phase_step_deg": step_deg,
        "repetitions": int(m.group("repetitions")) if m.group("repetitions") else None,
        "rep_index": int(m.group("rep_index")) if m.group("rep_index") else None,
        "x_name": "ramsey_phase_deg_inferred_from_filename",
        "x": phase_deg.tolist(),
        "y_name": "probability",
        "y": y.tolist(),
        "n_points": int(len(y)),
        "source_file": name,
    }

def main():
    traces = []
    errors = []

    for archive, parser in [
        (DATA_DIR / "Rabi.zip", parse_rabi),
        (DATA_DIR / "Ramsey.zip", parse_ramsey),
    ]:
        with zipfile.ZipFile(archive) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".xlsx")]
            for name in names:
                try:
                    traces.append(parser(zf, name))
                except Exception as exc:
                    errors.append({"file": name, "error": str(exc)})

    out_json = RESULTS_DIR / "experimental_traces.json"
    out_csv = RESULTS_DIR / "experimental_manifest.csv"
    out_errors = RESULTS_DIR / "parse_errors.json"

    out_json.write_text(json.dumps(traces, indent=2))
    out_errors.write_text(json.dumps(errors, indent=2))

    rows = []
    for t in traces:
        rows.append({
            "experiment_id": t["experiment_id"],
            "type": t["type"],
            "state": t["state"],
            "condition_ms": t.get("condition_ms"),
            "delay_ms": t.get("delay_ms"),
            "phase_step_deg": t.get("phase_step_deg"),
            "repetitions": t.get("repetitions"),
            "rep_index": t.get("rep_index"),
            "n_points": t["n_points"],
            "x_name": t["x_name"],
            "source_file": t["source_file"],
        })

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_csv, index=False)

    print(f"Parsed traces: {len(traces)}")
    print(f"Total scalar measurements: {sum(t['n_points'] for t in traces)}")
    print(f"Parse errors: {len(errors)}")
    print(f"Saved: {out_json}")
    print(f"Saved: {out_csv}")
    print(f"Saved: {out_errors}")

if __name__ == "__main__":
    main()
