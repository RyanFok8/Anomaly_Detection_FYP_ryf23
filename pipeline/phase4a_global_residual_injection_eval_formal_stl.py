"""
Phase 4A: Synthetic anomaly injection for the global residual detector only.

This script evaluates the Mahalanobis residual detector with the formal Signal
Temporal Logic (STL) monitor implemented in Phase 3. It injects only global pressure anomaly families into the selected Phase 2
prediction traces:

    - pressure_transient
    - regional_pressure_depression
    - common_mode_bias

Run:
    python phase4a_global_residual_injection_eval.py

Expected prerequisites:
    python phase1_rolling_structure_learning.py
    python phase2_rolling_graph_prediction.py
    phase3_monitor_residuals_and_structure.py should be the formal-STL version,
    in the same directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from phase3_monitor_residuals_and_structure_formal_stl import (
    FOLD_SUMMARY_FILE,
    PREDICTION_DIR,
    PREDICTIONS_FILE,
    PRESSURE_RAW_FILE,
    PRESSURE_TO_MBAR,
    STRUCTURE_DIR,
    FoldSplit,
    apply_stl_monitor,
    binary_metrics,
    fit_global_calibration,
    fold_rows_to_splits,
    load_fold_summary,
    load_predictions,
    mahalanobis_scores,
    pivot_residual_matrix,
    read_time_indexed_csv,
    stl_residual_zscore,
)

warnings.filterwarnings("ignore")

# Configuration
OUTPUT_DIR = "./output/synthetic_global_residual_evaluation"
RESET_OUTPUT_DIR = True

RANDOM_SEED = 123
N_EVENTS_PER_TYPE = 60

# Event durations are in 15-minute steps if the input data are 15-minutely.
GLOBAL_DURATION_STEPS_RANGE = (8, 24)  # 2 to 6 hours
AFFECTED_GLOBAL_SENSOR_RANGE = (4, 10)

# Pressure anomaly magnitudes, scaled by each sensor's training pressure std.
TRANSIENT_ALPHA_RANGE = (2.0, 4.0)
DEPRESSION_ALPHA_RANGE = (1.5, 3.0)
COMMON_MODE_ALPHA_RANGE = (1.5, 3.0)
TRANSIENT_DECAY_RANGE = (0.08, 0.25)
DEPRESSION_RISE_FRACTION = 0.35

GLOBAL_ANOMALY_TYPES = [
    "pressure_transient",
    "regional_pressure_depression",
    "common_mode_bias",
]

# Utility
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def reset_dir(path: str) -> None:
    if RESET_OUTPUT_DIR and os.path.exists(path):
        shutil.rmtree(path)
    ensure_dir(path)


def save_json(obj: Dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def get_test_timestamps_for_fold(predictions: pd.DataFrame, fold_id: int) -> pd.DatetimeIndex:
    sub = predictions[(predictions["fold_id"] == fold_id) & (predictions["split"] == "test")]
    return pd.DatetimeIndex(sorted(sub["timestamp"].unique()))


def get_train_sensor_std(pressure_raw: pd.DataFrame, fold: FoldSplit, sensors: List[str]) -> Dict[str, float]:
    train = pressure_raw[(pressure_raw.index >= fold.train_start) & (pressure_raw.index <= fold.train_end)]
    std = train.reindex(columns=sensors).std().replace(0, np.nan)
    fallback = pressure_raw.reindex(columns=sensors).std().median()
    std = std.fillna(fallback if np.isfinite(fallback) else 1e-4)
    return {str(k): float(v) for k, v in std.items()}


def choose_local_neighbourhood_from_edges(
    fold_id: int,
    sensors: List[str],
    rng: np.random.Generator,
    max_sensors: int,
) -> List[str]:
    """Choose a locally connected sensor group for regional pressure anomalies."""
    edge_path = os.path.join(STRUCTURE_DIR, "folds", f"fold_{fold_id:02d}", "edge_list.csv")
    if not os.path.exists(edge_path):
        return rng.choice(sensors, size=max_sensors, replace=False).astype(str).tolist()

    edges = pd.read_csv(edge_path)
    if edges.empty or not {"source", "target"}.issubset(edges.columns):
        return rng.choice(sensors, size=max_sensors, replace=False).astype(str).tolist()

    edges["source"] = edges["source"].astype(str)
    edges["target"] = edges["target"].astype(str)
    if "abs_weight" in edges.columns:
        edges["abs_weight"] = pd.to_numeric(edges["abs_weight"], errors="coerce").fillna(0.0)
    else:
        edges["abs_weight"] = 1.0

    candidates = (
        pd.concat([
            edges[["source", "abs_weight"]].rename(columns={"source": "sensor"}),
            edges[["target", "abs_weight"]].rename(columns={"target": "sensor"}),
        ])
        .groupby("sensor", as_index=False)["abs_weight"]
        .sum()
        .sort_values("abs_weight", ascending=False)
    )
    candidates = candidates[candidates["sensor"].isin(sensors)]
    if candidates.empty:
        return rng.choice(sensors, size=max_sensors, replace=False).astype(str).tolist()

    top_pool = candidates["sensor"].head(min(8, len(candidates))).tolist()
    seed = str(rng.choice(top_pool))
    neigh = {seed}
    linked = edges[(edges["source"] == seed) | (edges["target"] == seed)]
    linked = linked.sort_values("abs_weight", ascending=False)
    for r in linked.itertuples(index=False):
        neigh.add(str(r.source))
        neigh.add(str(r.target))
        if len(neigh) >= max_sensors:
            break

    valid = [s for s in neigh if s in sensors]
    if len(valid) < max_sensors:
        extra = [s for s in sensors if s not in valid]
        n_extra = min(max_sensors - len(valid), len(extra))
        if n_extra > 0:
            valid += rng.choice(extra, size=n_extra, replace=False).astype(str).tolist()
    return valid[:max_sensors]


def sample_event_window(
    timestamps: pd.DatetimeIndex,
    duration_range: Tuple[int, int],
    rng: np.random.Generator,
) -> Tuple[pd.Timestamp, pd.Timestamp]:
    n = len(timestamps)
    min_d, max_d = duration_range
    duration = int(rng.integers(min_d, max_d + 1))
    if n <= duration + 2:
        raise ValueError("Test split too short for requested injection duration")
    start_pos = int(rng.integers(0, n - duration - 1))
    start = pd.Timestamp(timestamps[start_pos])
    end = pd.Timestamp(timestamps[start_pos + duration])
    return start, end


def interval_mask(timestamps: pd.Series | pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    ts = pd.to_datetime(timestamps)
    if isinstance(ts, pd.Series):
        return ((ts >= start) & (ts < end)).to_numpy()
    return (ts >= start) & (ts < end)


def build_global_specs(
    predictions: pd.DataFrame,
    sensors: List[str],
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows = []
    injection_id = 0
    valid_fold_ids = sorted(set(predictions.loc[predictions["split"] == "test", "fold_id"].unique()))

    for anomaly_type in GLOBAL_ANOMALY_TYPES:
        for _ in range(N_EVENTS_PER_TYPE):
            fold_id = int(rng.choice(valid_fold_ids))
            test_ts = get_test_timestamps_for_fold(predictions, fold_id)
            start, end = sample_event_window(test_ts, GLOBAL_DURATION_STEPS_RANGE, rng)

            min_s, max_s = AFFECTED_GLOBAL_SENSOR_RANGE
            n_sensors = int(rng.integers(min_s, max_s + 1))
            n_sensors = min(n_sensors, len(sensors))

            if anomaly_type == "regional_pressure_depression":
                affected = choose_local_neighbourhood_from_edges(fold_id, sensors, rng, n_sensors)
            else:
                affected = rng.choice(sensors, size=n_sensors, replace=False).astype(str).tolist()

            if anomaly_type == "pressure_transient":
                params = {
                    "alpha": float(rng.uniform(*TRANSIENT_ALPHA_RANGE)),
                    "decay": float(rng.uniform(*TRANSIENT_DECAY_RANGE)),
                }
            elif anomaly_type == "regional_pressure_depression":
                params = {
                    "alpha": float(rng.uniform(*DEPRESSION_ALPHA_RANGE)),
                    "rise_fraction": float(DEPRESSION_RISE_FRACTION),
                }
            elif anomaly_type == "common_mode_bias":
                params = {"alpha": float(rng.uniform(*COMMON_MODE_ALPHA_RANGE))}
            else:
                raise ValueError(f"Unknown global anomaly type: {anomaly_type}")

            rows.append({
                "injection_id": injection_id,
                "fold_id": fold_id,
                "anomaly_type": anomaly_type,
                "anomaly_group": "global",
                "start": start,
                "end": end,
                "affected_sensors": ",".join(affected),
                "parameters_json": json.dumps(params),
            })
            injection_id += 1

    return pd.DataFrame(rows)

# Injection into prediction residual traces
def inject_into_predictions(
    clean_predictions: pd.DataFrame,
    fold: FoldSplit,
    spec: pd.Series,
    sensor_std: Dict[str, float],
) -> pd.DataFrame:
    df = clean_predictions.copy()
    df["is_anomaly"] = False
    df["injection_id"] = int(spec["injection_id"])
    df["anomaly_type"] = str(spec["anomaly_type"])
    df["anomaly_group"] = str(spec["anomaly_group"])

    start = pd.Timestamp(spec["start"])
    end = pd.Timestamp(spec["end"])
    affected = [s for s in str(spec["affected_sensors"]).split(",") if s]
    params = json.loads(spec["parameters_json"])

    sub_mask = (df["fold_id"] == int(spec["fold_id"])) & (df["split"] == "test")
    time_mask = interval_mask(df["timestamp"], start, end)
    sensor_mask = df["target_sensor"].astype(str).isin(affected).to_numpy()
    affected_mask = sub_mask.to_numpy() & time_mask & sensor_mask

    df.loc[sub_mask & (df["timestamp"] >= start) & (df["timestamp"] < end), "is_anomaly"] = True

    if not affected_mask.any():
        return df

    ts = pd.to_datetime(df.loc[affected_mask, "timestamp"])
    target = df.loc[affected_mask, "target_sensor"].astype(str).values
    age_steps = ((ts - start) / pd.Timedelta(minutes=15)).astype(float).to_numpy()

    anomaly_type = str(spec["anomaly_type"])
    delta = np.zeros(affected_mask.sum(), dtype=float)

    if anomaly_type == "pressure_transient":
        alpha = float(params["alpha"])
        decay = float(params["decay"])
        for i, sensor in enumerate(target):
            delta[i] = alpha * sensor_std[sensor] * np.exp(-decay * age_steps[i])

    elif anomaly_type == "regional_pressure_depression":
        alpha = float(params["alpha"])
        duration_steps = max(1.0, ((end - start) / pd.Timedelta(minutes=15)))
        rise_steps = max(1.0, duration_steps * float(params.get("rise_fraction", DEPRESSION_RISE_FRACTION)))
        ramp = np.minimum(1.0, age_steps / rise_steps)
        for i, sensor in enumerate(target):
            w = 0.75 + 0.5 * (int(hashlib.md5(sensor.encode()).hexdigest(), 16) % 1000) / 1000.0
            delta[i] = -alpha * sensor_std[sensor] * w * ramp[i]

    elif anomaly_type == "common_mode_bias":
        alpha = float(params["alpha"])
        sign = 1.0 if (int(spec["injection_id"]) % 2 == 0) else -1.0
        for i, sensor in enumerate(target):
            delta[i] = sign * alpha * sensor_std[sensor]

    else:
        raise ValueError(f"Unsupported global anomaly type: {anomaly_type}")

    df.loc[affected_mask, "y_true_bar"] = df.loc[affected_mask, "y_true_bar"].to_numpy() + delta
    df.loc[affected_mask, "residual_bar"] = df.loc[affected_mask, "y_true_bar"] - df.loc[affected_mask, "y_pred_bar"]
    df.loc[affected_mask, "absolute_residual_bar"] = df.loc[affected_mask, "residual_bar"].abs()
    df.loc[affected_mask, "absolute_residual_mbar"] = df.loc[affected_mask, "absolute_residual_bar"] * PRESSURE_TO_MBAR
    return df


def score_global_for_injected_predictions(
    injected_predictions: pd.DataFrame,
    clean_predictions: pd.DataFrame,
    fold_id: int,
) -> pd.DataFrame:
    calib = fit_global_calibration(clean_predictions, fold_id)
    residual_mat = pivot_residual_matrix(injected_predictions, fold_id=fold_id, split="test")
    scores = mahalanobis_scores(
        residual_mat,
        calib.sensors,
        calib.residual_mean,
        calib.precision,
    )

    scores = stl_residual_zscore(
        scores,
        score_col="global_mahalanobis",
        period=96,
        trend_window=97,
        robust=True,
    )

    scores.insert(0, "fold_id", fold_id)
    scores.insert(1, "split", "test")

    # apply_stl_monitor is a compatibility wrapper around the formal STL
    # monitor in the rewritten Phase 3 implementation. It evaluates explicit
    # STL anomaly formulae and returns stl_alarm as the final detector output.
    monitored = apply_stl_monitor(
        scores=scores,
        score_col="global_mahalanobis_stl_z",
        hard_threshold=calib.hard_threshold,
        mean_threshold=calib.mean_threshold,
        base_threshold=calib.base_threshold,
        window=calib.stl_window_steps,
        persistence_fraction=calib.persistence_fraction,
        require_consecutive=True,
    )
    return monitored


def timestamp_labels_from_predictions(injected_predictions: pd.DataFrame, fold_id: int) -> pd.DataFrame:
    sub = injected_predictions[(injected_predictions["fold_id"] == fold_id) & (injected_predictions["split"] == "test")]
    labels = (
        sub.groupby("timestamp", as_index=False)["is_anomaly"]
        .max()
        .rename(columns={"is_anomaly": "label"})
    )
    labels["label"] = labels["label"].astype(bool)
    return labels


# ============================================================
# Evaluation
# ============================================================

def evaluate_global_events(
    specs: pd.DataFrame,
    clean_predictions: pd.DataFrame,
    pressure_raw: pd.DataFrame,
    folds: List[FoldSplit],
    sensors: List[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_by_id = {f.fold_id: f for f in folds}
    detail_rows = []
    score_frames = []

    for r in specs.itertuples(index=False):
        spec = pd.Series(r._asdict())
        fold = fold_by_id[int(spec["fold_id"])]
        sensor_std = get_train_sensor_std(pressure_raw, fold, sensors)

        injected = inject_into_predictions(clean_predictions, fold, spec, sensor_std)
        scores = score_global_for_injected_predictions(injected, clean_predictions, int(spec["fold_id"]))
        labels = timestamp_labels_from_predictions(injected, int(spec["fold_id"]))
        merged = scores.merge(labels, on="timestamp", how="left")
        merged["label"] = merged["label"].fillna(False).astype(bool)
        merged["injection_id"] = int(spec["injection_id"])
        merged["anomaly_type"] = str(spec["anomaly_type"])
        merged["anomaly_group"] = str(spec["anomaly_group"])
        score_frames.append(merged)

        m = binary_metrics(merged["label"].values, merged["stl_alarm"].values)
        detail_rows.append({
            "injection_id": int(spec["injection_id"]),
            "fold_id": int(spec["fold_id"]),
            "anomaly_type": str(spec["anomaly_type"]),
            "anomaly_group": str(spec["anomaly_group"]),
            "detector": "global_residual",
            **m,
        })

    score_df = pd.concat(score_frames, ignore_index=True) if score_frames else pd.DataFrame()
    return pd.DataFrame(detail_rows), score_df


def aggregate_metrics_from_details(details: pd.DataFrame) -> pd.DataFrame:
    if details.empty:
        return pd.DataFrame()

    rows = []
    for group_cols in [["detector", "anomaly_type"], ["detector", "anomaly_group"], ["detector"]]:
        for keys, g in details.groupby(group_cols):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = {col: val for col, val in zip(group_cols, keys)}
            tp = int(g["tp"].sum())
            fp = int(g["fp"].sum())
            tn = int(g["tn"].sum())
            fn = int(g["fn"].sum())
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            fpr = fp / (fp + tn) if (fp + tn) else 0.0
            row.update({
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "fpr": fpr,
                "n_injections": int(g["injection_id"].nunique()),
            })
            if "anomaly_type" not in row:
                row["anomaly_type"] = "ALL"
            if "anomaly_group" not in row:
                row["anomaly_group"] = "ALL"
            rows.append(row)
    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================

def main() -> None:
    reset_dir(OUTPUT_DIR)
    rng = np.random.default_rng(RANDOM_SEED)

    predictions_path = os.path.join(PREDICTION_DIR, PREDICTIONS_FILE)
    pressure_raw_path = os.path.join(STRUCTURE_DIR, PRESSURE_RAW_FILE)
    fold_summary_path = os.path.join(STRUCTURE_DIR, FOLD_SUMMARY_FILE)

    print("Loading clean selected predictions, pressure matrix, and folds...")
    clean_predictions = load_predictions(predictions_path)
    pressure_raw = read_time_indexed_csv(pressure_raw_path)
    fold_summary = load_fold_summary(fold_summary_path)
    folds = fold_rows_to_splits(fold_summary)
    sensors = sorted(clean_predictions["target_sensor"].astype(str).unique().tolist())

    print("Sampling global pressure anomaly specifications...")
    specs = build_global_specs(clean_predictions, sensors, rng)
    specs.to_csv(os.path.join(OUTPUT_DIR, "global_injection_specs.csv"), index=False)

    print("Evaluating global residual detector on injected residual traces...")
    details, scores = evaluate_global_events(specs, clean_predictions, pressure_raw, folds, sensors)
    details.to_csv(os.path.join(OUTPUT_DIR, "global_detector_injection_metrics_by_event.csv"), index=False)
    scores.to_csv(os.path.join(OUTPUT_DIR, "global_detector_injection_scores.csv"), index=False)

    summary = aggregate_metrics_from_details(details)
    summary.to_csv(os.path.join(OUTPUT_DIR, "global_detector_metrics_summary.csv"), index=False)

    table_by_type = summary[summary["anomaly_type"] != "ALL"].copy() if not summary.empty else pd.DataFrame()
    table_overall = summary[(summary["anomaly_group"] == "ALL") & (summary["anomaly_type"] == "ALL")].copy() if not summary.empty else pd.DataFrame()
    table_by_type.to_csv(os.path.join(OUTPUT_DIR, "table_global_metrics_by_anomaly_type.csv"), index=False)
    table_overall.to_csv(os.path.join(OUTPUT_DIR, "table_global_metrics_overall.csv"), index=False)

    run_summary = {
        "experiment_name": "phase4a_global_residual_synthetic_anomaly_evaluation",
        "random_seed": RANDOM_SEED,
        "n_events_per_type": N_EVENTS_PER_TYPE,
        "anomaly_types": GLOBAL_ANOMALY_TYPES,
        "formal_stl_semantics": {
            "hard_violation": "x(t) > tau_hard",
            "mean_violation": "m(t) > tau_mean, where m(t) is the causal rolling mean of x",
            "persistence_violation": "p(t) > rho, where p(t) is the causal rolling exceedance fraction",
            "candidate_formula": "hard_violation OR (mean_violation AND persistence_violation)",
            "final_alarm": "candidate formula must hold for at least two consecutive timestamps",
        },
        "detector": (
            "Mahalanobis residual score followed by seasonal-trend decomposition, "
            "robust residual z-score normalisation, and formal Signal Temporal "
            "Logic monitoring over hard, rolling-mean, and persistence violation formulae"
        ),
        "important_caveat": (
            "This script injects anomalies into the selected Phase 2 prediction trace y_true and residuals. "
            "It does not refit the Phase 2 predictors. The STL monitor evaluates detector alarms "
            "on the resulting residual score trace."
        ),
        "outputs": {
            "injection_specs": os.path.join(OUTPUT_DIR, "global_injection_specs.csv"),
            "event_metrics": os.path.join(OUTPUT_DIR, "global_detector_injection_metrics_by_event.csv"),
            "scores": os.path.join(OUTPUT_DIR, "global_detector_injection_scores.csv"),
            "summary": os.path.join(OUTPUT_DIR, "global_detector_metrics_summary.csv"),
            "table_by_type": os.path.join(OUTPUT_DIR, "table_global_metrics_by_anomaly_type.csv"),
            "table_overall": os.path.join(OUTPUT_DIR, "table_global_metrics_overall.csv"),
        },
    }
    save_json(run_summary, os.path.join(OUTPUT_DIR, "run_summary.json"))

    print("\nDone.")
    print(f"Outputs saved to: {os.path.abspath(OUTPUT_DIR)}")
    print("\nMain report tables:")
    print("- table_global_metrics_by_anomaly_type.csv")
    print("- table_global_metrics_overall.csv")
    if not summary.empty:
        cols = ["detector", "anomaly_type", "anomaly_group", "precision", "recall", "f1", "fpr", "n_injections"]
        print("\nSummary preview:")
        print(summary[cols].sort_values(["anomaly_group", "anomaly_type"]).to_string(index=False))


if __name__ == "__main__":
    main()
