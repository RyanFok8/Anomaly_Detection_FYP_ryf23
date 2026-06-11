"""
Phase 4B: Synthetic structural anomaly injection/evaluation for the
structural graph-drift detector, with corrected window labelling and a
gated formal-STL alarm.

1. Three-zone window labelling.
   Windows whose overlap with the injected interval is in (0, POSITIVE_OVERLAP)
   genuinely contain corrupted data but were previously labelled NEGATIVE,
   so correct detections on them were counted as false positives. They are
   now labelled AMBIGUOUS and excluded from window-level metrics. This is
   standard practice for interval-based anomaly evaluation: a partially
   anomalous window is neither a clean negative nor a full positive.

2. Gated alarm formula.
   The previous candidate formula

       psi = psi_hard OR (psi_mean AND psi_persist)

   could fire on clean windows immediately AFTER an event, because the causal
   rolling mean m(t) and exceedance fraction p(t) still include the event
   windows. The final alarm is now

       psi_gated = (x(t) > tau_base) AND [psi_hard OR (psi_mean AND psi_persist)]

   followed by the same two-consecutive-window run confirmation. Since the
   injected-vs-clean delta score is exactly zero on untouched windows
   (the window-graph Lasso is deterministic), the gate removes post-event
   alarm smearing without affecting in-event recall.

3. Contamination buffer.
   pressure.diff() at the first timestamp after the injected interval is
   computed against the last injected value, so a window starting exactly at
   the event end is slightly contaminated. A one-step buffer is added when
   deciding which windows count as contaminated/ambiguous.

Expected prerequisites:
    python phase1_rolling_structure_learning.py
    python phase2_rolling_graph_prediction.py
    phase3_monitor_residuals_and_structure_formal_stl.py importable.
"""

from __future__ import annotations

import json
import os
import shutil
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from phase3_monitor_residuals_and_structure_formal_stl import (
    FOLD_SUMMARY_FILE,
    PREDICTION_DIR,
    PREDICTIONS_FILE,
    PRESSURE_RAW_FILE,
    STRUCTURE_DIR,
    STRUCTURAL_STEP_HOURS,
    STRUCTURAL_WINDOW_HOURS,
    FoldSplit,
    apply_stl_monitor,
    binary_metrics,
    compute_structural_scores_for_split,
    confirm_alarm_runs,
    edge_list_to_adjacency,
    fit_structural_calibration,
    fold_rows_to_splits,
    load_fold_edge_list,
    load_fold_summary,
    load_predictions,
    read_time_indexed_csv,
)

warnings.filterwarnings("ignore")

# Configuration
OUTPUT_DIR = "./output/synthetic_structural_graph_drift_evaluation"
RESET_OUTPUT_DIR = True

RANDOM_SEED = 123

N_EVENTS_PER_TYPE = 20

# 96 timestamps = 24 hours for 15-minute data.
STRUCTURAL_DURATION_STEPS_RANGE = (96, 192)

AFFECTED_STRUCT_SENSOR_RANGE = (7, 10)

TELEMETRY_DELAY_STEPS_RANGE = (24, 28)
PARENT_NOISE_ALPHA_RANGE = (6.0, 10.0)

STRUCTURAL_ANOMALY_TYPES = [
    "delayed_parent",
    "parent_substitution",
    "parent_noise",
]

# A window is POSITIVE if at least this fraction of it overlaps the
# injected interval.
POSITIVE_OVERLAP_FRACTION = 0.50

# A window is CONTAMINATED if it overlaps the injected interval (plus a
# small buffer for the diff boundary effect) at all. Contaminated but
# non-positive windows are AMBIGUOUS and excluded from window metrics.
CONTAMINATION_BUFFER_MINUTES = 15

# Alarm gating
# Require the CURRENT window's delta score to exceed the base threshold
# before any alarm (hard or mean+persistence) is allowed to fire.
GATE_ALARMS_ON_CURRENT_EXCEEDANCE = True
ALARM_MIN_RUN_LENGTH = 2

# Delta thresholds
# Clean injected-vs-clean deltas are exactly zero on untouched windows,
# so these thresholds only need to sit above numerical noise while staying
# far below injected drift. Calibrated as multiples of the clean test
# structural-score dispersion, as before.
DELTA_EPS_SIGMA_FRACTION = 0.20
DELTA_BASE_MULT = 1.0
DELTA_MEAN_MULT = 1.5
DELTA_HARD_MULT = 2.0

# Cached fold context
@dataclass
class StructuralFoldContext:
    fold: FoldSplit
    baseline_A: pd.DataFrame
    clean_test_scores: pd.DataFrame

    hard_threshold: float
    mean_threshold: float
    base_threshold: float
    stl_window_windows: int
    persistence_fraction: float

    delta_hard_threshold: float
    delta_mean_threshold: float
    delta_base_threshold: float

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
    sub = predictions[
        (predictions["fold_id"].astype(int) == int(fold_id))
        & (predictions["split"].astype(str) == "test")
    ]
    return pd.DatetimeIndex(sorted(pd.to_datetime(sub["timestamp"]).unique()))


def get_train_sensor_std(
    pressure_raw: pd.DataFrame,
    fold: FoldSplit,
    sensors: List[str],
) -> Dict[str, float]:
    train = pressure_raw[
        (pressure_raw.index >= fold.train_start)
        & (pressure_raw.index <= fold.train_end)
    ]
    std = train.reindex(columns=sensors).std().replace(0, np.nan)
    fallback = pressure_raw.reindex(columns=sensors).std().median()
    std = std.fillna(fallback if np.isfinite(fallback) else 1e-4)
    return {str(k): float(v) for k, v in std.items()}


def sample_event_window(
    timestamps: pd.DatetimeIndex,
    duration_range: Tuple[int, int],
    rng: np.random.Generator,
) -> Tuple[pd.Timestamp, pd.Timestamp]:
    n = len(timestamps)
    min_d, max_d = duration_range
    duration = int(rng.integers(min_d, max_d + 1))

    if n <= duration + 2:
        raise ValueError(
            f"Test split too short for requested injection duration: "
            f"n={n}, duration={duration}"
        )

    start_pos = int(rng.integers(0, n - duration - 1))
    return pd.Timestamp(timestamps[start_pos]), pd.Timestamp(timestamps[start_pos + duration])


def get_usable_fold_ids(
    clean_predictions: pd.DataFrame,
    folds: List[FoldSplit],
) -> List[int]:
    prediction_test_fold_ids = set(
        clean_predictions.loc[
            clean_predictions["split"].astype(str) == "test", "fold_id"
        ].astype(int).unique().tolist()
    )
    summary_fold_ids = set(int(f.fold_id) for f in folds)

    edge_fold_ids = set()
    for fold_id in summary_fold_ids:
        edge_path = os.path.join(
            STRUCTURE_DIR, "folds", f"fold_{fold_id:02d}", "edge_list.csv"
        )
        if os.path.exists(edge_path):
            edge_fold_ids.add(int(fold_id))

    usable = sorted(prediction_test_fold_ids & summary_fold_ids & edge_fold_ids)

    print("Prediction test fold IDs:", sorted(prediction_test_fold_ids))
    print("Fold summary IDs:", sorted(summary_fold_ids))
    print("Edge-list fold IDs:", sorted(edge_fold_ids))
    print("Usable fold IDs:", usable)

    if not usable:
        raise RuntimeError(
            "No usable folds found. Fold IDs are misaligned between "
            "predictions_selected_config.csv, fold_summary.csv, and "
            "output/structure_learning/folds/fold_XX/edge_list.csv."
        )
    return usable


def choose_structural_sensors_from_edges(
    fold_id: int,
    sensors: List[str],
    rng: np.random.Generator,
    n_sensors: int,
) -> List[str]:
    edge_path = os.path.join(
        STRUCTURE_DIR, "folds", f"fold_{fold_id:02d}", "edge_list.csv"
    )

    if not os.path.exists(edge_path):
        return rng.choice(sensors, size=n_sensors, replace=False).astype(str).tolist()

    edges = pd.read_csv(edge_path)
    if edges.empty or not {"source", "target"}.issubset(edges.columns):
        return rng.choice(sensors, size=n_sensors, replace=False).astype(str).tolist()

    edges["source"] = edges["source"].astype(str)
    edges["target"] = edges["target"].astype(str)

    if "abs_weight" in edges.columns:
        edges["abs_weight"] = pd.to_numeric(edges["abs_weight"], errors="coerce").fillna(0.0)
    else:
        edges["abs_weight"] = 1.0

    if "feature_type" in edges.columns:
        edges = edges[edges["feature_type"].astype(str) == "lagged_pressure"].copy()
    if "is_self_edge" in edges.columns:
        edges = edges[~edges["is_self_edge"].astype(bool)].copy()

    importance = (
        edges[["source", "abs_weight"]]
        .rename(columns={"source": "sensor"})
        .groupby("sensor", as_index=False)["abs_weight"]
        .sum()
        .sort_values("abs_weight", ascending=False)
    )

    top = (
        importance[importance["sensor"].isin(sensors)]["sensor"]
        .head(max(10, n_sensors))
        .astype(str)
        .tolist()
    )

    if len(top) >= n_sensors:
        return rng.choice(top, size=n_sensors, replace=False).astype(str).tolist()

    extra = [s for s in sensors if s not in top]
    if extra:
        top += rng.choice(
            extra, size=min(n_sensors - len(top), len(extra)), replace=False
        ).astype(str).tolist()

    return top[:n_sensors]

# Specification sampling
def build_structural_specs(
    predictions: pd.DataFrame,
    sensors: List[str],
    rng: np.random.Generator,
    valid_fold_ids: List[int],
) -> pd.DataFrame:
    rows = []
    injection_id = 0

    for anomaly_type in STRUCTURAL_ANOMALY_TYPES:
        for _ in range(N_EVENTS_PER_TYPE):
            fold_id = int(rng.choice(valid_fold_ids))

            test_ts = get_test_timestamps_for_fold(predictions, fold_id)
            start, end = sample_event_window(
                test_ts, STRUCTURAL_DURATION_STEPS_RANGE, rng
            )

            min_s, max_s = AFFECTED_STRUCT_SENSOR_RANGE
            n_sensors = int(rng.integers(min_s, max_s + 1))
            n_sensors = min(n_sensors, len(sensors))

            affected = choose_structural_sensors_from_edges(
                fold_id=fold_id, sensors=sensors, rng=rng, n_sensors=n_sensors
            )

            if anomaly_type == "delayed_parent":
                params = {
                    "delay_steps": int(rng.integers(
                        TELEMETRY_DELAY_STEPS_RANGE[0],
                        TELEMETRY_DELAY_STEPS_RANGE[1] + 1,
                    ))
                }
            elif anomaly_type == "parent_substitution":
                replacement_pool = [s for s in sensors if s not in affected]
                replacement = str(rng.choice(replacement_pool if replacement_pool else sensors))
                params = {"replacement_sensor": replacement}
            elif anomaly_type == "parent_noise":
                params = {
                    "alpha": float(rng.uniform(
                        PARENT_NOISE_ALPHA_RANGE[0], PARENT_NOISE_ALPHA_RANGE[1]
                    ))
                }
            else:
                raise ValueError(f"Unknown structural anomaly type: {anomaly_type}")

            rows.append({
                "injection_id": injection_id,
                "fold_id": fold_id,
                "anomaly_type": anomaly_type,
                "anomaly_group": "structural",
                "start": start,
                "end": end,
                "affected_sensors": ",".join(affected),
                "parameters_json": json.dumps(params),
            })
            injection_id += 1

    return pd.DataFrame(rows)

# Injection into raw pressure
def inject_into_pressure_raw(
    pressure_raw: pd.DataFrame,
    spec: pd.Series,
    sensor_std: Dict[str, float],
) -> pd.DataFrame:
    out = pressure_raw.copy()

    start = pd.Timestamp(spec["start"])
    end = pd.Timestamp(spec["end"])
    affected = [s for s in str(spec["affected_sensors"]).split(",") if s]
    params = json.loads(spec["parameters_json"])

    idx = out.index[(out.index >= start) & (out.index < end)]
    if len(idx) == 0:
        return out

    anomaly_type = str(spec["anomaly_type"])

    if anomaly_type == "delayed_parent":
        delay_steps = int(params["delay_steps"])
        for sensor in affected:
            if sensor not in out.columns:
                continue
            delayed_values = out[sensor].shift(delay_steps).reindex(idx)
            out.loc[idx, sensor] = delayed_values.fillna(out.loc[idx, sensor])

    elif anomaly_type == "parent_substitution":
        replacement = str(params["replacement_sensor"])
        if replacement in out.columns:
            for sensor in affected:
                if sensor in out.columns:
                    out.loc[idx, sensor] = out.loc[idx, replacement]

    elif anomaly_type == "parent_noise":
        alpha = float(params["alpha"])
        local_rng = np.random.default_rng(int(spec["injection_id"]) + 54321)
        for sensor in affected:
            if sensor not in out.columns:
                continue
            scale = sensor_std.get(sensor, np.nan)
            if not np.isfinite(scale) or scale <= 0:
                scale = 1e-4
            noise = local_rng.normal(loc=0.0, scale=alpha * scale, size=len(idx))
            out.loc[idx, sensor] = out.loc[idx, sensor].to_numpy() + noise

    else:
        raise ValueError(f"Unsupported structural anomaly type: {anomaly_type}")

    return out

# Structural monitor caching and scoring
def fit_delta_calibration(clean_test_scores: pd.DataFrame) -> Dict[str, float]:
    if clean_test_scores.empty:
        return {
            "delta_hard_threshold": float("inf"),
            "delta_mean_threshold": float("inf"),
            "delta_base_threshold": float("inf"),
        }

    normal = (
        clean_test_scores["structural_frobenius"]
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    if normal.empty:
        eps = 1e-6
    else:
        eps = max(1e-6, DELTA_EPS_SIGMA_FRACTION * float(normal.std(ddof=0)))

    return {
        "delta_hard_threshold": DELTA_HARD_MULT * eps,
        "delta_mean_threshold": DELTA_MEAN_MULT * eps,
        "delta_base_threshold": DELTA_BASE_MULT * eps,
    }


def build_fold_contexts(
    pressure_raw: pd.DataFrame,
    folds: List[FoldSplit],
    sensors: List[str],
    valid_fold_ids: List[int],
) -> Dict[int, StructuralFoldContext]:
    pressure_diff = pressure_raw.diff().dropna()
    contexts: Dict[int, StructuralFoldContext] = {}
    valid_fold_id_set = set(int(x) for x in valid_fold_ids)

    for fold in folds:
        fold_id = int(fold.fold_id)
        if fold_id not in valid_fold_id_set:
            continue

        print(f"Calibrating structural detector for fold {fold_id}...")

        baseline_edges = load_fold_edge_list(fold_id, STRUCTURE_DIR)
        baseline_A = edge_list_to_adjacency(baseline_edges, sensors)

        val_scores = compute_structural_scores_for_split(
            pressure_diff=pressure_diff,
            baseline_A=baseline_A,
            split_start=fold.val_start,
            split_end=fold.val_end,
            fold_id=fold_id,
            split="validation",
            window_hours=STRUCTURAL_WINDOW_HOURS,
            step_hours=STRUCTURAL_STEP_HOURS,
        )
        calib = fit_structural_calibration(val_scores, fold_id)

        clean_test_scores = compute_structural_scores_for_split(
            pressure_diff=pressure_diff,
            baseline_A=baseline_A,
            split_start=fold.test_start,
            split_end=fold.test_end,
            fold_id=fold_id,
            split="test",
            window_hours=STRUCTURAL_WINDOW_HOURS,
            step_hours=STRUCTURAL_STEP_HOURS,
        )

        delta_calib = fit_delta_calibration(clean_test_scores)

        contexts[fold_id] = StructuralFoldContext(
            fold=fold,
            baseline_A=baseline_A,
            clean_test_scores=clean_test_scores,
            hard_threshold=calib.hard_threshold,
            mean_threshold=calib.mean_threshold,
            base_threshold=calib.base_threshold,
            stl_window_windows=calib.stl_window_windows,
            persistence_fraction=calib.persistence_fraction,
            delta_hard_threshold=delta_calib["delta_hard_threshold"],
            delta_mean_threshold=delta_calib["delta_mean_threshold"],
            delta_base_threshold=delta_calib["delta_base_threshold"],
        )

    missing = sorted(valid_fold_id_set - set(contexts.keys()))
    if missing:
        print("WARNING: Failed to build structural contexts for folds:", missing)

    return contexts


def add_delta_scores(
    injected_scores: pd.DataFrame,
    clean_scores: pd.DataFrame,
) -> pd.DataFrame:
    if injected_scores.empty:
        return injected_scores.copy()

    key = ["fold_id", "window_start", "window_end"]

    clean = clean_scores[
        key + ["structural_frobenius", "structural_jaccard", "n_window_edges"]
    ].copy()
    clean = clean.rename(columns={
        "structural_frobenius": "clean_structural_frobenius",
        "structural_jaccard": "clean_structural_jaccard",
        "n_window_edges": "clean_n_window_edges",
    })

    out = injected_scores.merge(clean, on=key, how="left")

    out["delta_structural_frobenius"] = (
        out["structural_frobenius"] - out["clean_structural_frobenius"]
    )
    out["abs_delta_structural_frobenius"] = out["delta_structural_frobenius"].abs()

    out["delta_structural_jaccard"] = (
        out["structural_jaccard"] - out["clean_structural_jaccard"]
    )
    out["abs_delta_structural_jaccard"] = out["delta_structural_jaccard"].abs()

    out["delta_n_window_edges"] = out["n_window_edges"] - out["clean_n_window_edges"]
    out["abs_delta_n_window_edges"] = out["delta_n_window_edges"].abs()

    out["abs_delta_structural_frobenius"] = (
        out["abs_delta_structural_frobenius"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    return out


def apply_structural_monitor_gated(
    scores: pd.DataFrame,
    ctx: StructuralFoldContext,
    score_col: str = "abs_delta_structural_frobenius",
) -> pd.DataFrame:
    """
    Apply the Phase 3 formal-STL monitor with delta thresholds, then gate the
    candidate formula on current-window base exceedance before run
    confirmation:

        psi_gated(t) = (x(t) > tau_base)
                       AND [ (x(t) > tau_hard)
                             OR (m(t) > tau_mean AND p(t) > rho) ]

        alarm(t)     = psi_gated holds on a run of >= ALARM_MIN_RUN_LENGTH

    The gate prevents the causal rolling mean m(t) and exceedance fraction
    p(t), which still include event windows, from raising alarms on clean
    windows immediately after an event.
    """
    if scores.empty:
        return scores.copy()

    monitored = apply_stl_monitor(
        scores=scores,
        score_col=score_col,
        hard_threshold=ctx.delta_hard_threshold,
        mean_threshold=ctx.delta_mean_threshold,
        base_threshold=ctx.delta_base_threshold,
        window=ctx.stl_window_windows,
        persistence_fraction=ctx.persistence_fraction,
        require_consecutive=False,
    )

    candidate = monitored["candidate_alarm"].to_numpy(dtype=bool)

    if GATE_ALARMS_ON_CURRENT_EXCEEDANCE:
        gate = monitored["base_exceedance"].to_numpy(dtype=bool)
        candidate = candidate & gate

    monitored["gated_candidate_alarm"] = candidate
    monitored["stl_alarm"] = confirm_alarm_runs(
        candidate, min_run_length=ALARM_MIN_RUN_LENGTH
    )

    return monitored.rename(columns={
        "hard_alarm": "struct_hard_alarm",
        "mean_alarm": "struct_mean_alarm",
        "persistence_alarm": "struct_persistence_alarm",
        "stl_alarm": "struct_alarm",
        "rolling_mean_score": "struct_rolling_mean_score",
        "base_exceedance": "struct_base_exceedance",
        "rolling_exceedance_fraction": "struct_rolling_exceedance_fraction",
        "stl_robustness_proxy": "struct_robustness_proxy",
    })


def score_structural_for_injected_pressure(
    injected_raw: pd.DataFrame,
    ctx: StructuralFoldContext,
) -> pd.DataFrame:
    injected_diff = injected_raw.diff().dropna()
    fold = ctx.fold

    injected_scores = compute_structural_scores_for_split(
        pressure_diff=injected_diff,
        baseline_A=ctx.baseline_A,
        split_start=fold.test_start,
        split_end=fold.test_end,
        fold_id=int(fold.fold_id),
        split="test",
        window_hours=STRUCTURAL_WINDOW_HOURS,
        step_hours=STRUCTURAL_STEP_HOURS,
    )

    if injected_scores.empty:
        return injected_scores

    delta_scores = add_delta_scores(
        injected_scores=injected_scores,
        clean_scores=ctx.clean_test_scores,
    )

    return apply_structural_monitor_gated(
        scores=delta_scores,
        ctx=ctx,
        score_col="abs_delta_structural_frobenius",
    )

# Three-zone window labelling
def structural_window_labels(
    struct_scores: pd.DataFrame,
    spec: pd.Series,
    positive_overlap_fraction: float = POSITIVE_OVERLAP_FRACTION,
    contamination_buffer_minutes: int = CONTAMINATION_BUFFER_MINUTES,
) -> pd.DataFrame:
    """
    Three-zone labelling of graph-estimation windows:

        POSITIVE   overlap_fraction >= positive_overlap_fraction
        AMBIGUOUS  0 < contaminated overlap, but not positive
        NEGATIVE   no contaminated overlap at all

    Ambiguous windows genuinely contain injected data, so detector alarms on
    them are neither false positives nor required detections. They are
    flagged with evaluable=False and excluded from window-level metrics.

    The contamination interval is [start, end + buffer): pressure.diff() at
    the first timestamp after the event uses the last injected value, so the
    following window is slightly contaminated even though the event has ended.
    """
    start = pd.Timestamp(spec["start"])
    end = pd.Timestamp(spec["end"])
    contam_end = end + pd.Timedelta(minutes=contamination_buffer_minutes)

    out = struct_scores.copy()
    if out.empty:
        out["overlap_fraction"] = []
        out["contaminated"] = []
        out["label"] = []
        out["ambiguous"] = []
        out["evaluable"] = []
        return out

    window_start = pd.to_datetime(out["window_start"])
    window_end = pd.to_datetime(out["window_end"])

    # Overlap with the strict injected interval [start, end).
    # Use elementwise clip rather than np.maximum/np.minimum: the latter
    # dispatches into pandas' datetime ufunc machinery and is not reliable
    # across pandas/numpy versions for a Series-vs-scalar Timestamp compare.
    overlap_start = window_start.clip(lower=start)
    overlap_end = window_end.clip(upper=end)
    overlap_seconds = (
        (overlap_end - overlap_start).dt.total_seconds().clip(lower=0.0)
    )

    window_seconds = (window_end - window_start).dt.total_seconds().replace(0, np.nan)
    out["overlap_fraction"] = (overlap_seconds / window_seconds).fillna(0.0)

    # Contamination with the buffered interval [start, contam_end).
    contam_overlap_start = window_start.clip(lower=start)
    contam_overlap_end = window_end.clip(upper=contam_end)
    contam_seconds = (
        (contam_overlap_end - contam_overlap_start).dt.total_seconds().clip(lower=0.0)
    )
    out["contaminated"] = contam_seconds > 0.0

    out["label"] = out["overlap_fraction"] >= positive_overlap_fraction
    out["ambiguous"] = out["contaminated"] & ~out["label"]
    out["evaluable"] = ~out["ambiguous"]

    return out

# Evaluation
def event_level_metrics(
    labelled_evaluable: pd.DataFrame,
    alarm_col: str = "struct_alarm",
) -> Dict[str, float]:
    if labelled_evaluable.empty or "label" not in labelled_evaluable.columns:
        return {
            "event_detected": 0,
            "false_positive_windows": 0,
            "detection_delay_windows": np.nan,
        }

    labels = labelled_evaluable["label"].to_numpy(dtype=bool)
    alarms = labelled_evaluable[alarm_col].to_numpy(dtype=bool)

    positive_idx = np.where(labels)[0]

    if len(positive_idx) == 0:
        return {
            "event_detected": 0,
            "false_positive_windows": int(np.sum(alarms)),
            "detection_delay_windows": np.nan,
        }

    first_pos = int(positive_idx.min())
    event_alarm_idx = np.where(alarms & labels)[0]
    detected = len(event_alarm_idx) > 0
    delay = int(event_alarm_idx.min() - first_pos) if detected else np.nan
    false_positive_windows = int(np.sum(alarms & ~labels))

    return {
        "event_detected": int(detected),
        "false_positive_windows": false_positive_windows,
        "detection_delay_windows": delay,
    }


def evaluate_structural_events(
    specs: pd.DataFrame,
    pressure_raw: pd.DataFrame,
    contexts: Dict[int, StructuralFoldContext],
    sensors: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    detail_rows = []
    score_frames = []

    for i, r in enumerate(specs.itertuples(index=False), start=1):
        spec = pd.Series(r._asdict())
        fold_id = int(spec["fold_id"])

        if fold_id not in contexts:
            print(
                f"Skipping injection_id={int(spec['injection_id'])}: "
                f"fold_id={fold_id} has no cached structural context."
            )
            continue

        ctx = contexts[fold_id]
        sensor_std = get_train_sensor_std(pressure_raw, ctx.fold, sensors)

        print(
            f"[{i}/{len(specs)}] Evaluating {spec['anomaly_type']} "
            f"in fold {fold_id}, injection_id={int(spec['injection_id'])}..."
        )

        injected_raw = inject_into_pressure_raw(
            pressure_raw=pressure_raw, spec=spec, sensor_std=sensor_std
        )

        struct_scores = score_structural_for_injected_pressure(
            injected_raw=injected_raw, ctx=ctx
        )

        if struct_scores.empty:
            print(f"  No structural scores for injection_id={int(spec['injection_id'])}.")
            continue

        labelled = structural_window_labels(struct_scores, spec)
        labelled["injection_id"] = int(spec["injection_id"])
        labelled["anomaly_type"] = str(spec["anomaly_type"])
        labelled["anomaly_group"] = str(spec["anomaly_group"])

        score_frames.append(labelled)

        evaluable = labelled[labelled["evaluable"]].copy()
        n_ambiguous = int(labelled["ambiguous"].sum())

        if evaluable.empty:
            print(f"  No evaluable windows for injection_id={int(spec['injection_id'])}.")
            continue

        m = binary_metrics(
            evaluable["label"].values, evaluable["struct_alarm"].values
        )
        em = event_level_metrics(evaluable, alarm_col="struct_alarm")

        detail_rows.append({
            "injection_id": int(spec["injection_id"]),
            "fold_id": fold_id,
            "anomaly_type": str(spec["anomaly_type"]),
            "anomaly_group": str(spec["anomaly_group"]),
            "detector": "structural_graph_drift_delta_gated",
            "n_windows_total": int(len(labelled)),
            "n_windows_ambiguous_excluded": n_ambiguous,
            "n_windows_evaluable": int(len(evaluable)),
            **m,
            **em,
        })

    score_df = pd.concat(score_frames, ignore_index=True) if score_frames else pd.DataFrame()
    return pd.DataFrame(detail_rows), score_df


def aggregate_metrics_from_details(details: pd.DataFrame) -> pd.DataFrame:
    if details.empty:
        return pd.DataFrame()

    rows = []

    for group_cols in [
        ["detector", "anomaly_type"],
        ["detector", "anomaly_group"],
        ["detector"],
    ]:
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
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall)
                else 0.0
            )
            fpr = fp / (fp + tn) if (fp + tn) else 0.0

            event_detection_rate = (
                float(g["event_detected"].mean())
                if "event_detected" in g.columns and len(g) > 0
                else np.nan
            )
            mean_detection_delay_windows = (
                float(g["detection_delay_windows"].dropna().mean())
                if (
                    "detection_delay_windows" in g.columns
                    and g["detection_delay_windows"].notna().any()
                )
                else np.nan
            )
            mean_false_positive_windows = (
                float(g["false_positive_windows"].mean())
                if "false_positive_windows" in g.columns and len(g) > 0
                else np.nan
            )
            mean_ambiguous_excluded = (
                float(g["n_windows_ambiguous_excluded"].mean())
                if "n_windows_ambiguous_excluded" in g.columns and len(g) > 0
                else np.nan
            )

            row.update({
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "fpr": fpr,
                "event_detection_rate": event_detection_rate,
                "mean_detection_delay_windows": mean_detection_delay_windows,
                "mean_false_positive_windows": mean_false_positive_windows,
                "mean_ambiguous_windows_excluded": mean_ambiguous_excluded,
                "n_injections": int(g["injection_id"].nunique()),
            })

            if "anomaly_type" not in row:
                row["anomaly_type"] = "ALL"
            if "anomaly_group" not in row:
                row["anomaly_group"] = "ALL"

            rows.append(row)

    return pd.DataFrame(rows)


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

    valid_fold_ids = get_usable_fold_ids(clean_predictions, folds)

    print("Sampling structural anomaly specifications...")
    specs = build_structural_specs(
        predictions=clean_predictions,
        sensors=sensors,
        rng=rng,
        valid_fold_ids=valid_fold_ids,
    )
    specs.to_csv(os.path.join(OUTPUT_DIR, "structural_injection_specs.csv"), index=False)

    print("Precomputing fold structural baselines, thresholds, and clean test scores...")
    contexts = build_fold_contexts(
        pressure_raw=pressure_raw,
        folds=folds,
        sensors=sensors,
        valid_fold_ids=valid_fold_ids,
    )

    print("Available context fold IDs:", sorted(contexts.keys()))
    print("Requested injection fold IDs:", sorted(specs["fold_id"].astype(int).unique().tolist()))

    missing_context_folds = sorted(
        set(specs["fold_id"].astype(int).unique().tolist()) - set(contexts.keys())
    )
    if missing_context_folds:
        print("WARNING: Some sampled folds have no cached structural context:")
        print(missing_context_folds)
        specs = specs[specs["fold_id"].astype(int).isin(contexts.keys())].copy()
        if specs.empty:
            raise RuntimeError(
                "No injection specs remain after filtering to folds with cached contexts."
            )

    print("Evaluating structural graph-drift detector on injected pressure traces...")
    details, scores = evaluate_structural_events(
        specs=specs,
        pressure_raw=pressure_raw,
        contexts=contexts,
        sensors=sensors,
    )

    details.to_csv(
        os.path.join(OUTPUT_DIR, "structural_detector_injection_metrics_by_event.csv"),
        index=False,
    )
    scores.to_csv(
        os.path.join(OUTPUT_DIR, "structural_detector_injection_scores.csv"),
        index=False,
    )

    summary = aggregate_metrics_from_details(details)
    summary.to_csv(
        os.path.join(OUTPUT_DIR, "structural_detector_metrics_summary.csv"),
        index=False,
    )

    table_by_type = (
        summary[summary["anomaly_type"] != "ALL"].copy()
        if not summary.empty else pd.DataFrame()
    )
    table_overall = (
        summary[
            (summary["anomaly_group"] == "ALL") & (summary["anomaly_type"] == "ALL")
        ].copy()
        if not summary.empty else pd.DataFrame()
    )

    table_by_type.to_csv(
        os.path.join(OUTPUT_DIR, "table_structural_metrics_by_anomaly_type.csv"),
        index=False,
    )
    table_overall.to_csv(
        os.path.join(OUTPUT_DIR, "table_structural_metrics_overall.csv"),
        index=False,
    )

    run_summary = {
        "experiment_name": "phase4b_structural_graph_drift_synthetic_anomaly_evaluation_v2_gated_three_zone",
        "random_seed": RANDOM_SEED,
        "n_events_per_type": N_EVENTS_PER_TYPE,
        "anomaly_types": STRUCTURAL_ANOMALY_TYPES,
        "detector": (
            "sliding-window graph drift with injected-vs-clean delta scoring, "
            "current-window-gated formal STL alarm, and run confirmation"
        ),
        "formal_stl_semantics": {
            "gated_candidate_formula": (
                "(x > tau_base) AND [ (x > tau_hard) OR (m > tau_mean AND p > rho) ]"
            ),
            "final_alarm": (
                f"gated candidate must hold for at least {ALARM_MIN_RUN_LENGTH} "
                "consecutive windows"
            ),
            "gate_rationale": (
                "the causal rolling mean m and exceedance fraction p still include "
                "event windows after the event ends; gating on the current window's "
                "base exceedance prevents post-event alarm smearing"
            ),
        },
        "window_labelling": {
            "positive": f"overlap_fraction >= {POSITIVE_OVERLAP_FRACTION}",
            "ambiguous_excluded": (
                "windows overlapping the buffered injected interval but below the "
                "positive overlap threshold; these contain corrupted data and are "
                "neither clean negatives nor full positives, so they are excluded "
                "from window-level metrics"
            ),
            "negative": "windows with zero overlap with the buffered injected interval",
            "contamination_buffer_minutes": CONTAMINATION_BUFFER_MINUTES,
        },
        "structural_window_hours": STRUCTURAL_WINDOW_HOURS,
        "structural_step_hours": STRUCTURAL_STEP_HOURS,
        "duration_steps_range": STRUCTURAL_DURATION_STEPS_RANGE,
        "affected_sensor_range": AFFECTED_STRUCT_SENSOR_RANGE,
        "delta_threshold_calibration": {
            "eps_sigma_fraction": DELTA_EPS_SIGMA_FRACTION,
            "base_mult": DELTA_BASE_MULT,
            "mean_mult": DELTA_MEAN_MULT,
            "hard_mult": DELTA_HARD_MULT,
        },
        "important_caveat": (
            "This script injects structural anomalies into pressure_raw and "
            "re-estimates test-window graphs for each injection. It subtracts the "
            "clean test-window structural score so that evaluation focuses on the "
            "additional graph drift caused by the injection. Windows partially "
            "overlapping the injected interval are excluded from window-level "
            "metrics as ambiguous, and the number excluded per event is reported."
        ),
        "outputs": {
            "injection_specs": os.path.join(OUTPUT_DIR, "structural_injection_specs.csv"),
            "event_metrics": os.path.join(OUTPUT_DIR, "structural_detector_injection_metrics_by_event.csv"),
            "scores": os.path.join(OUTPUT_DIR, "structural_detector_injection_scores.csv"),
            "summary": os.path.join(OUTPUT_DIR, "structural_detector_metrics_summary.csv"),
            "table_by_type": os.path.join(OUTPUT_DIR, "table_structural_metrics_by_anomaly_type.csv"),
            "table_overall": os.path.join(OUTPUT_DIR, "table_structural_metrics_overall.csv"),
        },
    }

    save_json(run_summary, os.path.join(OUTPUT_DIR, "run_summary.json"))

    print("\nDone.")
    print(f"Outputs saved to: {os.path.abspath(OUTPUT_DIR)}")
    print("\nMain report tables:")
    print("- table_structural_metrics_by_anomaly_type.csv")
    print("- table_structural_metrics_overall.csv")

    if not summary.empty:
        cols = [
            "detector",
            "anomaly_type",
            "anomaly_group",
            "precision",
            "recall",
            "f1",
            "fpr",
            "event_detection_rate",
            "mean_detection_delay_windows",
            "mean_false_positive_windows",
            "mean_ambiguous_windows_excluded",
            "n_injections",
        ]
        existing_cols = [c for c in cols if c in summary.columns]
        print("\nSummary preview:")
        print(
            summary[existing_cols]
            .sort_values(["anomaly_group", "anomaly_type"])
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()