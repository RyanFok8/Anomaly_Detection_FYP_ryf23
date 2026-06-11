"""
Phase 4C: Cross-detector complementarity evaluation.

Prerequisites (same as 4A/4B):
    phase1 ... structure_learning outputs
    phase2 ... predictions_selected_config.csv
    phase3 / 4a / 4b importable in the same directory.
"""

from __future__ import annotations

import json
import os
import shutil
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Phase 3 shared monitor / loaders
from phase3_monitor_residuals_and_structure_formal_stl import (
    FOLD_SUMMARY_FILE,
    PREDICTION_DIR,
    PREDICTIONS_FILE,
    PRESSURE_RAW_FILE,
    PRESSURE_TO_MBAR,
    STRUCTURE_DIR,
    FoldSplit,
    binary_metrics,
    fold_rows_to_splits,
    load_fold_summary,
    load_predictions,
    read_time_indexed_csv,
)

# Phase 4A: global injection + global detector scoring
import phase4a_global_residual_injection_eval_formal_stl as p4a
from phase4a_global_residual_injection_eval_formal_stl import (
    GLOBAL_ANOMALY_TYPES,
    build_global_specs,
    get_train_sensor_std as get_train_sensor_std_global,
    inject_into_predictions,
    score_global_for_injected_predictions,
    timestamp_labels_from_predictions,
)

# Phase 4B: structural injection + structural detector scoring
import phase4b_structural_graph_drift_injection_eval as p4b
from phase4b_structural_graph_drift_injection_eval import (
    STRUCTURAL_ANOMALY_TYPES,
    build_fold_contexts,
    build_structural_specs,
    event_level_metrics as struct_event_level_metrics,
    get_train_sensor_std as get_train_sensor_std_struct,
    get_usable_fold_ids,
    inject_into_pressure_raw,
    score_structural_for_injected_pressure,
    structural_window_labels,
)

# Configuration
OUTPUT_DIR = "./output/cross_detector_matrix"
RESET_OUTPUT_DIR = True

RANDOM_SEED = 123

# Events per anomaly TYPE for this sweep. Each family has 3 types, so the total
# is 3 * N_EVENTS_PER_TYPE per family. Kept modest because every structural
# scoring pass re-estimates window graphs; raise for tighter estimates.
N_EVENTS_PER_TYPE = 20

GLOBAL_FAMILY = "global"
STRUCTURAL_FAMILY = "structural"


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def reset_dir(path: str) -> None:
    if RESET_OUTPUT_DIR and os.path.exists(path):
        shutil.rmtree(path)
    ensure_dir(path)


def save_json(obj: Dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)

# Cross-injection: materialise one spec into BOTH representations
def global_spec_to_raw_injection(
    pressure_raw: pd.DataFrame,
    fold: FoldSplit,
    spec: pd.Series,
    sensor_std: Dict[str, float],
) -> pd.DataFrame:
    """Apply a GLOBAL anomaly spec to the raw-pressure matrix.

    Phase 4A injects global anomalies into the residual/prediction trace only.
    To let the STRUCTURAL detector see the same event, the identical magnitude
    profile is written onto raw pressure here. The delta formulas mirror
    phase4a.inject_into_predictions exactly, but target the raw matrix and the
    [start, end) interval over the test window.
    """
    import hashlib

    out = pressure_raw.copy()

    start = pd.Timestamp(spec["start"])
    end = pd.Timestamp(spec["end"])
    affected = [s for s in str(spec["affected_sensors"]).split(",") if s]
    params = json.loads(spec["parameters_json"])
    anomaly_type = str(spec["anomaly_type"])

    idx = out.index[(out.index >= start) & (out.index < end)]
    if len(idx) == 0:
        return out

    age_steps = ((idx - start) / pd.Timedelta(minutes=15)).astype(float).to_numpy()

    for sensor in affected:
        if sensor not in out.columns:
            continue
        std = sensor_std.get(sensor, np.nan)
        if not np.isfinite(std) or std <= 0:
            std = 1e-4

        if anomaly_type == "pressure_transient":
            alpha = float(params["alpha"])
            decay = float(params["decay"])
            delta = alpha * std * np.exp(-decay * age_steps)

        elif anomaly_type == "regional_pressure_depression":
            alpha = float(params["alpha"])
            duration_steps = max(1.0, (end - start) / pd.Timedelta(minutes=15))
            rise_steps = max(
                1.0,
                duration_steps * float(params.get("rise_fraction", 0.35)),
            )
            ramp = np.minimum(1.0, age_steps / rise_steps)
            w = 0.75 + 0.5 * (
                int(hashlib.md5(sensor.encode()).hexdigest(), 16) % 1000
            ) / 1000.0
            delta = -alpha * std * w * ramp

        elif anomaly_type == "common_mode_bias":
            alpha = float(params["alpha"])
            sign = 1.0 if (int(spec["injection_id"]) % 2 == 0) else -1.0
            delta = np.full(len(idx), sign * alpha * std, dtype=float)

        else:
            raise ValueError(f"Unknown global anomaly type: {anomaly_type}")

        out.loc[idx, sensor] = out.loc[idx, sensor].to_numpy() + delta

    return out


def structural_spec_to_residual_injection(
    clean_predictions: pd.DataFrame,
    injected_raw: pd.DataFrame,
    spec: pd.Series,
) -> pd.DataFrame:
    """Propagate a STRUCTURAL raw-pressure corruption into the residual trace.

    Phase 4B corrupts raw pressure only. To let the GLOBAL detector see the same
    event, the corrupted raw values are written into y_true for the affected
    sensors over the event interval, and residuals are recomputed against the
    frozen clean predictions (the Phase 4A convention: predictions are not
    re-fitted on corrupted inputs).
    """
    df = clean_predictions.copy()
    df["is_anomaly"] = False
    df["injection_id"] = int(spec["injection_id"])
    df["anomaly_type"] = str(spec["anomaly_type"])
    df["anomaly_group"] = str(spec["anomaly_group"])

    start = pd.Timestamp(spec["start"])
    end = pd.Timestamp(spec["end"])
    affected = [s for s in str(spec["affected_sensors"]).split(",") if s]
    fold_id = int(spec["fold_id"])

    sub_mask = (df["fold_id"] == fold_id) & (df["split"] == "test")
    df.loc[
        sub_mask & (df["timestamp"] >= start) & (df["timestamp"] < end),
        "is_anomaly",
    ] = True

    time_mask = (df["timestamp"] >= start) & (df["timestamp"] < end)
    sensor_mask = df["target_sensor"].astype(str).isin(affected)
    affected_mask = (sub_mask & time_mask & sensor_mask).to_numpy()

    if not affected_mask.any():
        return df

    # Look up the corrupted raw value at each (timestamp, sensor).
    ts = pd.to_datetime(df.loc[affected_mask, "timestamp"]).to_numpy()
    sensors = df.loc[affected_mask, "target_sensor"].astype(str).to_numpy()

    corrupted_vals = np.empty(len(ts), dtype=float)
    for i in range(len(ts)):
        try:
            corrupted_vals[i] = float(injected_raw.loc[ts[i], sensors[i]])
        except KeyError:
            corrupted_vals[i] = float(df.loc[affected_mask, "y_true_bar"].iloc[i])

    df.loc[affected_mask, "y_true_bar"] = corrupted_vals
    df.loc[affected_mask, "residual_bar"] = (
        df.loc[affected_mask, "y_true_bar"] - df.loc[affected_mask, "y_pred_bar"]
    )
    df.loc[affected_mask, "absolute_residual_bar"] = df.loc[
        affected_mask, "residual_bar"
    ].abs()
    df.loc[affected_mask, "absolute_residual_mbar"] = (
        df.loc[affected_mask, "absolute_residual_bar"] * PRESSURE_TO_MBAR
    )
    return df


# Run the GLOBAL detector on an arbitrary injected world
def run_global_detector(
    injected_predictions: pd.DataFrame,
    clean_predictions: pd.DataFrame,
    fold_id: int,
) -> Dict[str, float]:
    """Score the global residual detector; return timestamp + event metrics."""
    scores = score_global_for_injected_predictions(
        injected_predictions, clean_predictions, fold_id
    )
    labels = timestamp_labels_from_predictions(injected_predictions, fold_id)
    merged = scores.merge(labels, on="timestamp", how="left")
    merged["label"] = merged["label"].fillna(False).astype(bool)

    m = binary_metrics(merged["label"].values, merged["stl_alarm"].values)

    # Event-level: detected if any alarm coincides with a labelled timestamp.
    labelled = merged["label"].to_numpy(dtype=bool)
    alarms = merged["stl_alarm"].to_numpy(dtype=bool)
    detected = int(np.any(alarms & labelled))

    m["event_detected"] = detected
    return m

# Run the STRUCTURAL detector on an arbitrary injected raw matrix
def run_structural_detector(
    injected_raw: pd.DataFrame,
    ctx,
    spec: pd.Series,
) -> Dict[str, float]:
    """Score the structural graph-drift detector; return window + event metrics."""
    struct_scores = score_structural_for_injected_pressure(
        injected_raw=injected_raw, ctx=ctx
    )
    if struct_scores.empty:
        return {
            "tp": 0, "fp": 0, "tn": 0, "fn": 0,
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "fpr": 0.0,
            "event_detected": 0,
        }

    labelled = structural_window_labels(struct_scores, spec)
    evaluable = labelled[labelled["evaluable"]].copy()

    if evaluable.empty:
        return {
            "tp": 0, "fp": 0, "tn": 0, "fn": 0,
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "fpr": 0.0,
            "event_detected": 0,
        }

    m = binary_metrics(evaluable["label"].values, evaluable["struct_alarm"].values)
    em = struct_event_level_metrics(evaluable, alarm_col="struct_alarm")
    m["event_detected"] = int(em["event_detected"])
    return m

# Evaluate one cell of the matrix: (anomaly family) x (both detectors)
def evaluate_specs_both_detectors(
    specs: pd.DataFrame,
    pressure_raw: pd.DataFrame,
    clean_predictions: pd.DataFrame,
    contexts: Dict[int, object],
    folds_by_id: Dict[int, FoldSplit],
    sensors: List[str],
    family: str,
) -> pd.DataFrame:
    """For each spec, inject into both worlds and score both detectors."""
    rows = []

    for i, r in enumerate(specs.itertuples(index=False), start=1):
        spec = pd.Series(r._asdict())
        fold_id = int(spec["fold_id"])

        if fold_id not in contexts or fold_id not in folds_by_id:
            continue

        ctx = contexts[fold_id]
        fold = folds_by_id[fold_id]

        std_global = get_train_sensor_std_global(pressure_raw, fold, sensors)
        std_struct = get_train_sensor_std_struct(pressure_raw, fold, sensors)

        print(
            f"  [{family}] [{i}/{len(specs)}] {spec['anomaly_type']} "
            f"fold {fold_id} inj {int(spec['injection_id'])}"
        )

        # --- Build BOTH corrupted representations from this single spec ---
        if family == GLOBAL_FAMILY:
            # 4A path corrupts the residual trace.
            injected_predictions = inject_into_predictions(
                clean_predictions, fold, spec, std_global
            )
            # Mirror onto raw pressure so the structural detector can see it.
            injected_raw = global_spec_to_raw_injection(
                pressure_raw, fold, spec, std_global
            )
        else:  # STRUCTURAL_FAMILY
            # 4B path corrupts raw pressure.
            injected_raw = inject_into_pressure_raw(
                pressure_raw, spec, std_struct
            )
            # Propagate into residuals so the global detector can see it.
            injected_predictions = structural_spec_to_residual_injection(
                clean_predictions, injected_raw, spec
            )

        # --- Score BOTH detectors on the same event ---
        g = run_global_detector(injected_predictions, clean_predictions, fold_id)
        s = run_structural_detector(injected_raw, ctx, spec)

        base = {
            "injection_id": int(spec["injection_id"]),
            "fold_id": fold_id,
            "anomaly_family": family,
            "anomaly_type": str(spec["anomaly_type"]),
        }

        rows.append({**base, "detector": "global_residual", **g})
        rows.append({**base, "detector": "structural_graph_drift", **s})

    return pd.DataFrame(rows)


# Aggregate into the complementarity matrix
def build_matrix(details: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (event-detection matrix, full per-cell metric table)."""
    if details.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Event-detection-rate matrix: family x detector.
    matrix = (
        details
        .groupby(["anomaly_family", "detector"], as_index=False)
        .agg(
            n_injections=("injection_id", "nunique"),
            event_detection_rate=("event_detected", "mean"),
        )
    )
    matrix_wide = matrix.pivot(
        index="anomaly_family",
        columns="detector",
        values="event_detection_rate",
    )

    # Full per-cell metrics (micro-averaged counts).
    cell_rows = []
    for (fam, det), g in details.groupby(["anomaly_family", "detector"]):
        tp = int(g["tp"].sum())
        fp = int(g["fp"].sum())
        tn = int(g["tn"].sum())
        fn = int(g["fn"].sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        cell_rows.append({
            "anomaly_family": fam,
            "detector": det,
            "n_injections": int(g["injection_id"].nunique()),
            "event_detection_rate": float(g["event_detected"].mean()),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fpr": fpr,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        })

    return matrix_wide, pd.DataFrame(cell_rows)


def main() -> None:
    reset_dir(OUTPUT_DIR)
    rng = np.random.default_rng(RANDOM_SEED)

    # Override the per-type event count for this sweep.
    p4a.N_EVENTS_PER_TYPE = N_EVENTS_PER_TYPE
    p4b.N_EVENTS_PER_TYPE = N_EVENTS_PER_TYPE

    predictions_path = os.path.join(PREDICTION_DIR, PREDICTIONS_FILE)
    pressure_raw_path = os.path.join(STRUCTURE_DIR, PRESSURE_RAW_FILE)
    fold_summary_path = os.path.join(STRUCTURE_DIR, FOLD_SUMMARY_FILE)

    print("Loading clean predictions, pressure matrix, and folds...")
    clean_predictions = load_predictions(predictions_path)
    pressure_raw = read_time_indexed_csv(pressure_raw_path)
    fold_summary = load_fold_summary(fold_summary_path)
    folds = fold_rows_to_splits(fold_summary)
    folds_by_id = {int(f.fold_id): f for f in folds}
    sensors = sorted(clean_predictions["target_sensor"].astype(str).unique().tolist())

    valid_fold_ids = get_usable_fold_ids(clean_predictions, folds)

    print("Building structural fold contexts (baselines, thresholds, clean scores)...")
    contexts = build_fold_contexts(
        pressure_raw=pressure_raw,
        folds=folds,
        sensors=sensors,
        valid_fold_ids=valid_fold_ids,
    )

    # Sample specs for each family using the existing harnesses
    print("Sampling global anomaly specs...")
    global_specs = build_global_specs(clean_predictions, sensors, rng)
    global_specs = global_specs[
        global_specs["fold_id"].astype(int).isin(contexts.keys())
    ].copy()

    print("Sampling structural anomaly specs...")
    structural_specs = build_structural_specs(
        predictions=clean_predictions,
        sensors=sensors,
        rng=rng,
        valid_fold_ids=valid_fold_ids,
    )
    structural_specs = structural_specs[
        structural_specs["fold_id"].astype(int).isin(contexts.keys())
    ].copy()

    global_specs.to_csv(os.path.join(OUTPUT_DIR, "global_specs.csv"), index=False)
    structural_specs.to_csv(
        os.path.join(OUTPUT_DIR, "structural_specs.csv"), index=False
    )

    # Evaluate both families against both detectors
    print("\nEvaluating GLOBAL family against both detectors...")
    global_details = evaluate_specs_both_detectors(
        specs=global_specs,
        pressure_raw=pressure_raw,
        clean_predictions=clean_predictions,
        contexts=contexts,
        folds_by_id=folds_by_id,
        sensors=sensors,
        family=GLOBAL_FAMILY,
    )

    print("\nEvaluating STRUCTURAL family against both detectors...")
    structural_details = evaluate_specs_both_detectors(
        specs=structural_specs,
        pressure_raw=pressure_raw,
        clean_predictions=clean_predictions,
        contexts=contexts,
        folds_by_id=folds_by_id,
        sensors=sensors,
        family=STRUCTURAL_FAMILY,
    )

    details = pd.concat(
        [global_details, structural_details], ignore_index=True
    )
    details.to_csv(
        os.path.join(OUTPUT_DIR, "cross_detector_details_by_event.csv"),
        index=False,
    )

    matrix_wide, cell_metrics = build_matrix(details)
    matrix_wide.to_csv(os.path.join(OUTPUT_DIR, "complementarity_matrix.csv"))
    cell_metrics.to_csv(
        os.path.join(OUTPUT_DIR, "cross_detector_cell_metrics.csv"), index=False
    )

    run_summary = {
        "experiment_name": "phase4c_cross_detector_complementarity_matrix",
        "random_seed": RANDOM_SEED,
        "n_events_per_type": N_EVENTS_PER_TYPE,
        "global_anomaly_types": GLOBAL_ANOMALY_TYPES,
        "structural_anomaly_types": STRUCTURAL_ANOMALY_TYPES,
        "headline_metric": "event_detection_rate",
        "design_notes": {
            "dual_injection": (
                "Each spec is materialised into both the raw-pressure matrix and "
                "the residual/prediction trace so both detectors observe the same "
                "physical event; off-diagonal cells would otherwise be zero by "
                "construction."
            ),
            "global_into_raw": (
                "Global residual-trace injections are mirrored onto raw pressure "
                "using the same alpha*sigma magnitude profile as Phase 4A."
            ),
            "structural_into_residual": (
                "Structural raw-pressure corruptions are propagated into residuals "
                "as corrupted_raw - frozen_prediction, following the Phase 4A "
                "frozen-prediction convention."
            ),
            "metric_choice": (
                "Event detection rate is the headline because the detectors run at "
                "different time resolutions (15-min vs 12-h windows); timestamp- "
                "and window-level precision/recall are reported per cell but are "
                "not directly comparable across cells."
            ),
            "diagonal_consistency": (
                "Diagonal cells reuse the Phase 4A/4B scorers, so they reproduce "
                "those phases' results as a sanity check."
            ),
        },
        "outputs": {
            "complementarity_matrix": os.path.join(OUTPUT_DIR, "complementarity_matrix.csv"),
            "cell_metrics": os.path.join(OUTPUT_DIR, "cross_detector_cell_metrics.csv"),
            "details_by_event": os.path.join(OUTPUT_DIR, "cross_detector_details_by_event.csv"),
        },
    }
    save_json(run_summary, os.path.join(OUTPUT_DIR, "run_summary.json"))

    # Report
    print("\n" + "=" * 64)
    print("CROSS-DETECTOR COMPLEMENTARITY MATRIX")
    print("Entry = event detection rate (fraction of events caught >= once)")
    print("=" * 64)
    print(matrix_wide.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\nPer-cell metrics:")
    print(
        cell_metrics[
            ["anomaly_family", "detector", "n_injections",
             "event_detection_rate", "precision", "recall", "f1", "fpr"]
        ].to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )
    print("\nInterpretation guide:")
    print("- Strong diagonal + weak off-diagonal => detectors are complementary.")
    print("- A high off-diagonal cell => that detector is not specific to its family.")
    print("=" * 64)
    print(f"\nOutputs saved to: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
