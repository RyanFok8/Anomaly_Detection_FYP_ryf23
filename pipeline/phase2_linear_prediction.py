"""
Phase 2: Rolling graph-guided temporal raw-pressure prediction.

Purpose
-------
Evaluate whether dependency graphs learned in Phase 1 can select compact
sets of historically informative parent sensors for predicting future
RAW pressure values.

This script is designed to work with the rolling Phase 1 script.

Expected Phase 1 outputs
------------------------
./output/structure_learning/
    pressure_raw.csv
    pressure_diff_input.csv
    exogenous_features.csv
    fold_summary.csv
    run_summary.json
    folds/
        fold_00/edge_list.csv
        fold_01/edge_list.csv
        ...

Prediction task
---------------
For each rolling fold and target sensor i:

    Predict:
        P_i(t)

    From:
        P_i(t-1), ..., P_i(t-L)

        and optionally:

        P_j(t-1), ..., P_j(t-L)

    where j are graph-selected parent sensors from the fold-specific
    Phase 1 dependency graph.

Models compared
---------------
1. Self-history Ridge
2. All-sensor Temporal Ridge
3. Graph-selected Temporal Ridge

Rolling protocol
----------------
For each fold:

    Phase 1 graph: learned from fold training window only
    Phase 2 model: trained on fold training window only
    Validation: fold validation week
    Test: fold test week

Final results are aggregated across folds.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Configuration
INPUT_DIR = "./output/structure_learning"
FOLDS_DIR = os.path.join(INPUT_DIR, "folds")

PRESSURE_RAW_FILE = "pressure_raw.csv"
PRESSURE_DIFF_FILE = "pressure_diff_input.csv"
EXOGENOUS_FILE = "exogenous_features.csv"
FOLD_SUMMARY_FILE = "fold_summary.csv"
RUN_SUMMARY_FILE = "run_summary.json"

FOLD_EDGE_LIST_FILE = "edge_list.csv"

OUTPUT_DIR = "./output/rolling_linear_prediction"
VIS_DIR = "./output/rolling_linear_prediction_figures"

RESET_OUTPUT_DIRS = True

USE_EXOGENOUS_FEATURES = True
EXOGENOUS_LAG = 1

MAX_LAG = 6

RIDGE_ALPHA = 1e-4

GRAPH_SOURCE_NAME = "fold_specific_diff_graph"
K_VALUES = [5, 8, 10]

PRESSURE_TO_MBAR = 1000.0

# LUNAR residual-scale references only.
# These are not direct benchmarks because this script uses a different
# past-only rolling forecasting setup.
LUNAR_WITHOUT_ROLLING_PRESSURE_MAR_MBAR = 0.3939
LUNAR_WITH_ROLLING_PRESSURE_MAR_MBAR = 0.2117

SELECTED_MODEL_NAME = "graph_temporal_ridge"
SELECTED_GRAPH_SOURCE = GRAPH_SOURCE_NAME

# If None, best k is selected independently per fold using validation MAE.
SELECTED_K: Optional[int] = None

MAX_TARGET_SENSORS: Optional[int] = None
MAX_FOLDS: Optional[int] = None

GLOBAL_RANDOM_SEED = 42
FIG_DPI = 180

# Data structures
@dataclass
class FoldSplit:
    fold_id: int

    train_start: pd.Timestamp
    train_end: pd.Timestamp

    val_start: pd.Timestamp
    val_end: pd.Timestamp

    test_start: pd.Timestamp
    test_end: pd.Timestamp

    train_index: pd.DatetimeIndex
    validation_index: pd.DatetimeIndex
    test_index: pd.DatetimeIndex


@dataclass
class SensorMetricRecord:
    fold_id: int
    split: str
    model_name: str
    graph_source: Optional[str]
    k: Optional[int]
    target_sensor: str
    n_predictor_sensors: int
    n_pressure_features: int
    n_exogenous_features: int
    n_input_features: int
    n_predictions: int
    mean_abs_residual_bar: float
    mean_abs_residual_mbar: float
    rmse_bar: float
    rmse_mbar: float

# Utility
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def reset_dir(path: str) -> None:
    if RESET_OUTPUT_DIRS and os.path.exists(path):
        shutil.rmtree(path)
    ensure_dir(path)


def save_json(obj: Dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: str) -> Dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def set_random_seed(seed: int) -> None:
    np.random.seed(seed)


def read_time_indexed_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index)
    df.columns = df.columns.astype(str)
    return df.sort_index()


def make_ridge_model() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "ridge",
                Ridge(
                    alpha=RIDGE_ALPHA,
                    random_state=GLOBAL_RANDOM_SEED,
                ),
            ),
        ]
    )


def make_config_label(row: pd.Series) -> str:
    model_name = str(row["model_name"])

    if model_name == "self_history_ridge":
        return "Self-history Ridge"

    if model_name == "all_sensor_temporal_ridge":
        return "All-sensor Temporal Ridge"

    if model_name == "graph_temporal_ridge":
        k = row.get("k")
        if pd.notna(k):
            return f"Graph-selected Temporal Ridge | k={int(k)}"
        return "Graph-selected Temporal Ridge"

    return model_name

# Load inputs
def load_inputs() -> Tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame, Dict]:
    pressure_path = os.path.join(INPUT_DIR, PRESSURE_RAW_FILE)
    exog_path = os.path.join(INPUT_DIR, EXOGENOUS_FILE)
    fold_summary_path = os.path.join(INPUT_DIR, FOLD_SUMMARY_FILE)
    summary_path = os.path.join(INPUT_DIR, RUN_SUMMARY_FILE)

    if not os.path.exists(pressure_path):
        raise FileNotFoundError(
            f"Missing raw pressure file: {pressure_path}\n"
            "Run Phase 1 rolling structure learning first."
        )

    if not os.path.exists(fold_summary_path):
        raise FileNotFoundError(
            f"Missing fold summary file: {fold_summary_path}\n"
            "Run Phase 1 rolling structure learning first."
        )

    pressure_raw = read_time_indexed_csv(pressure_path)

    exog = None
    if USE_EXOGENOUS_FEATURES:
        if not os.path.exists(exog_path):
            raise FileNotFoundError(
                f"USE_EXOGENOUS_FEATURES=True but missing: {exog_path}\n"
                "Your rolling Phase 1 script should save exogenous_features.csv."
            )

        exog = read_time_indexed_csv(exog_path)
        exog = exog.reindex(pressure_raw.index)
        exog = exog.interpolate(method="time", limit_direction="both")
        exog = exog.ffill().bfill()

    fold_summary = pd.read_csv(fold_summary_path)

    required_cols = {
        "fold_id",
        "train_start",
        "train_end",
        "val_start",
        "val_end",
        "test_start",
        "test_end",
    }

    missing = required_cols - set(fold_summary.columns)
    if missing:
        raise ValueError(f"fold_summary.csv is missing columns: {missing}")

    for col in [
        "train_start",
        "train_end",
        "val_start",
        "val_end",
        "test_start",
        "test_end",
    ]:
        fold_summary[col] = pd.to_datetime(fold_summary[col])

    stage1_summary = load_json(summary_path)

    if stage1_summary and not stage1_summary.get("rolling_evaluation", False):
        print(
            "[WARNING] Phase 1 run_summary does not say rolling_evaluation=True. "
            "Check that you are using the rolling Phase 1 outputs."
        )

    return pressure_raw, exog, fold_summary, stage1_summary


def load_fold_edge_list(fold_id: int) -> pd.DataFrame:
    fold_dir = os.path.join(FOLDS_DIR, f"fold_{fold_id:02d}")
    edge_path = os.path.join(fold_dir, FOLD_EDGE_LIST_FILE)

    if not os.path.exists(edge_path):
        raise FileNotFoundError(
            f"Missing fold-specific edge list: {edge_path}"
        )

    edge_df = pd.read_csv(edge_path)

    required = {"source", "target", "lag", "abs_weight"}
    missing = required - set(edge_df.columns)

    if missing:
        raise ValueError(f"{edge_path} is missing required columns: {missing}")

    edge_df["source"] = edge_df["source"].astype(str)
    edge_df["target"] = edge_df["target"].astype(str)

    edge_df["lag"] = (
        pd.to_numeric(edge_df["lag"], errors="coerce")
        .fillna(0)
        .astype(int)
    )

    edge_df["abs_weight"] = (
        pd.to_numeric(edge_df["abs_weight"], errors="coerce")
        .fillna(0.0)
    )

    return edge_df


def build_fold_splits(
    pressure_index: pd.DatetimeIndex,
    fold_summary: pd.DataFrame,
) -> List[FoldSplit]:
    folds: List[FoldSplit] = []

    for _, row in fold_summary.sort_values("fold_id").iterrows():
        fold_id = int(row["fold_id"])

        train_start = pd.Timestamp(row["train_start"])
        train_end = pd.Timestamp(row["train_end"])

        val_start = pd.Timestamp(row["val_start"])
        val_end = pd.Timestamp(row["val_end"])

        test_start = pd.Timestamp(row["test_start"])
        test_end = pd.Timestamp(row["test_end"])

        # Half-open intervals mirror Phase 1's slicing semantics and guarantee
        # the three splits are disjoint by construction.
        train_index = pressure_index[
            (pressure_index >= train_start) & (pressure_index < val_start)
        ]

        validation_index = pressure_index[
            (pressure_index >= val_start) & (pressure_index < test_start)
        ]

        test_index = pressure_index[
            (pressure_index >= test_start) & (pressure_index <= test_end)
        ]

        if len(train_index) == 0 or len(validation_index) == 0 or len(test_index) == 0:
            print(f"[WARNING] Skipping fold {fold_id}: empty train/val/test index.")
            continue

        folds.append(
            FoldSplit(
                fold_id=fold_id,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                test_start=test_start,
                test_end=test_end,
                train_index=train_index,
                validation_index=validation_index,
                test_index=test_index,
            )
        )

    if MAX_FOLDS is not None:
        folds = folds[:MAX_FOLDS]

    if not folds:
        raise ValueError("No valid rolling folds were created for Phase 2.")

    return folds

# Graph parent selection
def get_top_k_graph_parents(
    edge_df: pd.DataFrame,
    target_sensor: str,
    k: int,
    valid_pressure_sensors: List[str],
) -> List[str]:
    """
    Select top-k graph parents for a target sensor using the fold-specific graph.

    The graph contains lag-specific edges from Phase 1.

    For Phase 2:
        1. Keep edges targeting the current sensor.
        2. Exclude self-links.
        3. Aggregate absolute edge weights across lags.
        4. Rank source sensors by total absolute weight.
        5. Keep top-k parents.
    """

    sub = edge_df[
        edge_df["target"] == str(target_sensor)
    ].copy()

    sub = sub[
        sub["source"] != str(target_sensor)
    ]

    if "feature_type" in sub.columns:
        sub = sub[
            sub["feature_type"].astype(str) == "lagged_pressure"
        ]

    sub = sub[
        sub["source"].isin(valid_pressure_sensors)
    ]

    if sub.empty:
        return []

    parent_strength = (
        sub
        .groupby("source", as_index=False)["abs_weight"]
        .sum()
        .sort_values("abs_weight", ascending=False)
    )

    return parent_strength["source"].head(k).astype(str).tolist()

# Lagged supervised frame
def build_lagged_supervised_frame(
    pressure: pd.DataFrame,
    exog: Optional[pd.DataFrame],
    target_sensor: str,
    predictor_history_sensors: List[str],
    max_lag: int,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Build supervised temporal prediction data.

    Target:
        y(t) = P_target(t)

    Pressure features:
        P_sensor(t-1), ..., P_sensor(t-max_lag)

    Exogenous features:
        ambient_temperature(t-1)
        hour_sin(t-1)
        hour_cos(t-1)

    No current-timestep pressure features are used.
    """

    if target_sensor not in pressure.columns:
        raise ValueError(f"Target sensor not found: {target_sensor}")

    predictor_history_sensors = list(dict.fromkeys(predictor_history_sensors))

    missing_predictors = [
        sensor for sensor in predictor_history_sensors
        if sensor not in pressure.columns
    ]

    if missing_predictors:
        raise ValueError(
            f"Predictor sensors missing from pressure dataframe: {missing_predictors}"
        )

    supervised = pd.DataFrame(index=pressure.index)

    target_col = "__target_current_pressure__"
    supervised[target_col] = pressure[target_sensor]

    pressure_feature_cols: List[str] = []
    exog_feature_cols: List[str] = []

    for sensor in predictor_history_sensors:
        for lag in range(1, max_lag + 1):
            col = f"{sensor}__lag{lag}"
            supervised[col] = pressure[sensor].shift(lag)
            pressure_feature_cols.append(col)

    if USE_EXOGENOUS_FEATURES and exog is not None:
        for exog_col in exog.columns:
            col = f"{exog_col}__lag{EXOGENOUS_LAG}_exog"
            supervised[col] = exog[exog_col].shift(EXOGENOUS_LAG)
            exog_feature_cols.append(col)

    supervised = supervised.dropna()

    return supervised, pressure_feature_cols, exog_feature_cols

# Fit and predict one target
def fit_predict_single_target_temporal(
    pressure: pd.DataFrame,
    exog: Optional[pd.DataFrame],
    fold: FoldSplit,
    target_sensor: str,
    predictor_history_sensors: List[str],
    model_name: str,
    graph_source: Optional[str],
    k: Optional[int],
) -> pd.DataFrame:
    if not predictor_history_sensors:
        return pd.DataFrame()

    supervised, pressure_feature_cols, exog_feature_cols = build_lagged_supervised_frame(
        pressure=pressure,
        exog=exog,
        target_sensor=target_sensor,
        predictor_history_sensors=predictor_history_sensors,
        max_lag=MAX_LAG,
    )

    if supervised.empty:
        return pd.DataFrame()

    feature_cols = pressure_feature_cols + exog_feature_cols
    target_col = "__target_current_pressure__"

    train_block = supervised[
        supervised.index.isin(fold.train_index)
    ].copy()

    val_block = supervised[
        supervised.index.isin(fold.validation_index)
    ].copy()

    test_block = supervised[
        supervised.index.isin(fold.test_index)
    ].copy()

    if train_block.empty or val_block.empty or test_block.empty:
        return pd.DataFrame()

    X_train = train_block[feature_cols].values
    y_train = train_block[target_col].values

    model = make_ridge_model()
    model.fit(X_train, y_train)

    prediction_frames: List[pd.DataFrame] = []

    for split_name, block in [
        ("validation", val_block),
        ("test", test_block),
    ]:
        X_eval = block[feature_cols].values
        y_true = block[target_col].values
        y_pred = model.predict(X_eval)

        residual = y_true - y_pred
        abs_residual = np.abs(residual)

        pred_df = pd.DataFrame(
            {
                "fold_id": fold.fold_id,
                "timestamp": block.index,
                "split": split_name,
                "model_name": model_name,
                "graph_source": graph_source,
                "k": k,
                "target_sensor": target_sensor,
                "predictor_sensors": ",".join(predictor_history_sensors),
                "n_predictor_sensors": len(predictor_history_sensors),
                "n_pressure_features": len(pressure_feature_cols),
                "n_exogenous_features": len(exog_feature_cols),
                "n_input_features": len(feature_cols),
                "max_lag": MAX_LAG,
                "y_true_bar": y_true,
                "y_pred_bar": y_pred,
                "residual_bar": residual,
                "absolute_residual_bar": abs_residual,
                "absolute_residual_mbar": abs_residual * PRESSURE_TO_MBAR,
            }
        )

        prediction_frames.append(pred_df)

    return pd.concat(prediction_frames, ignore_index=True)

# Run one fold
def run_prediction_for_fold(
    pressure: pd.DataFrame,
    exog: Optional[pd.DataFrame],
    edge_df: pd.DataFrame,
    sensors: List[str],
    fold: FoldSplit,
) -> pd.DataFrame:
    all_prediction_frames: List[pd.DataFrame] = []
    valid_pressure_sensors = pressure.columns.astype(str).tolist()

    print(
        f"\nFold {fold.fold_id}: "
        f"train={fold.train_start.date()}→{fold.train_end.date()}, "
        f"val={fold.val_start.date()}→{fold.val_end.date()}, "
        f"test={fold.test_start.date()}→{fold.test_end.date()}"
    )

    for target_sensor in sensors:
        print(f"  Target sensor: {target_sensor}")

        # 1. Self-history Ridge
        pred_df = fit_predict_single_target_temporal(
            pressure=pressure,
            exog=exog,
            fold=fold,
            target_sensor=target_sensor,
            predictor_history_sensors=[target_sensor],
            model_name="self_history_ridge",
            graph_source=None,
            k=None,
        )

        if not pred_df.empty:
            all_prediction_frames.append(pred_df)

        # 2. All-sensor Temporal Ridge
        pred_df = fit_predict_single_target_temporal(
            pressure=pressure,
            exog=exog,
            fold=fold,
            target_sensor=target_sensor,
            predictor_history_sensors=sensors.copy(),
            model_name="all_sensor_temporal_ridge",
            graph_source=None,
            k=None,
        )

        if not pred_df.empty:
            all_prediction_frames.append(pred_df)

        # 3. Graph-selected Temporal Ridge
        for k in K_VALUES:
            graph_parents = get_top_k_graph_parents(
                edge_df=edge_df,
                target_sensor=target_sensor,
                k=k,
                valid_pressure_sensors=valid_pressure_sensors,
            )

            if not graph_parents:
                print(
                    f"    No graph parents for target={target_sensor}, k={k}. Skipping."
                )
                continue

            graph_temporal_sensors = [target_sensor] + [
                sensor for sensor in graph_parents
                if sensor != target_sensor
            ]

            pred_df = fit_predict_single_target_temporal(
                pressure=pressure,
                exog=exog,
                fold=fold,
                target_sensor=target_sensor,
                predictor_history_sensors=graph_temporal_sensors,
                model_name="graph_temporal_ridge",
                graph_source=GRAPH_SOURCE_NAME,
                k=k,
            )

            if not pred_df.empty:
                all_prediction_frames.append(pred_df)

    if not all_prediction_frames:
        return pd.DataFrame()

    return pd.concat(all_prediction_frames, ignore_index=True)


def run_prediction_experiment(
    pressure: pd.DataFrame,
    exog: Optional[pd.DataFrame],
    folds: List[FoldSplit],
    sensors: List[str],
) -> pd.DataFrame:
    all_fold_predictions: List[pd.DataFrame] = []

    for fold in folds:
        edge_df = load_fold_edge_list(fold.fold_id)

        fold_predictions = run_prediction_for_fold(
            pressure=pressure,
            exog=exog,
            edge_df=edge_df,
            sensors=sensors,
            fold=fold,
        )

        if fold_predictions.empty:
            print(f"[WARNING] Fold {fold.fold_id} produced no predictions.")
            continue

        all_fold_predictions.append(fold_predictions)

    if not all_fold_predictions:
        raise RuntimeError(
            "No predictions were generated. Check fold edge lists, sensor names, and lag settings."
        )

    return pd.concat(all_fold_predictions, ignore_index=True)

# Metrics
def build_per_sensor_metrics(predictions_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []

    group_cols = [
        "fold_id",
        "split",
        "model_name",
        "graph_source",
        "k",
        "target_sensor",
        "n_predictor_sensors",
        "n_pressure_features",
        "n_exogenous_features",
        "n_input_features",
    ]

    grouped = predictions_df.groupby(group_cols, dropna=False)

    for keys, group in grouped:
        (
            fold_id,
            split,
            model_name,
            graph_source,
            k,
            target_sensor,
            n_predictor_sensors,
            n_pressure_features,
            n_exogenous_features,
            n_input_features,
        ) = keys

        y_true = group["y_true_bar"].values
        y_pred = group["y_pred_bar"].values

        mean_abs_residual_bar = float(group["absolute_residual_bar"].mean())
        rmse_bar = float(math.sqrt(mean_squared_error(y_true, y_pred)))

        rows.append(
            SensorMetricRecord(
                fold_id=int(fold_id),
                split=str(split),
                model_name=str(model_name),
                graph_source=graph_source,
                k=k,
                target_sensor=str(target_sensor),
                n_predictor_sensors=int(n_predictor_sensors),
                n_pressure_features=int(n_pressure_features),
                n_exogenous_features=int(n_exogenous_features),
                n_input_features=int(n_input_features),
                n_predictions=int(len(group)),
                mean_abs_residual_bar=mean_abs_residual_bar,
                mean_abs_residual_mbar=mean_abs_residual_bar * PRESSURE_TO_MBAR,
                rmse_bar=rmse_bar,
                rmse_mbar=rmse_bar * PRESSURE_TO_MBAR,
            ).__dict__
        )

    return pd.DataFrame(rows)


def build_config_summary(per_sensor_df: pd.DataFrame) -> pd.DataFrame:
    return (
        per_sensor_df
        .groupby(
            ["split", "model_name", "graph_source", "k"],
            dropna=False,
            as_index=False,
        )
        .agg(
            mean_sensor_abs_residual_mbar=("mean_abs_residual_mbar", "mean"),
            median_sensor_abs_residual_mbar=("mean_abs_residual_mbar", "median"),
            std_sensor_abs_residual_mbar=("mean_abs_residual_mbar", "std"),
            mean_sensor_rmse_mbar=("rmse_mbar", "mean"),
            median_sensor_rmse_mbar=("rmse_mbar", "median"),
            mean_predictor_sensors=("n_predictor_sensors", "mean"),
            mean_pressure_features=("n_pressure_features", "mean"),
            mean_exogenous_features=("n_exogenous_features", "mean"),
            mean_input_features=("n_input_features", "mean"),
            n_target_sensors=("target_sensor", "nunique"),
            n_folds=("fold_id", "nunique"),
        )
    )


def build_fold_config_summary(predictions_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        predictions_df
        .groupby(
            ["fold_id", "split", "model_name", "graph_source", "k"],
            dropna=False,
            as_index=False,
        )
        .agg(
            pressure_mean_abs_residual_bar=("absolute_residual_bar", "mean"),
            pressure_mean_abs_residual_mbar=("absolute_residual_mbar", "mean"),
            median_abs_residual_mbar=("absolute_residual_mbar", "median"),
            std_abs_residual_mbar=("absolute_residual_mbar", "std"),
            total_prediction_points=("absolute_residual_mbar", "size"),
            n_target_sensors=("target_sensor", "nunique"),
            mean_predictor_sensors=("n_predictor_sensors", "mean"),
            mean_pressure_features=("n_pressure_features", "mean"),
            mean_exogenous_features=("n_exogenous_features", "mean"),
            mean_input_features=("n_input_features", "mean"),
        )
    )

    return summary


def build_pooled_pressure_summary(predictions_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        predictions_df
        .groupby(
            ["split", "model_name", "graph_source", "k"],
            dropna=False,
            as_index=False,
        )
        .agg(
            pressure_mean_abs_residual_bar=("absolute_residual_bar", "mean"),
            pressure_mean_abs_residual_mbar=("absolute_residual_mbar", "mean"),
            median_abs_residual_mbar=("absolute_residual_mbar", "median"),
            std_abs_residual_mbar=("absolute_residual_mbar", "std"),
            total_prediction_points=("absolute_residual_mbar", "size"),
            n_target_sensors=("target_sensor", "nunique"),
            n_folds=("fold_id", "nunique"),
            mean_predictor_sensors=("n_predictor_sensors", "mean"),
            mean_pressure_features=("n_pressure_features", "mean"),
            mean_exogenous_features=("n_exogenous_features", "mean"),
            mean_input_features=("n_input_features", "mean"),
        )
    )

    summary["difference_vs_lunar_without_rolling_mbar"] = (
        summary["pressure_mean_abs_residual_mbar"]
        - LUNAR_WITHOUT_ROLLING_PRESSURE_MAR_MBAR
    )

    summary["difference_vs_lunar_with_rolling_mbar"] = (
        summary["pressure_mean_abs_residual_mbar"]
        - LUNAR_WITH_ROLLING_PRESSURE_MAR_MBAR
    )

    return summary

# Validation selection
def choose_selected_k_per_fold(fold_config_df: pd.DataFrame) -> pd.DataFrame:
    """
    Choose the best graph-selected k independently for each fold using
    validation pooled MAE.
    """

    if SELECTED_K is not None:
        fold_ids = sorted(fold_config_df["fold_id"].unique())
        return pd.DataFrame(
            {
                "fold_id": fold_ids,
                "selected_k": SELECTED_K,
                "selected_k_selection_rule": "manually specified",
            }
        )

    validation_graph = fold_config_df[
        (fold_config_df["split"] == "validation")
        & (fold_config_df["model_name"] == SELECTED_MODEL_NAME)
        & (fold_config_df["graph_source"] == SELECTED_GRAPH_SOURCE)
    ].copy()

    if validation_graph.empty:
        return pd.DataFrame()

    rows = []

    for fold_id, group in validation_graph.groupby("fold_id"):
        best_row = group.sort_values(
            "pressure_mean_abs_residual_mbar"
        ).iloc[0]

        rows.append(
            {
                "fold_id": int(fold_id),
                "selected_k": int(best_row["k"]),
                "validation_pressure_mean_abs_residual_mbar": float(
                    best_row["pressure_mean_abs_residual_mbar"]
                ),
                "selected_k_selection_rule": (
                    "lowest validation pooled pressure mean absolute residual"
                ),
            }
        )

    return pd.DataFrame(rows)


def select_prediction_export(
    predictions_df: pd.DataFrame,
    selected_k_df: pd.DataFrame,
) -> pd.DataFrame:
    if selected_k_df.empty:
        return pd.DataFrame()

    selected_parts = []

    for _, row in selected_k_df.iterrows():
        fold_id = int(row["fold_id"])
        selected_k = int(row["selected_k"])

        sub = predictions_df[
            (predictions_df["fold_id"] == fold_id)
            & (predictions_df["model_name"] == SELECTED_MODEL_NAME)
            & (predictions_df["graph_source"] == SELECTED_GRAPH_SOURCE)
            & (predictions_df["k"] == selected_k)
        ].copy()

        selected_parts.append(sub)

    if not selected_parts:
        return pd.DataFrame()

    return pd.concat(selected_parts, ignore_index=True)

# Visualisations
def plot_pooled_pressure_summary_test(
    pooled_df: pd.DataFrame,
    outpath: str,
) -> None:
    test_df = pooled_df[
        pooled_df["split"] == "test"
    ].copy()

    if test_df.empty:
        return

    test_df["config"] = test_df.apply(make_config_label, axis=1)

    test_df = test_df.sort_values("pressure_mean_abs_residual_mbar")

    plt.figure(figsize=(14, max(5, 0.7 * len(test_df))))

    plt.barh(
        test_df["config"],
        test_df["pressure_mean_abs_residual_mbar"],
    )

    plt.axvline(
        LUNAR_WITH_ROLLING_PRESSURE_MAR_MBAR,
        linestyle="--",
        linewidth=1.5,
        label="LUNAR rolling residual scale: 0.2117 mBar",
    )

    plt.axvline(
        LUNAR_WITHOUT_ROLLING_PRESSURE_MAR_MBAR,
        linestyle=":",
        linewidth=1.5,
        label="LUNAR non-rolling residual scale: 0.3939 mBar",
    )

    plt.xlabel("Pooled pressure mean absolute residual (mBar)")
    plt.title("Rolling test-set past-only temporal raw-pressure prediction residual")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=FIG_DPI)
    plt.close()


def plot_fold_mae_test(
    fold_config_df: pd.DataFrame,
    outpath: str,
) -> None:
    test_df = fold_config_df[
        fold_config_df["split"] == "test"
    ].copy()

    if test_df.empty:
        return

    test_df["config"] = test_df.apply(make_config_label, axis=1)

    configs = (
        test_df
        .groupby("config")["pressure_mean_abs_residual_mbar"]
        .mean()
        .sort_values()
        .index
        .tolist()
    )

    plt.figure(figsize=(13, 6))

    for config in configs:
        sub = test_df[
            test_df["config"] == config
        ].sort_values("fold_id")

        plt.plot(
            sub["fold_id"],
            sub["pressure_mean_abs_residual_mbar"],
            marker="o",
            linewidth=1,
            label=config,
        )

    plt.xlabel("Rolling fold")
    plt.ylabel("Test pooled MAE (mBar)")
    plt.title("Prediction Error Across Rolling Test Folds")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=FIG_DPI)
    plt.close()


def plot_per_sensor_mae_boxplot_test(
    per_sensor_df: pd.DataFrame,
    outpath: str,
) -> None:
    test_df = per_sensor_df[
        per_sensor_df["split"] == "test"
    ].copy()

    if test_df.empty:
        return

    test_df["config"] = test_df.apply(make_config_label, axis=1)

    config_order = (
        test_df
        .groupby("config")["mean_abs_residual_mbar"]
        .median()
        .sort_values()
        .index
        .tolist()
    )

    data = [
        test_df[test_df["config"] == config]["mean_abs_residual_mbar"].values
        for config in config_order
    ]

    plt.figure(figsize=(14, max(5, 0.7 * len(config_order))))

    plt.boxplot(
        data,
        vert=False,
        labels=config_order,
    )

    plt.xlabel("Per-sensor mean absolute residual (mBar)")
    plt.title("Rolling test-set per-sensor temporal prediction residual distribution")
    plt.tight_layout()
    plt.savefig(outpath, dpi=FIG_DPI)
    plt.close()


def plot_actual_vs_pred_selected_examples_test(
    selected_predictions_df: pd.DataFrame,
    outpath: str,
    max_sensors: int = 4,
    max_points_per_sensor: int = 600,
) -> None:
    test_df = selected_predictions_df[
        selected_predictions_df["split"] == "test"
    ].copy()

    if test_df.empty:
        return

    sensor_rmse = (
        test_df
        .groupby("target_sensor")
        .apply(
            lambda g: math.sqrt(
                mean_squared_error(
                    g["y_true_bar"],
                    g["y_pred_bar"],
                )
            )
        )
        .sort_values(ascending=False)
    )

    chosen_sensors = sensor_rmse.head(max_sensors).index.tolist()

    if not chosen_sensors:
        return

    n = len(chosen_sensors)

    fig, axes = plt.subplots(
        n,
        1,
        figsize=(14, 4 * n),
        sharex=False,
    )

    if n == 1:
        axes = [axes]

    for ax, sensor in zip(axes, chosen_sensors):
        sub = test_df[
            test_df["target_sensor"] == sensor
        ].sort_values("timestamp")

        if len(sub) > max_points_per_sensor:
            sub = sub.iloc[:max_points_per_sensor]

        ax.plot(
            sub["timestamp"],
            sub["y_true_bar"],
            label="Actual raw pressure",
            linewidth=1,
        )

        ax.plot(
            sub["timestamp"],
            sub["y_pred_bar"],
            label="Predicted raw pressure",
            linewidth=1,
        )

        ax.set_title(f"Actual vs predicted raw pressure: {sensor}")
        ax.set_ylabel("Pressure (bar)")
        ax.legend()

    plt.tight_layout()
    plt.savefig(outpath, dpi=FIG_DPI)
    plt.close()

def main() -> None:
    reset_dir(OUTPUT_DIR)
    reset_dir(VIS_DIR)
    set_random_seed(GLOBAL_RANDOM_SEED)

    print("Loading rolling Phase 1 outputs...")
    pressure_raw, exog, fold_summary, stage1_summary = load_inputs()

    folds = build_fold_splits(
        pressure_index=pressure_raw.index,
        fold_summary=fold_summary,
    )

    sensors = sorted(
        pressure_raw.columns.astype(str).tolist()
    )

    if MAX_TARGET_SENSORS is not None:
        sensors = sensors[:MAX_TARGET_SENSORS]

    print(f"Total raw-pressure timestamps: {len(pressure_raw)}")
    print(f"Number of rolling folds: {len(folds)}")
    print(f"Number of target sensors: {len(sensors)}")
    print(f"Graph source: {GRAPH_SOURCE_NAME}")
    print(f"K values: {K_VALUES}")
    print(f"Temporal max lag: {MAX_LAG}")
    print(f"Use exogenous features: {USE_EXOGENOUS_FEATURES}")
    print(
        "Models: self_history_ridge, "
        "all_sensor_temporal_ridge, "
        "graph_temporal_ridge"
    )

    predictions_df = run_prediction_experiment(
        pressure=pressure_raw,
        exog=exog,
        folds=folds,
        sensors=sensors,
    )

    predictions_path = os.path.join(OUTPUT_DIR, "predictions_all_configs.csv")
    predictions_df.to_csv(predictions_path, index=False)

    per_sensor_df = build_per_sensor_metrics(predictions_df)
    config_summary_df = build_config_summary(per_sensor_df)
    fold_config_df = build_fold_config_summary(predictions_df)
    pooled_df = build_pooled_pressure_summary(predictions_df)

    per_sensor_path = os.path.join(OUTPUT_DIR, "prediction_metrics_per_sensor.csv")
    config_summary_path = os.path.join(OUTPUT_DIR, "config_summary.csv")
    fold_config_path = os.path.join(OUTPUT_DIR, "fold_config_summary.csv")
    pooled_path = os.path.join(OUTPUT_DIR, "pooled_pressure_residual_summary.csv")

    per_sensor_df.to_csv(per_sensor_path, index=False)
    config_summary_df.to_csv(config_summary_path, index=False)
    fold_config_df.to_csv(fold_config_path, index=False)
    pooled_df.to_csv(pooled_path, index=False)

    selected_k_df = choose_selected_k_per_fold(fold_config_df)
    selected_k_path = os.path.join(OUTPUT_DIR, "selected_k_per_fold.csv")
    selected_k_df.to_csv(selected_k_path, index=False)

    selected_predictions_df = select_prediction_export(
        predictions_df=predictions_df,
        selected_k_df=selected_k_df,
    )

    selected_predictions_path = os.path.join(
        OUTPUT_DIR,
        "predictions_selected_config.csv",
    )
    selected_predictions_df.to_csv(selected_predictions_path, index=False)

    selected_pooled_df = pd.DataFrame()
    if not selected_predictions_df.empty:
        selected_pooled_df = build_pooled_pressure_summary(selected_predictions_df)
        selected_pooled_df.to_csv(
            os.path.join(OUTPUT_DIR, "selected_pooled_pressure_residual_summary.csv"),
            index=False,
        )

    run_summary = {
        "experiment_name": "phase2_rolling_graph_guided_temporal_raw_pressure_prediction",
        "graph_learning_assumption": (
            "Each fold-specific edge_list.csv was learned from first-differenced "
            "pressure in Phase 1 using only that fold's training window. "
            "The graph is frozen during Phase 2 and used only to select parent sensors."
        ),
        "prediction_target": "raw pressure P_i(t)",
        "prediction_feature_rule": (
            "past-only lagged raw pressure readings; no same-timestamp pressure "
            "predictors are used"
        ),
        "input_dir": INPUT_DIR,
        "folds_dir": FOLDS_DIR,
        "pressure_raw_file": PRESSURE_RAW_FILE,
        "exogenous_file": EXOGENOUS_FILE if USE_EXOGENOUS_FEATURES else None,
        "max_lag": MAX_LAG,
        "use_exogenous_features": USE_EXOGENOUS_FEATURES,
        "exogenous_lag": EXOGENOUS_LAG,
        "models_compared": [
            "self_history_ridge",
            "all_sensor_temporal_ridge",
            "graph_temporal_ridge",
        ],
        "self_history_model_definition": (
            "P_i(t) predicted from P_i(t-1), ..., P_i(t-L), plus lagged exogenous features"
        ),
        "all_sensor_temporal_model_definition": (
            "P_i(t) predicted from lagged histories of every pressure sensor, "
            "plus lagged exogenous features"
        ),
        "graph_temporal_model_definition": (
            "P_i(t) predicted from its own lagged history plus lagged histories "
            "of top-k graph-selected parent sensors from the fold-specific graph, "
            "plus lagged exogenous features"
        ),
        "graph_source_name": GRAPH_SOURCE_NAME,
        "k_values": K_VALUES,
        "ridge_alpha": RIDGE_ALPHA,
        "rolling_evaluation": True,
        "n_rolling_folds": len(folds),
        "pressure_unit_assumption": "bar",
        "pressure_to_mbar": PRESSURE_TO_MBAR,
        "lunar_non_rolling_reference_mbar": LUNAR_WITHOUT_ROLLING_PRESSURE_MAR_MBAR,
        "lunar_rolling_reference_mbar": LUNAR_WITH_ROLLING_PRESSURE_MAR_MBAR,
        "lunar_comparison_caveat": (
            "LUNAR residual values are used only as residual-scale references. "
            "This experiment uses rolling past-only temporal forecasting and is not a direct benchmark."
        ),
        "selected_model_name": SELECTED_MODEL_NAME,
        "selected_graph_source": SELECTED_GRAPH_SOURCE,
        "selected_k_rule": (
            "manually specified"
            if SELECTED_K is not None
            else "selected independently per fold using lowest validation pooled pressure MAE"
        ),
        "n_total_raw_pressure_timestamps": len(pressure_raw),
        "n_target_sensors": len(sensors),
        "n_prediction_rows": len(predictions_df),
        "n_selected_prediction_rows": len(selected_predictions_df),
        "outputs": {
            "predictions_all_configs": predictions_path,
            "prediction_metrics_per_sensor": per_sensor_path,
            "config_summary": config_summary_path,
            "fold_config_summary": fold_config_path,
            "pooled_pressure_residual_summary": pooled_path,
            "selected_k_per_fold": selected_k_path,
            "predictions_selected_config": selected_predictions_path,
        },
        "stage1_summary": stage1_summary,
    }

    save_json(
        run_summary,
        os.path.join(OUTPUT_DIR, "run_summary.json"),
    )

    plot_pooled_pressure_summary_test(
        pooled_df=pooled_df,
        outpath=os.path.join(
            VIS_DIR,
            "pooled_pressure_mean_abs_residual_test.png",
        ),
    )

    plot_fold_mae_test(
        fold_config_df=fold_config_df,
        outpath=os.path.join(
            VIS_DIR,
            "fold_test_mae_by_config.png",
        ),
    )

    plot_per_sensor_mae_boxplot_test(
        per_sensor_df=per_sensor_df,
        outpath=os.path.join(
            VIS_DIR,
            "per_sensor_mae_boxplot_test.png",
        ),
    )

    if not selected_predictions_df.empty:
        plot_actual_vs_pred_selected_examples_test(
            selected_predictions_df=selected_predictions_df,
            outpath=os.path.join(
                VIS_DIR,
                "actual_vs_pred_selected_examples_test.png",
            ),
        )

    print("\nDone.")
    print(f"Outputs saved to: {os.path.abspath(OUTPUT_DIR)}")
    print(f"Figures saved to: {os.path.abspath(VIS_DIR)}")

    print("\nValidation pooled pressure residual summary:")
    validation_summary = (
        pooled_df[pooled_df["split"] == "validation"]
        .sort_values("pressure_mean_abs_residual_mbar")
    )
    print(validation_summary.to_string(index=False))

    print("\nTest pooled pressure residual summary:")
    test_summary = (
        pooled_df[pooled_df["split"] == "test"]
        .sort_values("pressure_mean_abs_residual_mbar")
    )
    print(test_summary.to_string(index=False))

    print("\nSelected downstream prediction config:")
    print(f"model = {SELECTED_MODEL_NAME}")
    print(f"graph = {SELECTED_GRAPH_SOURCE}")
    print(
        "k = selected per fold using validation"
        if SELECTED_K is None
        else f"k = {SELECTED_K}"
    )
    print(f"saved to {selected_predictions_path}")

    if not selected_k_df.empty:
        print("\nSelected k per fold:")
        print(selected_k_df.to_string(index=False))

    if not selected_pooled_df.empty:
        print("\nSelected config pooled residual summary:")
        print(
            selected_pooled_df
            .sort_values(["split", "pressure_mean_abs_residual_mbar"])
            .to_string(index=False)
        )

    print("\nLUNAR residual-scale references:")
    print(
        "Non-rolling pressure residual scale = "
        f"{LUNAR_WITHOUT_ROLLING_PRESSURE_MAR_MBAR:.4f} mBar"
    )
    print(
        "Rolling-window pressure residual scale = "
        f"{LUNAR_WITH_ROLLING_PRESSURE_MAR_MBAR:.4f} mBar"
    )
    print("These are scale references only, not direct benchmark values.")


if __name__ == "__main__":
    main()
    