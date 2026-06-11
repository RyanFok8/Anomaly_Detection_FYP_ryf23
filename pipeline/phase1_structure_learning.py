from __future__ import annotations

import json
import os
import shutil
import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Configuration
CSV_PATH = "Dati AZI 1.csv"
EVENTS_PATH = "AZI 1 eventi.xlsx"

OUTPUT_DIR = "./output/structure_learning"

PRESSURE_LABEL = "Pressione a valle"
TEMPERATURE_LABEL = "Temperatura Ambiente"

MAX_LAG = 6
MIN_NON_NULL_RATIO = 0.80
ALPHA_GRID = np.logspace(-4, 0, 20)
CV_SPLITS = 5

USE_TEMPERATURE_AS_EXOGENOUS = True
LAG_EXOGENOUS = True

# Rolling-origin evaluation setup
INITIAL_TRAIN_WEEKS = 8
VAL_WEEKS = 1
TEST_WEEKS = 1
STEP_WEEKS = 1

MIN_TRAIN_TIMESTAMPS = 1000

EXCLUDE_EVENT_WINDOWS_FROM_TRAINING = True
EVENT_BUFFER_HOURS = 6

RESET_OUTPUT_DIR = True

STABLE_EDGE_FREQUENCY_THRESHOLD = 0.50

# From LUNAR
KNOWN_MISSING_PERIODS = [
    ("2023-02-15 00:00:00", "2023-02-15 23:45:00", "known_missing_ID27"),
    ("2023-02-17 00:00:00", "2023-02-17 23:45:00", "known_missing_ID7"),
    ("2023-03-27 00:00:00", "2023-04-05 23:45:00", "known_missing_ID16_27"),
    ("2023-04-02 00:00:00", "2023-04-02 23:45:00", "known_missing_ID12"),
    ("2023-04-06 00:00:00", "2023-04-06 23:45:00", "known_missing_ID18_27"),
]

# Data containers
@dataclass
class PreparedMatrices:
    pressure_raw: pd.DataFrame
    pressure_diff: pd.DataFrame
    exog: Optional[pd.DataFrame]


@dataclass
class RollingFold:
    fold_id: int

    train_start: pd.Timestamp
    train_end: pd.Timestamp

    val_start: pd.Timestamp
    val_end: pd.Timestamp

    test_start: pd.Timestamp
    test_end: pd.Timestamp

    train_index: pd.DatetimeIndex
    val_index: pd.DatetimeIndex
    test_index: pd.DatetimeIndex
    normal_train_index: pd.DatetimeIndex

# Utility
def reset_output_dir(path: str) -> None:
    if RESET_OUTPUT_DIR and os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def save_json(obj: Dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def parse_pdm_id(x: object) -> str:
    return str(x).strip()


# Stage 0: Load data
def load_dataset_a(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep=";", decimal=",", engine="python")

    required_cols = {
        "ID",
        "Data Campionamento",
        "ORA Campionamento",
        "Valore",
        "Tipo Grandezza",
    }

    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset A missing columns: {missing}")

    df["ID"] = df["ID"].apply(parse_pdm_id)
    df["Tipo Grandezza"] = df["Tipo Grandezza"].astype(str).str.strip()
    df["Valore"] = pd.to_numeric(df["Valore"], errors="coerce")

    df["timestamp"] = pd.to_datetime(
        df["Data Campionamento"].astype(str)
        + " "
        + df["ORA Campionamento"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )

    df = df.dropna(subset=["timestamp", "ID", "Tipo Grandezza", "Valore"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df


def load_dataset_b(events_path: str) -> pd.DataFrame:
    if not os.path.exists(events_path):
        return pd.DataFrame(columns=["ID", "event_start", "event_end", "alarm_type"])

    events = pd.read_excel(events_path)

    col_map = {}
    for col in events.columns:
        c = str(col).strip().lower()

        if c == "id":
            col_map[col] = "ID"
        elif c in {"dal", "from", "start", "inizio"}:
            col_map[col] = "event_start"
        elif c in {"aggiornato al", "al", "to", "end", "fine"}:
            col_map[col] = "event_end"
        elif c in {"tipo allarme", "allarme", "alarm type"}:
            col_map[col] = "alarm_type"

    events = events.rename(columns=col_map)

    if "ID" not in events.columns:
        events["ID"] = "unknown"

    if "event_start" not in events.columns:
        return pd.DataFrame(columns=["ID", "event_start", "event_end", "alarm_type"])

    if "event_end" not in events.columns:
        events["event_end"] = events["event_start"]

    if "alarm_type" not in events.columns:
        events["alarm_type"] = "unknown"

    events["ID"] = events["ID"].apply(parse_pdm_id)
    events["event_start"] = pd.to_datetime(events["event_start"], errors="coerce")
    events["event_end"] = pd.to_datetime(events["event_end"], errors="coerce")
    events["event_end"] = events["event_end"].fillna(events["event_start"])

    events = events.dropna(subset=["event_start"])
    events = events.sort_values("event_start").reset_index(drop=True)

    return events


def build_event_windows(events: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, row in events.iterrows():
        rows.append(
            {
                "source": "dataset_b",
                "label": str(row.get("alarm_type", "unknown")),
                "ID": str(row.get("ID", "unknown")),
                "start": row["event_start"] - pd.Timedelta(hours=EVENT_BUFFER_HOURS),
                "end": row["event_end"] + pd.Timedelta(hours=EVENT_BUFFER_HOURS),
            }
        )

    for start, end, label in KNOWN_MISSING_PERIODS:
        rows.append(
            {
                "source": "known_missing_period",
                "label": label,
                "ID": "multiple",
                "start": pd.Timestamp(start),
                "end": pd.Timestamp(end),
            }
        )

    event_windows = pd.DataFrame(rows)

    if event_windows.empty:
        return pd.DataFrame(columns=["source", "label", "ID", "start", "end"])

    return event_windows.sort_values("start").reset_index(drop=True)


# Stage 1: Prepare pressure matrices
def prepare_matrices(df: pd.DataFrame) -> PreparedMatrices:
    pressure_long = df[df["Tipo Grandezza"] == PRESSURE_LABEL].copy()

    pressure_raw = (
        pressure_long
        .pivot_table(
            index="timestamp",
            columns="ID",
            values="Valore",
            aggfunc="mean",
        )
        .sort_index()
    )

    coverage = pressure_raw.notna().mean(axis=0)
    keep_sensors = coverage[coverage >= MIN_NON_NULL_RATIO].index.tolist()

    pressure_raw = pressure_raw[keep_sensors]
    pressure_raw = pressure_raw.interpolate(method="time", limit_direction="both")
    pressure_raw = pressure_raw.ffill().bfill()

    pressure_diff = pressure_raw.diff().dropna()

    exog = None

    if USE_TEMPERATURE_AS_EXOGENOUS:
        temp_long = df[df["Tipo Grandezza"] == TEMPERATURE_LABEL].copy()

        if not temp_long.empty:
            temp = (
                temp_long
                .groupby("timestamp")["Valore"]
                .mean()
                .to_frame("ambient_temperature")
                .sort_index()
            )

            temp = temp.reindex(pressure_raw.index)
            temp = temp.interpolate(method="time", limit_direction="both")
            temp = temp.ffill().bfill()

            temp["hour_sin"] = np.sin(2 * np.pi * temp.index.hour / 24.0)
            temp["hour_cos"] = np.cos(2 * np.pi * temp.index.hour / 24.0)

            exog = temp.reindex(pressure_diff.index)
            exog = exog.ffill().bfill()

    return PreparedMatrices(
        pressure_raw=pressure_raw,
        pressure_diff=pressure_diff,
        exog=exog,
    )


# Stage 2: Rolling folds and event exclusion
def mask_event_windows(index: pd.DatetimeIndex, event_windows: pd.DataFrame) -> pd.Series:
    mask = pd.Series(False, index=index)

    for _, row in event_windows.iterrows():
        start = pd.Timestamp(row["start"])
        end = pd.Timestamp(row["end"])
        mask |= (index >= start) & (index <= end)

    return mask


def create_rolling_folds(
    index: pd.DatetimeIndex,
    event_windows: pd.DataFrame,
) -> list[RollingFold]:
    folds = []

    start = index.min()
    end = index.max()

    initial_train_delta = pd.Timedelta(weeks=INITIAL_TRAIN_WEEKS)
    val_delta = pd.Timedelta(weeks=VAL_WEEKS)
    test_delta = pd.Timedelta(weeks=TEST_WEEKS)
    step_delta = pd.Timedelta(weeks=STEP_WEEKS)

    fold_id = 0
    train_start = start
    train_end = train_start + initial_train_delta

    while True:
        val_start = train_end
        val_end = val_start + val_delta

        test_start = val_end
        test_end = test_start + test_delta

        if test_end > end:
            break

        train_index = index[(index >= train_start) & (index < train_end)]
        val_index = index[(index >= val_start) & (index < val_end)]
        test_index = index[(index >= test_start) & (index < test_end)]

        if EXCLUDE_EVENT_WINDOWS_FROM_TRAINING:
            event_mask = mask_event_windows(train_index, event_windows)
            normal_train_index = train_index[~event_mask.values]
        else:
            normal_train_index = train_index

        if (
            len(normal_train_index) >= MIN_TRAIN_TIMESTAMPS
            and len(val_index) > 0
            and len(test_index) > 0
        ):
            folds.append(
                RollingFold(
                    fold_id=fold_id,
                    train_start=train_index.min(),
                    train_end=train_index.max(),
                    val_start=val_index.min(),
                    val_end=val_index.max(),
                    test_start=test_index.min(),
                    test_end=test_index.max(),
                    train_index=train_index,
                    val_index=val_index,
                    test_index=test_index,
                    normal_train_index=normal_train_index,
                )
            )

            fold_id += 1

        # Expanding-window backtest:
        # train_start stays fixed, train_end moves forward.
        train_end = train_end + step_delta

    if not folds:
        raise ValueError("No rolling folds were created. Check window sizes.")

    return folds

# Stage 3: Build lagged design matrix
def build_lagged_design(
    pressure_diff: pd.DataFrame,
    max_lag: int,
    exog: Optional[pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    blocks = []

    for lag in range(1, max_lag + 1):
        block = pressure_diff.shift(lag)
        block.columns = [f"{sensor}__lag{lag}" for sensor in pressure_diff.columns]
        blocks.append(block)

    if exog is not None:
        exog_block = exog.shift(1) if LAG_EXOGENOUS else exog.copy()
        exog_block = exog_block.copy()
        exog_block.columns = [f"{col}__lag1_exog" for col in exog_block.columns]
        blocks.append(exog_block)

    X = pd.concat(blocks, axis=1)
    Y = pressure_diff.copy()

    valid_index = X.dropna().index.intersection(Y.dropna().index)

    return X.loc[valid_index], Y.loc[valid_index]


def parse_feature(feature_name: str) -> Tuple[str, int, str]:
    if "__lag" in feature_name and not feature_name.endswith("_exog"):
        source, lag_str = feature_name.split("__lag")
        return source, int(lag_str), "lagged_pressure"

    return feature_name, 0, "exogenous"

# Stage 4: Sparse graph learning
def fit_lasso_graph(
    X: pd.DataFrame,
    Y: pd.DataFrame,
    train_index: pd.DatetimeIndex,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X_train = X.loc[train_index]
    Y_train = Y.loc[train_index]

    feature_names = X_train.columns.tolist()
    sensors = Y_train.columns.tolist()

    x_scaler = StandardScaler()
    X_scaled = x_scaler.fit_transform(X_train.values)

    tscv = TimeSeriesSplit(n_splits=CV_SPLITS)

    edge_rows = []
    node_rows = []

    for target in sensors:
        y = Y_train[target].values.reshape(-1, 1)

        y_scaler = StandardScaler()
        y_scaled = y_scaler.fit_transform(y).ravel()

        model = LassoCV(
            alphas=ALPHA_GRID,
            cv=tscv,
            max_iter=20000,
            random_state=42,
        )

        model.fit(X_scaled, y_scaled)

        coef = model.coef_
        nonzero = np.where(np.abs(coef) > 1e-8)[0]

        n_lagged = 0
        n_cross = 0
        n_self = 0
        n_exog = 0

        for idx in nonzero:
            feature = feature_names[idx]
            source, lag, feature_type = parse_feature(feature)

            weight = float(coef[idx])
            abs_weight = abs(weight)

            is_self_edge = feature_type == "lagged_pressure" and source == target

            if feature_type == "lagged_pressure":
                n_lagged += 1
                if is_self_edge:
                    n_self += 1
                else:
                    n_cross += 1
            else:
                n_exog += 1

            edge_rows.append(
                {
                    "source": source,
                    "target": target,
                    "lag": lag,
                    "weight": weight,
                    "abs_weight": abs_weight,
                    "feature_type": feature_type,
                    "is_self_edge": is_self_edge,
                }
            )

        node_rows.append(
            {
                "target_sensor": target,
                "alpha": float(model.alpha_),
                "n_selected_total": int(len(nonzero)),
                "n_lagged_pressure": int(n_lagged),
                "n_cross_sensor": int(n_cross),
                "n_self_lag": int(n_self),
                "n_exogenous": int(n_exog),
            }
        )

    return pd.DataFrame(edge_rows), pd.DataFrame(node_rows)

# Stage 5: Rolling graph summaries
def summarise_edge_list(edge_list: pd.DataFrame, sensors: list[str]) -> dict:
    n_possible_lagged_cross_edges = len(sensors) * (len(sensors) - 1) * MAX_LAG
    n_selected_lagged_cross_edges = len(edge_list)

    if len(edge_list) > 0:
        pair_level_density = (
            edge_list[["source", "target"]]
            .drop_duplicates()
            .shape[0]
            / (len(sensors) * (len(sensors) - 1))
        )
    else:
        pair_level_density = 0.0

    return {
        "n_selected_lagged_cross_edges": int(n_selected_lagged_cross_edges),
        "n_possible_lagged_cross_edges": int(n_possible_lagged_cross_edges),
        "lagged_cross_edge_density": float(
            n_selected_lagged_cross_edges / n_possible_lagged_cross_edges
        ),
        "pair_level_cross_sensor_density": float(pair_level_density),
    }


def build_stable_edge_summary(all_edges: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    if all_edges.empty:
        return pd.DataFrame()

    # First aggregate repeated lag edges inside each fold at pair level.
    fold_pair_strength = (
        all_edges
        .groupby(["fold_id", "source", "target"], as_index=False)
        .agg(
            fold_aggregated_abs_weight=("abs_weight", "sum"),
            strongest_single_lag_weight=("abs_weight", "max"),
            n_selected_lags=("lag", "nunique"),
            selected_lags=("lag", lambda x: ",".join(map(str, sorted(set(x))))),
        )
    )

    pair_summary = (
        fold_pair_strength
        .groupby(["source", "target"], as_index=False)
        .agg(
            fold_count=("fold_id", "nunique"),
            mean_aggregated_abs_weight=("fold_aggregated_abs_weight", "mean"),
            total_aggregated_abs_weight=("fold_aggregated_abs_weight", "sum"),
            max_aggregated_abs_weight=("fold_aggregated_abs_weight", "max"),
            mean_n_selected_lags=("n_selected_lags", "mean"),
            selected_lags=("selected_lags", lambda x: ",".join(sorted(set(",".join(x).split(","))))),
        )
    )

    pair_summary["edge_frequency"] = pair_summary["fold_count"] / n_folds

    pair_summary = pair_summary.sort_values(
        ["edge_frequency", "total_aggregated_abs_weight"],
        ascending=False,
    ).reset_index(drop=True)

    return pair_summary


def build_stable_lagged_edge_list(
    all_edges: pd.DataFrame,
    stable_pairs: pd.DataFrame,
) -> pd.DataFrame:
    if all_edges.empty or stable_pairs.empty:
        return pd.DataFrame()

    stable_pair_keys = set(
        zip(stable_pairs["source"].astype(str), stable_pairs["target"].astype(str))
    )

    stable_lagged = all_edges[
        all_edges.apply(
            lambda r: (str(r["source"]), str(r["target"])) in stable_pair_keys,
            axis=1,
        )
    ].copy()

    if stable_lagged.empty:
        return pd.DataFrame()

    stable_lagged_summary = (
        stable_lagged
        .groupby(["source", "target", "lag"], as_index=False)
        .agg(
            fold_count=("fold_id", "nunique"),
            mean_weight=("weight", "mean"),
            mean_abs_weight=("abs_weight", "mean"),
            total_abs_weight=("abs_weight", "sum"),
        )
        .sort_values(["fold_count", "total_abs_weight"], ascending=False)
        .reset_index(drop=True)
    )

    return stable_lagged_summary

# Stage 6: Main run
def run_structure_learning() -> Dict:
    reset_output_dir(OUTPUT_DIR)

    folds_dir = os.path.join(OUTPUT_DIR, "folds")
    os.makedirs(folds_dir, exist_ok=True)

    print("Loading datasets...")
    dataset_a = load_dataset_a(CSV_PATH)
    dataset_b = load_dataset_b(EVENTS_PATH)
    event_windows = build_event_windows(dataset_b)

    print("Preparing pressure matrices...")
    matrices = prepare_matrices(dataset_a)

    print("Building lagged design...")
    X, Y = build_lagged_design(
        pressure_diff=matrices.pressure_diff,
        max_lag=MAX_LAG,
        exog=matrices.exog,
    )

    print("Creating rolling folds...")
    folds = create_rolling_folds(
        index=matrices.pressure_diff.index,
        event_windows=event_windows,
    )

    sensors = Y.columns.tolist()

    all_edge_rows = []
    all_node_rows = []
    fold_summary_rows = []

    for fold in folds:
        print(f"\nFitting fold {fold.fold_id}...")

        fold_dir = os.path.join(folds_dir, f"fold_{fold.fold_id:02d}")
        os.makedirs(fold_dir, exist_ok=True)

        model_index = (
            fold.normal_train_index
            .intersection(X.index)
            .intersection(Y.index)
        )

        if len(model_index) < MIN_TRAIN_TIMESTAMPS:
            print(f"Skipping fold {fold.fold_id}: too few training timestamps.")
            continue

        edge_df_full, node_summary = fit_lasso_graph(
            X=X,
            Y=Y,
            train_index=model_index,
        )

        edge_list = edge_df_full[
            (edge_df_full["feature_type"] == "lagged_pressure")
            & (~edge_df_full["is_self_edge"])
        ].copy()

        edge_list = edge_list.sort_values("abs_weight", ascending=False)
        edge_list["fold_id"] = fold.fold_id

        node_summary["fold_id"] = fold.fold_id

        edge_list.to_csv(
            os.path.join(fold_dir, "edge_list.csv"),
            index=False,
        )

        edge_df_full.to_csv(
            os.path.join(fold_dir, "edge_list_full.csv"),
            index=False,
        )

        node_summary.to_csv(
            os.path.join(fold_dir, "node_summary.csv"),
            index=False,
        )

        fold_graph_summary = summarise_edge_list(edge_list, sensors)

        fold_summary = {
            "fold_id": fold.fold_id,

            "train_start": fold.train_start,
            "train_end": fold.train_end,
            "val_start": fold.val_start,
            "val_end": fold.val_end,
            "test_start": fold.test_start,
            "test_end": fold.test_end,

            "n_train_timestamps": int(len(fold.train_index)),
            "n_normal_train_timestamps": int(len(model_index)),
            "n_val_timestamps": int(len(fold.val_index)),
            "n_test_timestamps": int(len(fold.test_index)),

            **fold_graph_summary,
        }

        save_json(
            fold_summary,
            os.path.join(fold_dir, "fold_summary.json"),
        )

        fold_summary_rows.append(fold_summary)
        all_edge_rows.append(edge_list)
        all_node_rows.append(node_summary)

    if not all_edge_rows:
        raise ValueError("No folds produced valid structure-learning outputs.")

    all_edges = pd.concat(all_edge_rows, ignore_index=True)
    all_nodes = pd.concat(all_node_rows, ignore_index=True)
    fold_summary_df = pd.DataFrame(fold_summary_rows)

    n_valid_folds = fold_summary_df["fold_id"].nunique()

    stable_edge_summary = build_stable_edge_summary(
        all_edges=all_edges,
        n_folds=n_valid_folds,
    )

    stable_pairs = stable_edge_summary[
        stable_edge_summary["edge_frequency"] >= STABLE_EDGE_FREQUENCY_THRESHOLD
    ].copy()

    stable_lagged_edge_list = build_stable_lagged_edge_list(
        all_edges=all_edges,
        stable_pairs=stable_pairs,
    )

    pressure_raw_path = os.path.join(OUTPUT_DIR, "pressure_raw.csv")
    pressure_diff_path = os.path.join(OUTPUT_DIR, "pressure_diff_input.csv")
    event_windows_path = os.path.join(OUTPUT_DIR, "event_windows.csv")
    all_edges_path = os.path.join(OUTPUT_DIR, "all_fold_edges.csv")
    all_nodes_path = os.path.join(OUTPUT_DIR, "all_fold_node_summary.csv")
    fold_summary_path = os.path.join(OUTPUT_DIR, "fold_summary.csv")
    stable_edge_summary_path = os.path.join(OUTPUT_DIR, "stable_edge_summary.csv")
    stable_edge_list_path = os.path.join(OUTPUT_DIR, "stable_edge_list.csv")
    run_summary_path = os.path.join(OUTPUT_DIR, "run_summary.json")

    matrices.pressure_raw.to_csv(pressure_raw_path)
    matrices.pressure_diff.to_csv(pressure_diff_path)
    event_windows.to_csv(event_windows_path, index=False)
    all_edges.to_csv(all_edges_path, index=False)
    all_nodes.to_csv(all_nodes_path, index=False)
    fold_summary_df.to_csv(fold_summary_path, index=False)
    stable_edge_summary.to_csv(stable_edge_summary_path, index=False)
    stable_lagged_edge_list.to_csv(stable_edge_list_path, index=False)

    if matrices.exog is not None:
        exog_path = os.path.join(OUTPUT_DIR, "exogenous_features.csv")
        matrices.exog.to_csv(exog_path)
    else:
        exog_path = None

    run_summary = {
        "experiment_name": "rolling_diff_pressure_lasso_structure_learning",
        "description": (
            "Sparse Granger-style predictive dependency graphs learned from "
            "first-differenced pressure signals using rolling-origin evaluation. "
            "Each fold learns the dependency graph using only past training data."
        ),

        "input_csv": CSV_PATH,
        "events_file": EVENTS_PATH,

        "pressure_signal_saved": "raw pressure",
        "structure_learning_signal": "first-differenced pressure",
        "pressure_transform": "diff",

        "n_dataset_a_rows_loaded": int(len(dataset_a)),
        "n_dataset_b_events_loaded": int(len(dataset_b)),
        "n_event_windows": int(len(event_windows)),

        "n_pressure_sensors": int(len(sensors)),
        "n_raw_pressure_timestamps": int(len(matrices.pressure_raw)),
        "n_diff_pressure_timestamps": int(len(matrices.pressure_diff)),
        "n_lagged_design_timestamps": int(len(X)),

        "rolling_evaluation": True,
        "rolling_mode": "expanding_window",
        "initial_train_weeks": INITIAL_TRAIN_WEEKS,
        "val_weeks": VAL_WEEKS,
        "test_weeks": TEST_WEEKS,
        "step_weeks": STEP_WEEKS,
        "n_valid_folds": int(n_valid_folds),

        "excluded_event_windows_from_training": EXCLUDE_EVENT_WINDOWS_FROM_TRAINING,
        "event_buffer_hours": EVENT_BUFFER_HOURS,

        "max_lag": MAX_LAG,
        "min_non_null_ratio": MIN_NON_NULL_RATIO,
        "cv_splits": CV_SPLITS,
        "alpha_grid_min": float(ALPHA_GRID.min()),
        "alpha_grid_max": float(ALPHA_GRID.max()),
        "alpha_grid_size": int(len(ALPHA_GRID)),

        "use_temperature_as_exogenous": USE_TEMPERATURE_AS_EXOGENOUS,
        "lag_exogenous": LAG_EXOGENOUS,

        "mean_selected_lagged_cross_edges_per_fold": float(
            fold_summary_df["n_selected_lagged_cross_edges"].mean()
        ),
        "std_selected_lagged_cross_edges_per_fold": float(
            fold_summary_df["n_selected_lagged_cross_edges"].std()
        ),
        "mean_pair_level_cross_sensor_density": float(
            fold_summary_df["pair_level_cross_sensor_density"].mean()
        ),
        "std_pair_level_cross_sensor_density": float(
            fold_summary_df["pair_level_cross_sensor_density"].std()
        ),

        "stable_edge_frequency_threshold": STABLE_EDGE_FREQUENCY_THRESHOLD,
        "n_stable_sensor_pairs": int(len(stable_pairs)),
        "n_stable_lagged_edges": int(len(stable_lagged_edge_list)),

        "outputs": {
            "pressure_raw": pressure_raw_path,
            "pressure_diff_input": pressure_diff_path,
            "exogenous_features": exog_path,
            "event_windows": event_windows_path,
            "all_fold_edges": all_edges_path,
            "all_fold_node_summary": all_nodes_path,
            "fold_summary": fold_summary_path,
            "stable_edge_summary": stable_edge_summary_path,
            "stable_edge_list": stable_edge_list_path,
            "run_summary": run_summary_path,
            "folds_dir": folds_dir,
        },
    }

    save_json(run_summary, run_summary_path)

    print("\nDone.")
    print(f"Outputs saved to: {os.path.abspath(OUTPUT_DIR)}")

    print("\nImportant outputs:")
    print(f"- {all_edges_path}")
    print(f"- {stable_edge_summary_path}")
    print(f"- {stable_edge_list_path}")
    print(f"- {fold_summary_path}")
    print(f"- {run_summary_path}")

    print("\nKey rolling graph summary:")
    print(f"Valid folds: {run_summary['n_valid_folds']}")
    print(
        "Mean selected lagged cross-sensor edges per fold: "
        f"{run_summary['mean_selected_lagged_cross_edges_per_fold']:.2f}"
    )
    print(f"Stable sensor pairs: {run_summary['n_stable_sensor_pairs']}")
    print(f"Stable lagged edges: {run_summary['n_stable_lagged_edges']}")

    return run_summary


if __name__ == "__main__":
    run_structure_learning()