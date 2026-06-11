"""
Phase 3: Residual + formal Signal Temporal Logic monitoring + structural graph-drift monitoring.

This script consumes the outputs of:

    Phase 1: ./output/structure_learning/
    Phase 2: ./output/rolling_linear_prediction/predictions_selected_config.csv

It produces monitoring scores and calibrated thresholds for:

    1. Global residual monitoring
       - residual vector e(t)
       - squared Mahalanobis score g(t)
       - formal STL hard / rolling-mean / persistence alarms

    2. Structural graph-drift monitoring
       - baseline fold graph A0 from Phase 1 edge_list.csv
       - window graph Aw re-estimated from pressure differences
       - weighted Frobenius drift score s_F(w)
       - Jaccard drift diagnostic s_J(w)
       - formal STL hard / rolling-mean / persistence alarms

This script does not inject synthetic anomalies. It is the clean-monitoring pass.
The synthetic injection/evaluation script can import functions from this file.
"""

from __future__ import annotations

import json
import os
import shutil
import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple
from statsmodels.tsa.seasonal import STL as SeasonalSTL

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Configuration
STRUCTURE_DIR = "./output/structure_learning"
PREDICTION_DIR = "./output/rolling_linear_prediction"
PREDICTIONS_FILE = "predictions_selected_config.csv"

PRESSURE_RAW_FILE = "pressure_raw.csv"
PRESSURE_DIFF_FILE = "pressure_diff_input.csv"
FOLD_SUMMARY_FILE = "fold_summary.csv"
FOLD_EDGE_LIST_FILE = "edge_list.csv"

OUTPUT_DIR = "./output/monitoring"
RESET_OUTPUT_DIR = True

PRESSURE_TO_MBAR = 1000.0
MAX_LAG = 6

# Global residual monitor configuration.
# Stricter thresholds to reduce false positives.
GLOBAL_HARD_QUANTILE = 0.999
GLOBAL_MEAN_QUANTILE = 0.998
GLOBAL_BASE_QUANTILE = 0.985
GLOBAL_STL_WINDOW_STEPS = 12          # 3 hours for 15-min data
GLOBAL_PERSISTENCE_FRACTION = 0.75

# Structural monitor configuration.
STRUCTURAL_WINDOW_HOURS = 24         # graph re-estimation window length
STRUCTURAL_STEP_HOURS = 12           # sliding step
STRUCTURAL_HARD_QUANTILE = 0.995
STRUCTURAL_MEAN_QUANTILE = 0.985
STRUCTURAL_BASE_QUANTILE = 0.950
STRUCTURAL_STL_WINDOW_WINDOWS = 3
STRUCTURAL_PERSISTENCE_FRACTION = 0.67

# Fixed Lasso for sliding-window graph estimation. This is intentionally cheaper
# than Phase 1 LassoCV because it is run many times.
STRUCTURAL_LASSO_ALPHA = 1e-3
STRUCTURAL_MIN_WINDOW_ROWS = 96      # 1 day at 15-min frequency
STRUCTURAL_COEF_EPS = 1e-8

RANDOM_SEED = 42
EPS = 1e-12

# Data containers
@dataclass
class FoldSplit:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


@dataclass
class GlobalCalibration:
    fold_id: int
    sensors: List[str]
    residual_mean: np.ndarray
    precision: np.ndarray
    hard_threshold: float
    mean_threshold: float
    base_threshold: float
    stl_window_steps: int
    persistence_fraction: float


@dataclass
class StructuralCalibration:
    fold_id: int
    hard_threshold: float
    mean_threshold: float
    base_threshold: float
    stl_window_windows: int
    persistence_fraction: float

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


def read_time_indexed_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index)
    df.columns = df.columns.astype(str)
    return df.sort_index()


def load_fold_summary(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"fold_id", "train_start", "train_end", "val_start", "val_end", "test_start", "test_end"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"fold_summary.csv missing required columns: {missing}")
    for col in ["train_start", "train_end", "val_start", "val_end", "test_start", "test_end"]:
        df[col] = pd.to_datetime(df[col])
    return df.sort_values("fold_id").reset_index(drop=True)


def fold_rows_to_splits(fold_summary: pd.DataFrame) -> List[FoldSplit]:
    return [
        FoldSplit(
            fold_id=int(r.fold_id),
            train_start=pd.Timestamp(r.train_start),
            train_end=pd.Timestamp(r.train_end),
            val_start=pd.Timestamp(r.val_start),
            val_end=pd.Timestamp(r.val_end),
            test_start=pd.Timestamp(r.test_start),
            test_end=pd.Timestamp(r.test_end),
        )
        for r in fold_summary.itertuples(index=False)
    ]


def load_predictions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "fold_id", "timestamp", "split", "target_sensor",
        "y_true_bar", "y_pred_bar", "residual_bar",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Prediction file missing required columns: {missing}")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["target_sensor"] = df["target_sensor"].astype(str)
    df = df.sort_values(["fold_id", "split", "timestamp", "target_sensor"]).reset_index(drop=True)
    return df

# Global residual scoring
def pivot_residual_matrix(predictions: pd.DataFrame, fold_id: int, split: str) -> pd.DataFrame:
    sub = predictions[(predictions["fold_id"] == fold_id) & (predictions["split"] == split)].copy()
    if sub.empty:
        return pd.DataFrame()
    mat = sub.pivot_table(
        index="timestamp",
        columns="target_sensor",
        values="residual_bar",
        aggfunc="mean",
    ).sort_index()
    mat.columns = mat.columns.astype(str)
    return mat.dropna(axis=0, how="any")


def fit_global_calibration(
    predictions: pd.DataFrame,
    fold_id: int,
    hard_q: float = GLOBAL_HARD_QUANTILE,
    mean_q: float = GLOBAL_MEAN_QUANTILE,
    base_q: float = GLOBAL_BASE_QUANTILE,
    stl_window_steps: int = GLOBAL_STL_WINDOW_STEPS,
    persistence_fraction: float = GLOBAL_PERSISTENCE_FRACTION,
) -> GlobalCalibration:
    val_mat = pivot_residual_matrix(predictions, fold_id=fold_id, split="validation")
    if val_mat.empty:
        raise ValueError(f"No validation residual matrix for fold {fold_id}")

    sensors = val_mat.columns.astype(str).tolist()
    X = val_mat.values

    # Ledoit-Wolf is more stable than directly inverting the empirical covariance.
    lw = LedoitWolf().fit(X)
    mean = lw.location_
    precision = lw.precision_

    val_scores = mahalanobis_scores(val_mat, sensors, mean, precision)

    val_scores = stl_residual_zscore(
        val_scores,
        score_col="global_mahalanobis",
        period=96,
        trend_window=97,
        robust=True,
    )

    score = val_scores["global_mahalanobis_stl_z"].replace([np.inf, -np.inf], np.nan).dropna().values

    rolling_mean = (
        pd.Series(score)
        .rolling(stl_window_steps, min_periods=max(2, stl_window_steps // 2))
        .mean()
        .dropna()
        .values
    )

    return GlobalCalibration(
        fold_id=fold_id,
        sensors=sensors,
        residual_mean=mean,
        precision=precision,
        hard_threshold=float(np.quantile(score, hard_q)),
        mean_threshold=float(np.quantile(rolling_mean, mean_q)),
        base_threshold=float(np.quantile(score, base_q)),
        stl_window_steps=stl_window_steps,
        persistence_fraction=persistence_fraction,
    )


def mahalanobis_scores(
    residual_mat: pd.DataFrame,
    sensors: List[str],
    mean: np.ndarray,
    precision: np.ndarray,
) -> pd.DataFrame:
    mat = residual_mat.reindex(columns=sensors).dropna(axis=0, how="any")
    if mat.empty:
        return pd.DataFrame(columns=["timestamp", "global_mahalanobis"])
    X = mat.values
    centred = X - mean.reshape(1, -1)
    g = np.einsum("ij,jk,ik->i", centred, precision, centred)
    g = np.maximum(g, 0.0)
    return pd.DataFrame({"timestamp": mat.index, "global_mahalanobis": g})

# Formal Signal Temporal Logic monitor
class STLFormula:
    """Base class for a small discrete-time STL robustness evaluator.

    The monitor evaluates formulas over an already sampled signal table.  The
    semantics are quantitative: positive robustness means the formula is
    satisfied, negative robustness means it is violated, and zero is exactly on
    the boundary.

    This is intentionally a compact project-specific STL checker rather than a
    general-purpose parser.  It is enough for the hard / rolling-mean /
    persistence monitoring formulas used in this project, while keeping the
    formulas explicit and auditable in code.
    """

    def robustness(self, signals: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def evaluate(self, signals: pd.DataFrame) -> np.ndarray:
        return self.robustness(signals) > 0.0

    def __and__(self, other: "STLFormula") -> "STLFormula":
        return STLAnd(self, other)

    def __or__(self, other: "STLFormula") -> "STLFormula":
        return STLOr(self, other)

    def __invert__(self) -> "STLFormula":
        return STLNot(self)


@dataclass(frozen=True)
class STLPredicate(STLFormula):
    """Atomic STL predicate over a scalar signal.

    Supported operators: >, >=, <, <=.

    Robustness follows the standard quantitative STL convention:
        >  / >= :  robustness = x - threshold
        <  / <= :  robustness = threshold - x

    The robustness value is the same for strict and non-strict variants; they
    differ only in the Boolean boundary case (x == threshold):
        strict   (>, <)  : satisfied iff robustness  > 0
        non-strict (>=, <=): satisfied iff robustness >= 0

    evaluate() overrides the base-class default (which always uses > 0) to
    apply the correct sign test for each operator.
    """

    signal: str
    op: str
    threshold: float

    def robustness(self, signals: pd.DataFrame) -> np.ndarray:
        if self.signal not in signals.columns:
            raise KeyError(f"Signal '{self.signal}' not found in STL input signals")
        x = signals[self.signal].astype(float).to_numpy()

        if self.op in (">", ">="):
            return x - self.threshold
        if self.op in ("<", "<="):
            return self.threshold - x
        raise ValueError(f"Unsupported STL predicate operator: {self.op}")

    def evaluate(self, signals: pd.DataFrame) -> np.ndarray:
        r = self.robustness(signals)
        if self.op in (">=", "<="):
            return r >= 0.0
        return r > 0.0

    def __str__(self) -> str:
        return f"({self.signal} {self.op} {self.threshold:.6g})"


@dataclass(frozen=True)
class STLNot(STLFormula):
    child: STLFormula

    def robustness(self, signals: pd.DataFrame) -> np.ndarray:
        return -self.child.robustness(signals)

    def __str__(self) -> str:
        return f"not {self.child}"


@dataclass(frozen=True)
class STLAnd(STLFormula):
    left: STLFormula
    right: STLFormula

    def robustness(self, signals: pd.DataFrame) -> np.ndarray:
        return np.minimum(self.left.robustness(signals), self.right.robustness(signals))

    def __str__(self) -> str:
        return f"({self.left} and {self.right})"


@dataclass(frozen=True)
class STLOr(STLFormula):
    left: STLFormula
    right: STLFormula

    def robustness(self, signals: pd.DataFrame) -> np.ndarray:
        return np.maximum(self.left.robustness(signals), self.right.robustness(signals))

    def __str__(self) -> str:
        return f"({self.left} or {self.right})"




def confirm_alarm_runs(candidate: np.ndarray, min_run_length: int = 2) -> np.ndarray:
    """Keep candidate alarms only when their run length is at least min_run_length.

    This preserves the behaviour of the original implementation: if a run has
    length at least two, every timestamp in that run is marked as confirmed,
    including the first timestamp of the run.
    """
    candidate = np.asarray(candidate, dtype=bool)
    confirmed = np.zeros(len(candidate), dtype=bool)

    run_start = None
    for i, v in enumerate(candidate):
        if v and run_start is None:
            run_start = i
        elif not v and run_start is not None:
            run_len = i - run_start
            if run_len >= min_run_length:
                confirmed[run_start:i] = True
            run_start = None

    if run_start is not None:
        run_len = len(candidate) - run_start
        if run_len >= min_run_length:
            confirmed[run_start:] = True

    return confirmed


def apply_formal_stl_monitor(
    scores: pd.DataFrame,
    score_col: str,
    hard_threshold: float,
    mean_threshold: float,
    base_threshold: float,
    window: int,
    persistence_fraction: float,
    require_consecutive: bool = True,
) -> pd.DataFrame:
    """Evaluate the anomaly rules using an explicit STL robustness monitor.

    The monitored signal is x(t).  Two auxiliary causal signals are computed:

        m(t) = mean of x over the last `window` samples
        p(t) = fraction of the last `window` samples where x > base_threshold

    The anomaly formula checked at each timestamp is

        psi_global = psi_hard OR (psi_mean AND psi_persist)

    where

        psi_hard    := x > hard_threshold
        psi_mean    := m > mean_threshold
        psi_persist := p > persistence_fraction

    This is the violation form of the corresponding normal-behaviour STL
    properties.  Positive robustness means the anomaly formula is satisfied,
    i.e. a temporal rule has been violated.
    """
    if scores.empty:
        return scores.copy()
    if window <= 0:
        raise ValueError("window must be positive")

    out = scores.copy().sort_values("timestamp").reset_index(drop=True)
    x = out[score_col].astype(float)

    min_periods = max(2, window // 2)

    # Causal auxiliary signals used by the formal STL predicates.
    out["rolling_mean_score"] = x.rolling(window, min_periods=min_periods).mean()
    out["base_exceedance"] = x > base_threshold
    out["rolling_exceedance_fraction"] = (
        out["base_exceedance"].astype(float)
        .rolling(window, min_periods=min_periods)
        .mean()
    )

    stl_signals = pd.DataFrame(
        {
            "x": x,
            "m": out["rolling_mean_score"].astype(float),
            "p": out["rolling_exceedance_fraction"].astype(float),
        },
        index=out.index,
    )

    # Formal STL anomaly formulas, written as violation predicates.
    psi_hard = STLPredicate("x", ">", hard_threshold)
    psi_mean = STLPredicate("m", ">", mean_threshold)
    psi_persist = STLPredicate("p", ">", persistence_fraction)
    psi_candidate = psi_hard | (psi_mean & psi_persist)

    hard_robustness = psi_hard.robustness(stl_signals)
    mean_robustness = psi_mean.robustness(stl_signals)
    persist_robustness = psi_persist.robustness(stl_signals)
    candidate_robustness = psi_candidate.robustness(stl_signals)

    out["hard_alarm"] = np.nan_to_num(hard_robustness, nan=-np.inf) > 0.0
    out["mean_alarm"] = np.nan_to_num(mean_robustness, nan=-np.inf) > 0.0
    out["persistence_alarm"] = np.nan_to_num(persist_robustness, nan=-np.inf) > 0.0
    out["candidate_alarm"] = np.nan_to_num(candidate_robustness, nan=-np.inf) > 0.0

    if require_consecutive:
        out["stl_alarm"] = confirm_alarm_runs(out["candidate_alarm"].to_numpy(dtype=bool), min_run_length=2)
    else:
        out["stl_alarm"] = out["candidate_alarm"]

    # Robustness diagnostics.  Positive values mean violation/anomaly evidence;
    # negative values mean the corresponding property is still satisfied.
    out["hard_robustness"] = hard_robustness
    out["mean_robustness"] = mean_robustness
    out["persistence_robustness"] = persist_robustness
    out["candidate_robustness"] = candidate_robustness

    # Keep the old margin columns for compatibility with existing analysis code.
    out["hard_margin"] = -out["hard_robustness"]
    out["mean_margin"] = -out["mean_robustness"]
    out["persistence_margin"] = -out["persistence_robustness"]
    out["stl_robustness_proxy"] = out["candidate_robustness"]

    out["stl_formula_hard"] = str(psi_hard)
    out["stl_formula_mean"] = str(psi_mean)
    out["stl_formula_persist"] = str(psi_persist)
    out["stl_formula_candidate"] = str(psi_candidate)

    return out


def apply_stl_monitor(
    scores: pd.DataFrame,
    score_col: str,
    hard_threshold: float,
    mean_threshold: float,
    base_threshold: float,
    window: int,
    persistence_fraction: float,
    require_consecutive: bool = True,
) -> pd.DataFrame:
    """Backward-compatible wrapper around the formal STL monitor.

    Existing Phase 4 scripts import apply_stl_monitor, so this wrapper keeps the
    public function name unchanged while replacing the internals with formal STL
    formula evaluation.
    """
    return apply_formal_stl_monitor(
        scores=scores,
        score_col=score_col,
        hard_threshold=hard_threshold,
        mean_threshold=mean_threshold,
        base_threshold=base_threshold,
        window=window,
        persistence_fraction=persistence_fraction,
        require_consecutive=require_consecutive,
    )

def compute_global_monitor_for_fold(predictions: pd.DataFrame, fold_id: int) -> Tuple[pd.DataFrame, Dict]:
    calib = fit_global_calibration(predictions, fold_id)
    frames = []

    for split in ["validation", "test"]:
        residual_mat = pivot_residual_matrix(predictions, fold_id, split)
        score_df = mahalanobis_scores(
            residual_mat,
            calib.sensors,
            calib.residual_mean,
            calib.precision,
        )

        score_df = stl_residual_zscore(
            score_df,
            score_col="global_mahalanobis",
            period=96,
            trend_window=97,
            robust=True,
        )
        if score_df.empty:
            continue
        score_df.insert(0, "fold_id", fold_id)
        score_df.insert(1, "split", split)
        monitored = apply_stl_monitor(
            scores=score_df,
            score_col="global_mahalanobis_stl_z",
            hard_threshold=calib.hard_threshold,
            mean_threshold=calib.mean_threshold,
            base_threshold=calib.base_threshold,
            window=calib.stl_window_steps,
            persistence_fraction=calib.persistence_fraction,
        )
        frames.append(monitored)

    summary = {
        "fold_id": fold_id,
        "n_sensors": len(calib.sensors),
        "global_hard_threshold": calib.hard_threshold,
        "global_mean_threshold": calib.mean_threshold,
        "global_base_threshold": calib.base_threshold,
        "global_stl_window_steps": calib.stl_window_steps,
        "global_persistence_fraction": calib.persistence_fraction,
    }
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), summary

# Structural graph drift
def load_fold_edge_list(fold_id: int, structure_dir: str = STRUCTURE_DIR) -> pd.DataFrame:
    path = os.path.join(structure_dir, "folds", f"fold_{fold_id:02d}", FOLD_EDGE_LIST_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing fold edge list: {path}")
    df = pd.read_csv(path)
    if df.empty:
        return pd.DataFrame(columns=["source", "target", "abs_weight", "lag"])
    df["source"] = df["source"].astype(str)
    df["target"] = df["target"].astype(str)
    if "abs_weight" not in df.columns:
        df["abs_weight"] = df.get("weight", 0.0).abs()
    df["abs_weight"] = pd.to_numeric(df["abs_weight"], errors="coerce").fillna(0.0)
    return df


def edge_list_to_adjacency(edge_df: pd.DataFrame, sensors: List[str]) -> pd.DataFrame:
    A = pd.DataFrame(0.0, index=sensors, columns=sensors)
    if edge_df.empty:
        return A
    sub = edge_df.copy()
    if "feature_type" in sub.columns:
        sub = sub[sub["feature_type"].astype(str) == "lagged_pressure"]
    if "is_self_edge" in sub.columns:
        sub = sub[~sub["is_self_edge"].astype(bool)]
    grouped = sub.groupby(["source", "target"], as_index=False)["abs_weight"].sum()
    for r in grouped.itertuples(index=False):
        if str(r.source) in A.index and str(r.target) in A.columns and str(r.source) != str(r.target):
            A.loc[str(r.source), str(r.target)] = float(r.abs_weight)
    return A


def build_lagged_matrix_for_window(pressure_diff_window: pd.DataFrame, max_lag: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    blocks = []
    for lag in range(1, max_lag + 1):
        block = pressure_diff_window.shift(lag)
        block.columns = [f"{c}__lag{lag}" for c in pressure_diff_window.columns]
        blocks.append(block)
    X = pd.concat(blocks, axis=1)
    Y = pressure_diff_window.copy()
    valid = X.dropna().index.intersection(Y.dropna().index)
    return X.loc[valid], Y.loc[valid]


def parse_lag_feature(name: str) -> Tuple[str, int]:
    source, lag_s = name.split("__lag")
    return source, int(lag_s)


def estimate_window_graph_fixed_lasso(
    pressure_diff: pd.DataFrame,
    window_index: pd.DatetimeIndex,
    sensors: List[str],
    alpha: float = STRUCTURAL_LASSO_ALPHA,
    max_lag: int = MAX_LAG,
) -> pd.DataFrame:
    window_df = pressure_diff.reindex(window_index).dropna(axis=0, how="any")
    window_df = window_df.reindex(columns=sensors).dropna(axis=0, how="any")

    if len(window_df) < max(STRUCTURAL_MIN_WINDOW_ROWS, max_lag + 10):
        return pd.DataFrame(columns=["source", "target", "lag", "weight", "abs_weight"])

    X, Y = build_lagged_matrix_for_window(window_df, max_lag)
    if X.empty or len(X) < max(STRUCTURAL_MIN_WINDOW_ROWS // 2, max_lag + 10):
        return pd.DataFrame(columns=["source", "target", "lag", "weight", "abs_weight"])

    x_scaler = StandardScaler()
    X_scaled = x_scaler.fit_transform(X.values)
    features = X.columns.astype(str).tolist()

    rows = []
    for target in sensors:
        y = Y[target].values.reshape(-1, 1)
        y_scaler = StandardScaler()
        y_scaled = y_scaler.fit_transform(y).ravel()

        model = Lasso(alpha=alpha, max_iter=10000, random_state=RANDOM_SEED)
        model.fit(X_scaled, y_scaled)

        for idx in np.where(np.abs(model.coef_) > STRUCTURAL_COEF_EPS)[0]:
            source, lag = parse_lag_feature(features[idx])
            if source == target:
                continue
            rows.append(
                {
                    "source": source,
                    "target": target,
                    "lag": lag,
                    "weight": float(model.coef_[idx]),
                    "abs_weight": float(abs(model.coef_[idx])),
                }
            )

    return pd.DataFrame(rows)


def weighted_frobenius_drift(A0: pd.DataFrame, Aw: pd.DataFrame) -> float:
    sensors = A0.index.astype(str).tolist()
    B = Aw.reindex(index=sensors, columns=sensors).fillna(0.0)
    num = np.linalg.norm((B.values - A0.values), ord="fro")
    den = np.linalg.norm(A0.values, ord="fro") + EPS
    return float(num / den)


def jaccard_drift(A0: pd.DataFrame, Aw: pd.DataFrame) -> float:
    A0_edges = set(zip(*np.where(A0.values > 0)))
    B = Aw.reindex(index=A0.index, columns=A0.columns).fillna(0.0)
    Aw_edges = set(zip(*np.where(B.values > 0)))
    union = A0_edges | Aw_edges
    if not union:
        return 0.0
    inter = A0_edges & Aw_edges
    return float(1.0 - len(inter) / len(union))


def iter_sliding_windows(start: pd.Timestamp, end: pd.Timestamp, window_hours: int, step_hours: int) -> Iterable[Tuple[pd.Timestamp, pd.Timestamp]]:
    window = pd.Timedelta(hours=window_hours)
    step = pd.Timedelta(hours=step_hours)
    cur = start
    while cur + window <= end:
        yield cur, cur + window
        cur += step


def compute_structural_scores_for_split(
    pressure_diff: pd.DataFrame,
    baseline_A: pd.DataFrame,
    split_start: pd.Timestamp,
    split_end: pd.Timestamp,
    fold_id: int,
    split: str,
    window_hours: int = STRUCTURAL_WINDOW_HOURS,
    step_hours: int = STRUCTURAL_STEP_HOURS,
) -> pd.DataFrame:
    sensors = baseline_A.index.astype(str).tolist()
    rows = []
    for w_start, w_end in iter_sliding_windows(split_start, split_end, window_hours, step_hours):
        idx = pressure_diff.index[(pressure_diff.index >= w_start) & (pressure_diff.index < w_end)]
        edge_df = estimate_window_graph_fixed_lasso(pressure_diff, idx, sensors)
        Aw = edge_list_to_adjacency(edge_df, sensors)
        rows.append(
            {
                "fold_id": fold_id,
                "split": split,
                "window_start": w_start,
                "window_end": w_end,
                "timestamp": w_end,
                "structural_frobenius": weighted_frobenius_drift(baseline_A, Aw),
                "structural_jaccard": jaccard_drift(baseline_A, Aw),
                "n_window_edges": int((Aw.values > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def fit_structural_calibration(validation_scores: pd.DataFrame, fold_id: int) -> StructuralCalibration:
    if validation_scores.empty:
        # Conservative fallback; should rarely happen.
        return StructuralCalibration(
            fold_id=fold_id,
            hard_threshold=float("inf"),
            mean_threshold=float("inf"),
            base_threshold=float("inf"),
            stl_window_windows=STRUCTURAL_STL_WINDOW_WINDOWS,
            persistence_fraction=STRUCTURAL_PERSISTENCE_FRACTION,
        )
    score = validation_scores["structural_frobenius"].astype(float).values
    rolling_mean = pd.Series(score).rolling(STRUCTURAL_STL_WINDOW_WINDOWS, min_periods=1).mean().values
    return StructuralCalibration(
        fold_id=fold_id,
        hard_threshold=float(np.quantile(score, STRUCTURAL_HARD_QUANTILE)),
        mean_threshold=float(np.quantile(rolling_mean, STRUCTURAL_MEAN_QUANTILE)),
        base_threshold=float(np.quantile(score, STRUCTURAL_BASE_QUANTILE)),
        stl_window_windows=STRUCTURAL_STL_WINDOW_WINDOWS,
        persistence_fraction=STRUCTURAL_PERSISTENCE_FRACTION,
    )


def compute_structural_monitor_for_fold(
    pressure_diff: pd.DataFrame,
    fold: FoldSplit,
    sensors: List[str],
    structure_dir: str = STRUCTURE_DIR,
) -> Tuple[pd.DataFrame, Dict]:
    baseline_edges = load_fold_edge_list(fold.fold_id, structure_dir)
    A0 = edge_list_to_adjacency(baseline_edges, sensors)

    val_scores = compute_structural_scores_for_split(
        pressure_diff, A0, fold.val_start, fold.val_end, fold.fold_id, "validation"
    )
    calib = fit_structural_calibration(val_scores, fold.fold_id)

    frames = []
    for split, start, end in [
        ("validation", fold.val_start, fold.val_end),
        ("test", fold.test_start, fold.test_end),
    ]:
        scores = compute_structural_scores_for_split(
            pressure_diff, A0, start, end, fold.fold_id, split
        )
        if scores.empty:
            continue
        monitored = apply_stl_monitor(
            scores=scores,
            score_col="structural_frobenius",
            hard_threshold=calib.hard_threshold,
            mean_threshold=calib.mean_threshold,
            base_threshold=calib.base_threshold,
            window=calib.stl_window_windows,
            persistence_fraction=calib.persistence_fraction,
        )
        monitored = monitored.rename(columns={
            "hard_alarm": "struct_hard_alarm",
            "mean_alarm": "struct_mean_alarm",
            "persistence_alarm": "struct_persistence_alarm",
            "stl_alarm": "struct_alarm",
            "rolling_mean_score": "struct_rolling_mean_score",
            "base_exceedance": "struct_base_exceedance",
            "rolling_exceedance_fraction": "struct_rolling_exceedance_fraction",
            "stl_robustness_proxy": "struct_robustness_proxy",
        })
        frames.append(monitored)

    summary = {
        "fold_id": fold.fold_id,
        "structural_hard_threshold": calib.hard_threshold,
        "structural_mean_threshold": calib.mean_threshold,
        "structural_base_threshold": calib.base_threshold,
        "structural_stl_window_windows": calib.stl_window_windows,
        "structural_persistence_fraction": calib.persistence_fraction,
    }
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), summary

def stl_residual_zscore(
    scores: pd.DataFrame,
    score_col: str,
    period: int = 96,          # 96 timestamps = 1 day for 15-min data
    trend_window: int = 97,
    robust: bool = True,
) -> pd.DataFrame:
    """
    Decompose the score into trend + daily seasonality + residual,
    then convert the residual into a robust z-score.

    This is closer to a real STL-style detector than thresholding
    the raw Mahalanobis score directly.
    """
    if scores.empty:
        return scores.copy()

    out = scores.copy().sort_values("timestamp").reset_index(drop=True)
    x = out[score_col].astype(float)

    # STL needs enough data. If too short, fall back to rolling median.
    if len(x) >= 2 * period:
        stl = SeasonalSTL(
            x,
            period=period,
            trend=trend_window,
            robust=robust,
        )
        res = stl.fit()
        out[f"{score_col}_trend"] = res.trend
        out[f"{score_col}_seasonal"] = res.seasonal
        out[f"{score_col}_resid"] = res.resid
    else:
        baseline = x.rolling(period, min_periods=max(4, period // 4)).median()
        baseline = baseline.bfill().ffill()
        out[f"{score_col}_trend"] = baseline
        out[f"{score_col}_seasonal"] = 0.0
        out[f"{score_col}_resid"] = x - baseline

    resid = out[f"{score_col}_resid"].astype(float)

    med = float(np.nanmedian(resid))
    mad = float(np.nanmedian(np.abs(resid - med)))
    scale = 1.4826 * mad

    if not np.isfinite(scale) or scale < EPS:
        scale = float(np.nanstd(resid))
    if not np.isfinite(scale) or scale < EPS:
        scale = 1.0

    out[f"{score_col}_stl_z"] = (resid - med) / scale
    return out

# Metric helpers for labelled synthetic data
def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    fn = int(np.sum(y_true & ~y_pred))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
    }


def main() -> None:
    reset_dir(OUTPUT_DIR)

    predictions_path = os.path.join(PREDICTION_DIR, PREDICTIONS_FILE)
    pressure_diff_path = os.path.join(STRUCTURE_DIR, PRESSURE_DIFF_FILE)
    fold_summary_path = os.path.join(STRUCTURE_DIR, FOLD_SUMMARY_FILE)

    print("Loading Phase 2 selected predictions...")
    predictions = load_predictions(predictions_path)

    print("Loading Phase 1 pressure differences and folds...")
    pressure_diff = read_time_indexed_csv(pressure_diff_path)
    fold_summary = load_fold_summary(fold_summary_path)
    folds = fold_rows_to_splits(fold_summary)
    sensors = sorted(predictions["target_sensor"].astype(str).unique().tolist())

    global_frames = []
    global_threshold_rows = []
    structural_frames = []
    structural_threshold_rows = []

    for fold in folds:
        if fold.fold_id not in set(predictions["fold_id"].unique()):
            continue

        print(f"Computing global residual monitor for fold {fold.fold_id}...")
        g_df, g_summary = compute_global_monitor_for_fold(predictions, fold.fold_id)
        if not g_df.empty:
            global_frames.append(g_df)
            global_threshold_rows.append(g_summary)

        print(f"Computing structural monitor for fold {fold.fold_id}...")
        s_df, s_summary = compute_structural_monitor_for_fold(pressure_diff, fold, sensors)
        if not s_df.empty:
            structural_frames.append(s_df)
            structural_threshold_rows.append(s_summary)

    global_scores = pd.concat(global_frames, ignore_index=True) if global_frames else pd.DataFrame()
    structural_scores = pd.concat(structural_frames, ignore_index=True) if structural_frames else pd.DataFrame()
    global_thresholds = pd.DataFrame(global_threshold_rows)
    structural_thresholds = pd.DataFrame(structural_threshold_rows)

    global_scores.to_csv(os.path.join(OUTPUT_DIR, "global_residual_monitor_scores.csv"), index=False)
    structural_scores.to_csv(os.path.join(OUTPUT_DIR, "structural_graph_drift_scores.csv"), index=False)
    global_thresholds.to_csv(os.path.join(OUTPUT_DIR, "global_monitor_thresholds.csv"), index=False)
    structural_thresholds.to_csv(os.path.join(OUTPUT_DIR, "structural_monitor_thresholds.csv"), index=False)

    clean_summary = {
        "experiment_name": "phase3_residual_formal_stl_structural_monitoring_clean",
        "input_predictions": predictions_path,
        "global_monitor": {
            "score": (
                "squared Mahalanobis distance of residual vector e(t), "
                "followed by seasonal-trend decomposition and robust residual z-score normalisation"
            ),
            "hard_quantile": GLOBAL_HARD_QUANTILE,
            "mean_quantile": GLOBAL_MEAN_QUANTILE,
            "base_quantile": GLOBAL_BASE_QUANTILE,
            "stl_window_steps": GLOBAL_STL_WINDOW_STEPS,
            "persistence_fraction": GLOBAL_PERSISTENCE_FRACTION,
        },
        "structural_monitor": {
            "score": "weighted Frobenius drift between fold graph A0 and sliding-window graph Aw",
            "diagnostic": "Jaccard edge-set drift",
            "window_hours": STRUCTURAL_WINDOW_HOURS,
            "step_hours": STRUCTURAL_STEP_HOURS,
            "lasso_alpha": STRUCTURAL_LASSO_ALPHA,
            "hard_quantile": STRUCTURAL_HARD_QUANTILE,
            "mean_quantile": STRUCTURAL_MEAN_QUANTILE,
            "base_quantile": STRUCTURAL_BASE_QUANTILE,
            "stl_window_windows": STRUCTURAL_STL_WINDOW_WINDOWS,
            "persistence_fraction": STRUCTURAL_PERSISTENCE_FRACTION,
        },
        "n_folds_processed": int(global_thresholds["fold_id"].nunique()) if not global_thresholds.empty else 0,
        "n_global_score_rows": int(len(global_scores)),
        "n_structural_score_rows": int(len(structural_scores)),
        "outputs": {
            "global_scores": os.path.join(OUTPUT_DIR, "global_residual_monitor_scores.csv"),
            "structural_scores": os.path.join(OUTPUT_DIR, "structural_graph_drift_scores.csv"),
            "global_thresholds": os.path.join(OUTPUT_DIR, "global_monitor_thresholds.csv"),
            "structural_thresholds": os.path.join(OUTPUT_DIR, "structural_monitor_thresholds.csv"),
        },
    }
    save_json(clean_summary, os.path.join(OUTPUT_DIR, "run_summary.json"))

    print("\nDone.")
    print(f"Outputs saved to: {os.path.abspath(OUTPUT_DIR)}")
    print("Key files:")
    print("- global_residual_monitor_scores.csv")
    print("- structural_graph_drift_scores.csv")
    print("- global_monitor_thresholds.csv")
    print("- structural_monitor_thresholds.csv")


if __name__ == "__main__":
    main()
