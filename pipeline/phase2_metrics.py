"""
Phase 2B: Paired significance analysis of the rolling-origin prediction results.

Consumes the Phase 2 outputs:
    ./output/rolling_linear_prediction/fold_config_summary.csv
    ./output/rolling_linear_prediction/selected_k_per_fold.csv

and produces, on the TEST split, the three pieces of variance evidence that the
single-point MAE table omits:

    1. Win count   - folds where the graph-selected model beats each baseline.
    2. Spread      - per-fold MAE mean, std, and IQR for each model.
    3. Paired test - Wilcoxon signed-rank p-value, graph vs all-sensor and
                     graph vs self-history, over the paired per-fold MAEs.

The graph-selected configuration is reconstructed by joining selected_k_per_fold
onto the fixed-k rows of fold_config_summary, so it matches the deployed pipeline
(k chosen per fold on validation MAE), not a single global k.

Output:
    ./output/rolling_linear_prediction/prediction_significance_summary.csv
    ./output/rolling_linear_prediction/prediction_paired_fold_maes.csv
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.stats import wilcoxon
    _HAVE_SCIPY = True
except ImportError:  # pragma: no cover
    _HAVE_SCIPY = False

# Configuration
INPUT_DIR = "./output/rolling_linear_prediction"
FOLD_CONFIG_FILE = "fold_config_summary.csv"
SELECTED_K_FILE = "selected_k_per_fold.csv"

MAE_COL = "pressure_mean_abs_residual_mbar"

SELF_MODEL = "self_history_ridge"
ALL_MODEL = "all_sensor_temporal_ridge"
GRAPH_MODEL = "graph_temporal_ridge"

SUMMARY_OUT = "prediction_significance_summary.csv"
PAIRED_OUT = "prediction_paired_fold_maes.csv"


# Loading and reconstruction
def load_test_configs(input_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    fc_path = os.path.join(input_dir, FOLD_CONFIG_FILE)
    sk_path = os.path.join(input_dir, SELECTED_K_FILE)

    if not os.path.exists(fc_path):
        raise FileNotFoundError(f"Missing {fc_path}. Run Phase 2 first.")
    if not os.path.exists(sk_path):
        raise FileNotFoundError(f"Missing {sk_path}. Run Phase 2 first.")

    fold_config = pd.read_csv(fc_path)
    selected_k = pd.read_csv(sk_path)

    if MAE_COL not in fold_config.columns:
        raise ValueError(f"{FOLD_CONFIG_FILE} is missing column {MAE_COL!r}.")

    test = fold_config[fold_config["split"] == "test"].copy()
    if test.empty:
        raise ValueError("No test-split rows found in fold_config_summary.csv.")

    return test, selected_k


def build_paired_frame(
    test: pd.DataFrame,
    selected_k: pd.DataFrame,
) -> pd.DataFrame:
    """One row per fold with the three models' test MAEs side by side."""
    self_h = (
        test[test["model_name"] == SELF_MODEL][["fold_id", MAE_COL]]
        .rename(columns={MAE_COL: "self_history"})
    )
    all_s = (
        test[test["model_name"] == ALL_MODEL][["fold_id", MAE_COL]]
        .rename(columns={MAE_COL: "all_sensor"})
    )

    graph = test[test["model_name"] == GRAPH_MODEL].copy()
    if graph.empty:
        raise ValueError("No graph_temporal_ridge rows in the test split.")
    graph["k"] = pd.to_numeric(graph["k"], errors="coerce").astype("Int64")

    sel = graph.merge(
        selected_k[["fold_id", "selected_k"]],
        on="fold_id",
        how="inner",
    )
    sel = sel[sel["k"] == sel["selected_k"]]
    sel = sel[["fold_id", MAE_COL, "selected_k"]].rename(
        columns={MAE_COL: "graph_selected"}
    )

    if sel.empty:
        raise ValueError(
            "Join produced no graph-selected rows. Check that the k values in "
            "selected_k_per_fold.csv exist among the fixed-k rows of "
            "fold_config_summary.csv."
        )

    paired = (
        self_h.merge(all_s, on="fold_id", how="inner")
        .merge(sel, on="fold_id", how="inner")
        .sort_values("fold_id")
        .reset_index(drop=True)
    )

    # Signed per-fold gaps (negative => graph is better, i.e. lower MAE).
    paired["graph_minus_all"] = paired["graph_selected"] - paired["all_sensor"]
    paired["graph_minus_self"] = paired["graph_selected"] - paired["self_history"]

    return paired


# Statistics
def spread_table(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, col in [
        ("self_history", "self_history"),
        ("all_sensor", "all_sensor"),
        ("graph_selected", "graph_selected"),
    ]:
        v = paired[col].to_numpy(dtype=float)
        rows.append(
            {
                "model": label,
                "n_folds": len(v),
                "mean_mae_mbar": float(np.mean(v)),
                "std_mae_mbar": float(np.std(v, ddof=1)),
                "median_mae_mbar": float(np.median(v)),
                "iqr_low_mbar": float(np.percentile(v, 25)),
                "iqr_high_mbar": float(np.percentile(v, 75)),
                "min_mae_mbar": float(np.min(v)),
                "max_mae_mbar": float(np.max(v)),
            }
        )
    return pd.DataFrame(rows)


def paired_comparison(
    paired: pd.DataFrame,
    graph_col: str,
    baseline_col: str,
) -> Dict[str, object]:
    g = paired[graph_col].to_numpy(dtype=float)
    b = paired[baseline_col].to_numpy(dtype=float)
    diff = g - b

    n = len(diff)
    wins = int(np.sum(g < b))          # folds where graph has strictly lower MAE
    ties = int(np.sum(g == b))
    losses = n - wins - ties

    result: Dict[str, object] = {
        "comparison": f"graph_selected_vs_{baseline_col}",
        "n_folds": n,
        "graph_wins": wins,
        "ties": ties,
        "baseline_wins": losses,
        "mean_diff_mbar": float(np.mean(diff)),
        "median_diff_mbar": float(np.median(diff)),
        "std_diff_mbar": float(np.std(diff, ddof=1)),
    }

    if _HAVE_SCIPY:
        # Two-sided by default; report it and the one-sided "graph is lower" p.
        try:
            w_stat, p_two = wilcoxon(g, b)
            _, p_less = wilcoxon(g, b, alternative="less")
            result["wilcoxon_W"] = float(w_stat)
            result["wilcoxon_p_two_sided"] = float(p_two)
            result["wilcoxon_p_graph_lower"] = float(p_less)
        except ValueError as exc:
            # e.g. all differences zero
            result["wilcoxon_W"] = np.nan
            result["wilcoxon_p_two_sided"] = np.nan
            result["wilcoxon_p_graph_lower"] = np.nan
            result["wilcoxon_note"] = str(exc)
    else:
        result["wilcoxon_W"] = np.nan
        result["wilcoxon_p_two_sided"] = np.nan
        result["wilcoxon_p_graph_lower"] = np.nan
        result["wilcoxon_note"] = "scipy not installed"

    return result


# Reporting
def print_report(
    paired: pd.DataFrame,
    spread: pd.DataFrame,
    comparisons: List[Dict[str, object]],
) -> None:
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", lambda x: f"{x:.5f}")

    print("\n" + "=" * 68)
    print("PHASE 2B: PAIRED PREDICTION SIGNIFICANCE (TEST SPLIT)")
    print("=" * 68)

    print(f"\nPaired per-fold test MAE (mBar), {len(paired)} folds:")
    show_cols = [
        "fold_id",
        "self_history",
        "all_sensor",
        "graph_selected",
        "selected_k",
    ]
    print(paired[show_cols].to_string(index=False))

    print("\n--- Spread (option 2) ---")
    print(
        spread[
            [
                "model",
                "mean_mae_mbar",
                "std_mae_mbar",
                "iqr_low_mbar",
                "iqr_high_mbar",
            ]
        ].to_string(index=False)
    )

    print("\n--- Win count (option 1) + Wilcoxon (option 3) ---")
    for c in comparisons:
        line = (
            f"\n{c['comparison']}:\n"
            f"  graph wins {c['graph_wins']}/{c['n_folds']} folds "
            f"(ties {c['ties']}, baseline {c['baseline_wins']})\n"
            f"  mean per-fold gap {c['mean_diff_mbar']:+.5f} mBar "
            f"(negative = graph lower)\n"
        )
        if not np.isnan(c.get("wilcoxon_p_two_sided", np.nan)):
            line += (
                f"  Wilcoxon W={c['wilcoxon_W']:.1f}  "
                f"p(two-sided)={c['wilcoxon_p_two_sided']:.4f}  "
                f"p(graph lower)={c['wilcoxon_p_graph_lower']:.4f}"
            )
        else:
            line += f"  Wilcoxon unavailable: {c.get('wilcoxon_note', 'n/a')}"
        print(line)

    # Pooled grand mean note: the report table pools all predictions, which is a
    # slightly different statistic from the mean of per-fold MAEs used here.
    print("\n--- Note on numbers ---")
    print(
        "These means are the mean of per-fold MAEs (what the paired test "
        "operates on).\nIf the report table pools all prediction points "
        "instead, values differ at the\nfourth decimal; report whichever you "
        "use consistently."
    )
    print("=" * 68 + "\n")


def main() -> None:
    test, selected_k = load_test_configs(INPUT_DIR)
    paired = build_paired_frame(test, selected_k)
    spread = spread_table(paired)

    comparisons = [
        paired_comparison(paired, "graph_selected", "all_sensor"),
        paired_comparison(paired, "graph_selected", "self_history"),
    ]

    print_report(paired, spread, comparisons)

    paired_path = os.path.join(INPUT_DIR, PAIRED_OUT)
    summary_path = os.path.join(INPUT_DIR, SUMMARY_OUT)

    paired.to_csv(paired_path, index=False)
    pd.DataFrame(comparisons).to_csv(summary_path, index=False)

    print(f"Paired per-fold MAEs saved to: {os.path.abspath(paired_path)}")
    print(f"Comparison summary saved to:   {os.path.abspath(summary_path)}")


if __name__ == "__main__":
    main()
