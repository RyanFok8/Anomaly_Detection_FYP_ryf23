from __future__ import annotations

import json
import os
import shutil
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

# Configuration
STRUCTURE_DIR = "./output/structure_learning"
VIS_DIR = "./output/structure_learning_report_outputs"

RESET_VIS_DIR = True

ALL_EDGES_FILE = "all_fold_edges.csv"
STABLE_EDGE_FILE = "stable_edge_list.csv"
STABLE_EDGE_SUMMARY_FILE = "stable_edge_summary.csv"
FOLD_SUMMARY_FILE = "fold_summary.csv"
EVENT_WINDOWS_FILE = "event_windows.csv"
RUN_SUMMARY_FILE = "run_summary.json"

TOP_K_EDGES = 30
TOP_K_PARENT_ROWS = 50

# Utility
def reset_dir(path: str) -> None:
    if RESET_VIS_DIR and os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def read_csv_if_exists(path: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def read_json_if_exists(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


# Graph summaries
def build_pair_strengths(edge_df: pd.DataFrame) -> pd.DataFrame:
    if edge_df.empty:
        return pd.DataFrame()

    if {"mean_abs_weight", "total_abs_weight"}.issubset(edge_df.columns):
        weight_col = "total_abs_weight"
        mean_col = "mean_abs_weight"
    elif "abs_weight" in edge_df.columns:
        weight_col = "abs_weight"
        mean_col = "abs_weight"
    else:
        raise ValueError("Edge dataframe must contain abs_weight or total_abs_weight.")

    agg_dict = {
        "aggregated_abs_weight": (weight_col, "sum"),
        "mean_abs_weight": (mean_col, "mean"),
    }

    if "lag" in edge_df.columns:
        agg_dict["n_selected_lags"] = ("lag", "nunique")
        agg_dict["selected_lags"] = (
            "lag",
            lambda x: ",".join(map(str, sorted(set(x)))),
        )

    if "fold_count" in edge_df.columns:
        agg_dict["max_fold_count"] = ("fold_count", "max")

    pair_strengths = (
        edge_df
        .groupby(["source", "target"], as_index=False)
        .agg(**agg_dict)
        .sort_values("aggregated_abs_weight", ascending=False)
        .reset_index(drop=True)
    )

    return pair_strengths


def build_adjacency(edge_df: pd.DataFrame) -> pd.DataFrame:
    if edge_df.empty:
        return pd.DataFrame()

    sensors = sorted(
        set(edge_df["source"].astype(str)).union(set(edge_df["target"].astype(str)))
    )

    adjacency = pd.DataFrame(0.0, index=sensors, columns=sensors)
    pair_strengths = build_pair_strengths(edge_df)

    for _, row in pair_strengths.iterrows():
        adjacency.loc[str(row["source"]), str(row["target"])] = float(
            row["aggregated_abs_weight"]
        )

    return adjacency


# Output 1: Top dependency network
def plot_top_dependency_network(edge_df: pd.DataFrame, output_path: str) -> None:
    if edge_df.empty:
        print("Skipping network plot: edge list is empty.")
        return

    pair_strengths = build_pair_strengths(edge_df)
    top_edges = pair_strengths.head(TOP_K_EDGES)

    G = nx.DiGraph()

    for _, row in top_edges.iterrows():
        label = f"{float(row['aggregated_abs_weight']):.3f}"

        if "max_fold_count" in row.index:
            label += f"\nfolds {int(row['max_fold_count'])}"

        G.add_edge(
            str(row["source"]),
            str(row["target"]),
            weight=float(row["aggregated_abs_weight"]),
            label=label,
        )

    plt.figure(figsize=(12, 9))

    pos = nx.spring_layout(G, seed=42, k=1.2)

    weights = np.array([G[u][v]["weight"] for u, v in G.edges()])
    widths = 1.0 + 4.0 * (weights / weights.max()) if weights.max() > 0 else 1.0

    nx.draw_networkx_nodes(G, pos, node_size=900, alpha=0.9)
    nx.draw_networkx_labels(G, pos, font_size=9, font_weight="bold")

    nx.draw_networkx_edges(
        G,
        pos,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=18,
        width=widths,
        connectionstyle="arc3,rad=0.08",
        alpha=0.75,
    )

    edge_labels = {
        (u, v): G[u][v]["label"]
        for u, v in G.edges()
    }

    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7)

    plt.title(
        f"Top {TOP_K_EDGES} Stable Predictive Dependencies\n"
        "Rolling Lasso Graph Learned from First-Differenced Pressure"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

# Output 2: Aggregated adjacency heatmap
def plot_adjacency_heatmap(adjacency: pd.DataFrame, output_path: str) -> None:
    if adjacency.empty:
        print("Skipping adjacency heatmap: adjacency matrix is empty.")
        return

    plt.figure(figsize=(11, 9))

    plt.imshow(adjacency.values.astype(float), aspect="auto")
    plt.colorbar(label="Aggregated dependency strength")

    plt.xticks(
        ticks=np.arange(len(adjacency.columns)),
        labels=adjacency.columns,
        rotation=90,
        fontsize=7,
    )
    plt.yticks(
        ticks=np.arange(len(adjacency.index)),
        labels=adjacency.index,
        fontsize=7,
    )

    plt.xlabel("Target sensor")
    plt.ylabel("Source sensor")
    plt.title(
        "Stable Predictive Dependency Matrix\n"
        "Weights Aggregated Across Selected Lags"
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

# Output 3: Lag distribution
def plot_lag_distribution(edge_df: pd.DataFrame, output_path: str) -> None:
    if edge_df is None or edge_df.empty:
        print("Skipping lag distribution: edge list is empty.")
        return

    if "lag" not in edge_df.columns:
        print("Skipping lag distribution: no lag column.")
        return

    lag_counts = edge_df["lag"].value_counts().sort_index()

    plt.figure(figsize=(8, 5))
    plt.bar(lag_counts.index.astype(str), lag_counts.values)

    plt.xlabel("Selected lag")
    plt.ylabel("Number of selected cross-sensor edges")
    plt.title("Distribution of Selected Predictive Lags Across Rolling Folds")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

# Output 4: Top parent-strength table
def save_top_parent_strengths(edge_df: pd.DataFrame, output_path: str) -> None:
    if edge_df.empty:
        print("Skipping parent-strength table: edge list is empty.")
        return

    parent_strengths = build_pair_strengths(edge_df)
    parent_strengths.head(TOP_K_PARENT_ROWS).to_csv(output_path, index=False)

# Output 5: Report summary table
def save_report_summary(run_summary: dict, output_path: str) -> None:
    if not run_summary:
        print("Skipping report summary: run_summary.json not found.")
        return

    keep_keys = [
        "experiment_name",
        "structure_learning_signal",
        "rolling_evaluation",
        "rolling_mode",
        "initial_train_weeks",
        "val_weeks",
        "test_weeks",
        "step_weeks",
        "n_valid_folds",
        "n_pressure_sensors",
        "n_raw_pressure_timestamps",
        "n_diff_pressure_timestamps",
        "n_lagged_design_timestamps",
        "max_lag",
        "mean_selected_lagged_cross_edges_per_fold",
        "std_selected_lagged_cross_edges_per_fold",
        "mean_pair_level_cross_sensor_density",
        "std_pair_level_cross_sensor_density",
        "stable_edge_frequency_threshold",
        "n_stable_sensor_pairs",
        "n_stable_lagged_edges",
    ]

    rows = []

    for key in keep_keys:
        if key in run_summary:
            rows.append({"metric": key, "value": run_summary[key]})

    pd.DataFrame(rows).to_csv(output_path, index=False)

# Output 6: Fold graph density over time
def plot_fold_graph_density(fold_summary: pd.DataFrame, output_path: str) -> None:
    if fold_summary is None or fold_summary.empty:
        print("Skipping fold graph density plot: fold summary is empty.")
        return

    if "pair_level_cross_sensor_density" not in fold_summary.columns:
        print("Skipping fold graph density plot: required column missing.")
        return

    plt.figure(figsize=(9, 5))

    plt.plot(
        fold_summary["fold_id"],
        fold_summary["pair_level_cross_sensor_density"],
        marker="o",
    )

    plt.xlabel("Rolling fold")
    plt.ylabel("Pair-level cross-sensor density")
    plt.title("Dependency Graph Density Across Rolling Folds")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

# Output 7: Edge frequency distribution
def plot_edge_frequency_distribution(
    stable_edge_summary: pd.DataFrame,
    output_path: str,
) -> None:
    if stable_edge_summary is None or stable_edge_summary.empty:
        print("Skipping edge frequency plot: stable edge summary is empty.")
        return

    if "edge_frequency" not in stable_edge_summary.columns:
        print("Skipping edge frequency plot: edge_frequency column missing.")
        return

    plt.figure(figsize=(8, 5))

    plt.hist(stable_edge_summary["edge_frequency"], bins=10)

    plt.xlabel("Edge frequency across folds")
    plt.ylabel("Number of sensor pairs")
    plt.title("Stability of Learned Dependencies Across Rolling Folds")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


# ============================================================
# Output 8: Top stable edge-frequency table
# ============================================================

def save_top_stable_edges(
    stable_edge_summary: pd.DataFrame,
    output_path: str,
) -> None:
    if stable_edge_summary is None or stable_edge_summary.empty:
        print("Skipping stable edge table: stable edge summary is empty.")
        return

    stable_edge_summary.head(TOP_K_PARENT_ROWS).to_csv(output_path, index=False)


# Event-window timeline
def plot_event_windows(event_windows: pd.DataFrame, output_path: str) -> None:
    if event_windows is None or event_windows.empty:
        print("Skipping event-window timeline: no event windows found.")
        return

    event_windows = event_windows.copy()
    event_windows["start"] = pd.to_datetime(event_windows["start"])
    event_windows["end"] = pd.to_datetime(event_windows["end"])
    event_windows = event_windows.sort_values("start").reset_index(drop=True)

    plt.figure(figsize=(13, max(4, 0.35 * len(event_windows))))

    y_positions = np.arange(len(event_windows))

    for y, (_, row) in zip(y_positions, event_windows.iterrows()):
        plt.hlines(y=y, xmin=row["start"], xmax=row["end"], linewidth=5)
        plt.text(
            row["end"],
            y,
            f"  {row['source']}: {row['label']}",
            va="center",
            fontsize=8,
        )

    plt.yticks([])
    plt.xlabel("Timestamp")
    plt.title("Known Event and Missing-Data Windows Excluded from Training")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def main() -> None:
    reset_dir(VIS_DIR)

    stable_edge_path = os.path.join(STRUCTURE_DIR, STABLE_EDGE_FILE)
    all_edges_path = os.path.join(STRUCTURE_DIR, ALL_EDGES_FILE)
    stable_summary_path = os.path.join(STRUCTURE_DIR, STABLE_EDGE_SUMMARY_FILE)
    fold_summary_path = os.path.join(STRUCTURE_DIR, FOLD_SUMMARY_FILE)
    event_path = os.path.join(STRUCTURE_DIR, EVENT_WINDOWS_FILE)
    summary_path = os.path.join(STRUCTURE_DIR, RUN_SUMMARY_FILE)

    stable_edges = read_csv_if_exists(stable_edge_path)
    all_edges = read_csv_if_exists(all_edges_path)
    stable_edge_summary = read_csv_if_exists(stable_summary_path)
    fold_summary = read_csv_if_exists(fold_summary_path)
    event_windows = read_csv_if_exists(event_path)
    run_summary = read_json_if_exists(summary_path)

    if stable_edges is not None and not stable_edges.empty:
        edge_df = stable_edges
        graph_label = "stable rolling dependency graph"
    elif all_edges is not None and not all_edges.empty:
        edge_df = all_edges
        graph_label = "all rolling fold edges"
    else:
        raise FileNotFoundError(
            "Missing rolling graph outputs. Run phase1_rolling_structure_learning.py first."
        )

    adjacency = build_adjacency(edge_df)

    print(f"Creating report-useful outputs from {graph_label}...")

    plot_top_dependency_network(
        edge_df=edge_df,
        output_path=os.path.join(VIS_DIR, "stable_top_dependency_network.png"),
    )

    plot_adjacency_heatmap(
        adjacency=adjacency,
        output_path=os.path.join(VIS_DIR, "stable_aggregated_adjacency_heatmap.png"),
    )

    plot_lag_distribution(
        edge_df=all_edges if all_edges is not None else edge_df,
        output_path=os.path.join(VIS_DIR, "rolling_selected_lag_distribution.png"),
    )

    save_top_parent_strengths(
        edge_df=edge_df,
        output_path=os.path.join(VIS_DIR, "stable_top_parent_strengths.csv"),
    )

    save_report_summary(
        run_summary=run_summary,
        output_path=os.path.join(VIS_DIR, "rolling_report_graph_summary.csv"),
    )

    if fold_summary is not None:
        plot_fold_graph_density(
            fold_summary=fold_summary,
            output_path=os.path.join(VIS_DIR, "rolling_graph_density_by_fold.png"),
        )

    if stable_edge_summary is not None:
        plot_edge_frequency_distribution(
            stable_edge_summary=stable_edge_summary,
            output_path=os.path.join(VIS_DIR, "edge_frequency_distribution.png"),
        )

        save_top_stable_edges(
            stable_edge_summary=stable_edge_summary,
            output_path=os.path.join(VIS_DIR, "top_stable_edges.csv"),
        )

    if event_windows is not None:
        plot_event_windows(
            event_windows=event_windows,
            output_path=os.path.join(VIS_DIR, "event_windows_timeline.png"),
        )

    print("\nDone.")
    print(f"Report outputs saved to: {os.path.abspath(VIS_DIR)}")

    print("\nImportant generated outputs:")
    print("- stable_top_dependency_network.png")
    print("- stable_aggregated_adjacency_heatmap.png")
    print("- rolling_selected_lag_distribution.png")
    print("- stable_top_parent_strengths.csv")
    print("- rolling_report_graph_summary.csv")
    print("- rolling_graph_density_by_fold.png")
    print("- edge_frequency_distribution.png")
    print("- top_stable_edges.csv")
    print("- event_windows_timeline.png  optional")


if __name__ == "__main__":
    main()
    