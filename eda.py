from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pandas as pd
import matplotlib.pyplot as plt

# Configuration
INPUT_CSV: Optional[str] = "Dati AZI 1.csv"

OUTPUT_DIR = Path("output") / "eda_trends"
FIG_DPI = 250


# Utilities
def normalise_col_name(col: str) -> str:
    col = str(col).strip().lower()
    col = col.replace(" ", "_").replace("-", "_")
    col = re.sub(r"[^\w]", "", col)
    return col


def detect_column(columns, candidates) -> Optional[str]:
    columns = set(columns)
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def auto_detect_csv() -> str:
    csv_files = list(Path(".").glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            "No CSV files found in the current folder. "
            "Set INPUT_CSV manually near the top of the script."
        )

    csv_files = sorted(csv_files, key=lambda p: p.stat().st_size, reverse=True)
    selected = str(csv_files[0])
    print(f"[INFO] Auto-selected CSV: {selected}")
    return selected


def savefig(filename: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()


# Loading and preprocessing
def load_data(input_csv: str) -> pd.DataFrame:
    # Terranova files are often semicolon-separated.
    df = pd.read_csv(input_csv, sep=";")

    # Fallback for normal comma-separated CSVs.
    if len(df.columns) == 1:
        df = pd.read_csv(input_csv)

    original_columns = list(df.columns)
    df.columns = [normalise_col_name(c) for c in df.columns]

    id_col = detect_column(df.columns, ["id", "sensor_id", "sensorid", "pdm"])
    value_col = detect_column(df.columns, ["value", "valore", "reading", "measurement_value"])
    type_col = detect_column(
        df.columns,
        [
            "measurement_type",
            "measurementtype",
            "tipo_grandezza",
            "tipograndezza",
            "type",
            "variable",
        ],
    )

    timestamp_col = detect_column(df.columns, ["timestamp", "datetime", "date_time", "datatime"])
    date_col = detect_column(df.columns, ["date", "data", "data_campionamento"])
    time_col = detect_column(df.columns, ["time", "ora", "ora_campionamento"])

    if id_col is None or value_col is None or type_col is None:
        raise ValueError(
            "Could not detect required columns. "
            f"Original columns were: {original_columns}"
        )

    if timestamp_col is not None:
        timestamp = pd.to_datetime(df[timestamp_col], errors="coerce", dayfirst=True)
    elif date_col is not None and time_col is not None:
        timestamp = pd.to_datetime(
            df[date_col].astype(str) + " " + df[time_col].astype(str),
            errors="coerce",
            dayfirst=True,
        )
    else:
        raise ValueError(
            "Could not detect timestamp information. "
            f"Original columns were: {original_columns}"
        )

    clean = pd.DataFrame(
        {
            "timestamp": timestamp,
            "sensor_id": df[id_col].astype(str).str.strip(),
            "measurement_type": df[type_col].astype(str).str.strip(),
            "value": pd.to_numeric(df[value_col], errors="coerce"),
        }
    )

    clean = clean.dropna(subset=["timestamp", "sensor_id", "measurement_type", "value"])
    clean = clean.sort_values("timestamp")

    return clean


def classify_measurement_type(measurement_type: str) -> str:
    s = str(measurement_type).lower()

    if "pressione" in s or "pressure" in s:
        return "pressure"
    if "temperatura" in s or "temperature" in s:
        return "temperature"

    return "other"


def make_wide(df: pd.DataFrame, variable: str) -> pd.DataFrame:
    subset = df[df["variable"] == variable]

    if subset.empty:
        return pd.DataFrame()

    wide = subset.pivot_table(
        index="timestamp",
        columns="sensor_id",
        values="value",
        aggfunc="mean",
    ).sort_index()

    return wide


# Plotting
def plot_trend(wide: pd.DataFrame, title: str, ylabel: str, filename: str) -> None:
    if wide.empty:
        print(f"[WARNING] Skipping {filename}: no data found.")
        return

    # Overall network value at each timestamp.
    network_mean = wide.mean(axis=1, skipna=True)

    # Smooth to reveal long-term and seasonal behaviour.
    daily_mean = network_mean.resample("1D").mean()
    rolling_7d = daily_mean.rolling(window=7, min_periods=1).mean()

    plt.figure(figsize=(14, 5))

    plt.plot(
        network_mean.index,
        network_mean.values,
        linewidth=0.5,
        alpha=0.35,
        label="Network mean, 15-min",
    )

    plt.plot(
        daily_mean.index,
        daily_mean.values,
        linewidth=1.2,
        label="Daily mean",
    )

    plt.plot(
        rolling_7d.index,
        rolling_7d.values,
        linewidth=2.2,
        label="7-day rolling mean",
    )

    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel(ylabel)
    plt.legend()

    savefig(filename)


def main() -> None:
    input_csv = INPUT_CSV if INPUT_CSV is not None else auto_detect_csv()

    df = load_data(input_csv)
    df["variable"] = df["measurement_type"].map(classify_measurement_type)

    pressure_wide = make_wide(df, "pressure")
    temperature_wide = make_wide(df, "temperature")

    plot_trend(
        pressure_wide,
        title="Overall network pressure trend showing seasonal effect",
        ylabel="Mean pressure across sensors",
        filename="pressure_overall_seasonal_trend.png",
    )

    plot_trend(
        temperature_wide,
        title="Overall network temperature trend showing seasonal effect",
        ylabel="Mean temperature across sensors",
        filename="temperature_overall_seasonal_trend.png",
    )

    print("[DONE] Trend plots saved to:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
