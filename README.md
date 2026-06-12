# Anomaly Detection in Water Distribution Networks — FYP

Causal graph-based anomaly detection pipeline for pressure sensor time-series data.

## Data files

Place the following files in the project root before running:

- `Dati AZI 1.csv` — raw sensor measurements (pressure / temperature, semicolon-delimited)
- `AZI 1 eventi.xlsx` — incident/event log used to mask training windows

## Setup

```bash
pip install -r requirements.txt
```

## Running the pipeline

Run the scripts in sequence from the project root. Results are written to an `output/` folder which is created automatically.

```bash
python pipeline/phase1_structure_learning.py
python pipeline/phase1_visualise.py          # optional, graph visualisations
python pipeline/phase2_linear_prediction.py
python pipeline/phase2_metrics.py
python pipeline/phase3_monitor_residuals_and_structure_formal_stl.py
python pipeline/phase4a_global_residual_injection_eval_formal_stl.py
python pipeline/phase4b_structural_graph_drift_injection_eval.py
```
