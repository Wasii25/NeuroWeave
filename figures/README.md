# NeuroWeave Report Figures

IEEE-style diagrams and plotting scripts for the project report.

## Layout

| Path | Description |
|------|-------------|
| `architecture_diagram.mmd` | System architecture (Mermaid source) |
| `data_flow_diagram.mmd` | Level-1 DFD (Mermaid source) |
| `sequence_diagram.mmd` | Session sequence (Mermaid source) |
| `*.png` | Rendered diagram PNGs (300 DPI target) |
| `scripts/` | Python figure generators |
| `sample_data/` | CSV **schemas** with `# SAMPLE DATA — REPLACE` comment rows |

## Render Mermaid → PNG

```bash
npx -y @mermaid-js/mermaid-cli -i architecture_diagram.mmd -o architecture_diagram.png -b white -s 3
npx -y @mermaid-js/mermaid-cli -i data_flow_diagram.mmd -o data_flow_diagram.png -b white -s 3
npx -y @mermaid-js/mermaid-cli -i sequence_diagram.mmd -o sequence_diagram.png -b white -s 3
```

Or run `scripts/render_mermaid.ps1` / `scripts/render_mermaid.sh` from this folder.

## Plot scripts (replace sample CSVs with real outputs first)

From repo root:

```bash
python figures/scripts/plot_confusion_matrix.py -i figures/sample_data/predictions.csv -o figures/confusion_matrix.png
python figures/scripts/plot_band_power_spectrogram.py -i figures/sample_data/band_power.csv -o figures/band_power.png
python figures/scripts/plot_focus_trend.py -i figures/sample_data/focus_trend.csv -o figures/focus_trend.png
python figures/scripts/plot_raw_vs_filtered.py -i figures/sample_data/raw_vs_filtered.csv -o figures/raw_vs_filtered.png
python figures/scripts/latency_benchmark.py -i figures/sample_data/stage_latencies.csv --table-out figures/latency_summary.csv --plot-out figures/latency_benchmark.png
python figures/scripts/metrics_table.py -i figures/sample_data/classification_report.csv --md-out figures/metrics_table.md --png-out figures/metrics_table.png
```

Lines starting with `#` in sample CSVs are comments (ignored by the loaders). Replace every numeric placeholder with your measured session / evaluation output before including figures in the report.

## Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```
