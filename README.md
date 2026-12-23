# Citation Galaxy

**Which papers rise when references from influential works count for more than raw citation totals?**

This standalone Streamlit project generates a fictional citation corpus, compares custom PageRank with incoming citation counts, and lets viewers recompute both rankings on year- and topic-filtered visible graphs. A stable component-aware constellation links to a year-by-topic chart and a selected-paper inspector with incoming and outgoing references.

**Synthetic demonstration only.** No real papers, research impact, readers, customers or deployment history are claimed. The app uses no runtime network data, keys, remote fonts or map tiles.

![Populated Citation Galaxy dashboard](assets/screenshots/dashboard.png)

## Guided experiment

1. Keep the default seed **42** and **180 papers × 12 years** corpus.
2. Compare **cutoff A = 2020** with **cutoff B = 2025**.
3. Open **Scenario comparison** to inspect positive and negative rank shifts, newly visible papers and the changed-settings table.
4. Select a paper or box/lasso-select network nodes to highlight its incoming and outgoing references.
5. Open **Evaluation** for ties, disconnected components, age bias and a measured cold-start failure case.
6. Download filtered visible rankings as CSV and reproducible settings as JSON.
7. Use **Reset to default scenario** to restore data, cutoffs, topics, selection and metrics.

Changing cutoffs or topics reuses the fixed corpus and coordinates while recomputing rankings only from visible nodes and internal edges. Changing seed or scale explicitly regenerates the corpus and layout.

![Default year-cutoff comparison](assets/screenshots/experiment.png)

## Reproducible default findings

Measured with Python 3.11.2, seed 42, damping **0.85**, L1 tolerance **1e-12**, all five topics and the default 2020/2025 cutoffs.

| Measure | Cutoff A · 2020 | Cutoff B · 2025 |
|---|---:|---:|
| Visible papers | 105 | 180 |
| Visible references | 342 | 641 |
| Uncited papers | 31 | 42 |
| Weakly connected components | 8 | 13 |
| Top-10 PageRank/citation overlap | 7 | 7 |
| Spearman association | 0.987788 | 0.977766 |
| PageRank iterations | 32 | 35 |
| PageRank probability sum | 1.000000 | 1.000000 |

One measured rank shift: **P-105** improves from PageRank rank **75 to 47** at cutoff B, a shift of **+28 positions**, while its incoming citations increase from **5 to 10**. Across the 105 common papers, **29 improve, 62 decline and 14 remain unchanged**; **75 papers** are newly visible at B.

The method's limitations are also measured. At cutoff A, the top-20 PageRank median publication year is **2014**, versus **2017** for all visible papers. **P-091 (2020)** has no incoming citations and ranks **75th**, illustrating the recent-paper cold-start problem. The simple baseline's poor case is **P-012**: six incoming citations place it **20th** by citation count, while PageRank places it **10th**.

## Workflow

```mermaid
flowchart LR
    A[Deterministic fictional papers and backward references] --> B[Fixed component-aware layout]
    A --> C[Year and topic node filters]
    C --> D[Induced visible reference graph]
    D --> E[Custom PageRank power iteration]
    D --> F[Incoming citation-count baseline]
    B --> G[Stable constellation]
    E --> H[Identical-graph evaluation]
    F --> H
    E --> I[Cutoff A / B rank shifts]
    F --> I
    G --> J[Selected paper and year-topic views]
    H --> K[Filtered CSV and settings JSON]
```

Every workflow tab exposes actual records or calculations: paper/edge samples and quality checks, induced edges and stable coordinates, convergence history and top ranks, baseline/tie/component/age evaluation, then cutoff changes and interpretation. See [methodology and metric definitions](docs/methodology.md) and the [field-level data dictionary](docs/data_dictionary.md).

## Run locally

### PowerShell · Windows

From the parent folder containing `citation-galaxy`:

```powershell
cd citation-galaxy
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

### Bash · Linux / macOS

```bash
cd citation-galaxy
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The project targets Python 3.11 on Windows and Linux, CPU only. Dependencies are pinned in `requirements.txt`; delivered verification used a fresh isolated Python 3.11.2 installation on Linux.

## Verify

### PowerShell

```powershell
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploratory_analysis.ipynb --ExecutePreprocessor.timeout=180
python -m streamlit run app.py
```

### Bash

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploratory_analysis.ipynb --ExecutePreprocessor.timeout=180
python -m streamlit run app.py
```

Delivered verification results:

- Fresh isolated installation and `pip check`: passed; no broken requirements.
- Pytest: **19 passed**, including backward citation direction, visible-node isolation, nonempty probability normalization, NetworkX reference agreement, stable layout, baseline ties, metrics, controls, reset, exports and app smoke tests.
- Ruff: passed.
- Notebook: executed in place from a fresh kernel; its first code cell supports starting in either the project root or `notebooks/`.
- Independent calculation: maximum absolute custom-vs-NetworkX PageRank difference below **1e-10**.
- Live Chromium exercise: cutoff change, changed-settings message, one-click reset, shared paper selection, CSV/JSON downloads and independent read-back passed.
- CSV read-back: **105 rows**, with rounded PageRank values summing to one within export tolerance.
- Case-study dialog: required sections present, scrollable, Escape closes and focus returns to the trigger.
- Layout: no horizontal page overflow at 375, 768, 1024 or 1440 pixels; content stacks on narrow screens and table alternatives are available.
- Browser: no JavaScript errors. Repeated reloads emitted only Streamlit's local Source Sans Pro preload warnings; final inspected application/data requests returned HTTP 200.
- Windows launch commands are supplied but were not executed on a Windows host.

## Project guide

```text
citation-galaxy/
├── app.py                              # Streamlit experience and cached orchestration
├── .streamlit/config.toml              # Local dark operations theme
├── data/
│   ├── generate_data.py                # Deterministic fictional citation generator
│   └── __init__.py
├── src/
│   ├── preprocessing.py                # Visible induced graph, stable layout and quality
│   ├── model.py                        # Actual custom PageRank and citation baseline
│   ├── evaluation.py                   # Components, ties, age bias, cutoffs and exports
│   ├── visualization.py                # Reusable Plotly network and comparison figures
│   └── __init__.py
├── notebooks/
│   └── exploratory_analysis.ipynb      # Executed analysis using the same local functions
├── tests/                              # 19 pytest checks
├── docs/
│   ├── methodology.md
│   └── data_dictionary.md
├── assets/screenshots/
│   ├── dashboard.png                   # Genuine live desktop capture
│   └── experiment.png                  # Genuine live guided-experiment capture
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
└── .gitignore
```

Generated datasets, model artifacts, environments, secrets, caches and notebook checkpoints are ignored. Source generators are part of the project. Licensing is intentionally left to the owner.

## Methodological boundaries

The generator controls citation behavior, so rankings do not measure research validity or real-world impact. PageRank's recursive endorsement assumption can reinforce age bias. Recent uncited papers are a cold-start case where neither method recovers quality. Disconnected components share one global probability vector; ranks are not normalized separately per component. Citation ties make top-10 membership sensitive to deterministic tie-breaking. Topic filtering can remove pathways and change ranks substantially.
