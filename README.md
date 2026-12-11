# 0-day-ahead

**0-day-ahead** is our team name and the name of this repository. It is our entry for the **[INFORMS ENRE Energy Analytics Challenge 2026-2027](https://connect.informs.org/discussion/introducing-the-2026-2027-informs-enre-energy-analytics-challenge-sponsored-by-pg-e-amperon)**, organized by the INFORMS Section on Energy, Natural Resources, and the Environment (ENRE) and sponsored by PG&E and Amperon.

**Task:** short-term electricity price forecasting. Build a data-driven model that forecasts **hourly electricity prices two days ahead**.

## Methodology and roles

The project follows the [CRISP-DM](https://en.wikipedia.org/wiki/Cross-industry_standard_process_for_data_mining) methodology (Cross-Industry Standard Process for Data Mining), a standard, iterative process for data science projects. It splits the work into six phases. The process is iterative: later phases often send you back to earlier ones (for example, evaluation may reveal the need for different data preparation).

| # | Phase | Goal |
|---|-------|------|
| 1 | [Business understanding](data/1-business-understanding/README.md) | Define the objectives, success criteria and scope of the project. |
| 2 | [Data understanding](data/2-data-understanding/README.md) | Collect the data, explore it and assess its quality. |
| 3 | [Data preparation](data/3-data-preparation/README.md) | Clean, transform and assemble the final dataset used for modeling. |
| 4 | [Modeling](machine-learning/4-modeling/README.md) | Select and train models, and tune their parameters. |
| 5 | [Evaluation](machine-learning/5-evaluation/README.md) | Assess the models against the business objectives and decide the next step. |
| 6 | [Deployment](machine-learning/6-deployment/README.md) | Deliver the results: put the model into use, document and hand over. |

The six phases are split between two top-level folders, one per area of work. The data work comes first and feeds the machine-learning work.

```
0-day-ahead/
├── data/                      # Andrea Matulli
│   ├── 1-business-understanding/
│   ├── 2-data-understanding/
│   └── 3-data-preparation/
└── machine-learning/          # Pietro Bertozzi
    ├── 4-modeling/
    ├── 5-evaluation/
    └── 6-deployment/
```

| Collaborator | Area | Phases |
|--------------|------|--------|
| [Andrea Matulli](https://github.com/AndreaMatulli) | Data | 1. Business understanding, 2. Data understanding, 3. Data preparation |
| [Pietro Bertozzi](https://github.com/pietro-bertozzi) | Machine learning | 4. Modeling, 5. Evaluation, 6. Deployment |

## Setup

We share one Python environment, managed with [uv](https://docs.astral.sh/uv/) and defined at the repository root. After [installing uv](https://docs.astral.sh/uv/getting-started/installation/), run:

```bash
uv sync                          # create or update .venv
uv run python path/to/script.py  # run a script
uv run jupyter lab               # open notebooks
uv add <package>                 # add a dependency
```

When you add a dependency, commit both `pyproject.toml` and `uv.lock`.

The challenge data is private and not in the repository. Put it in `challenge-data/` at the root.

## Intermediate files

The output of one phase is the input of the next. Each phase writes its output to a subfolder of its own phase folder, for example `data/3-data-preparation/preprocessed/`. These subfolders are gitignored.

| Folder | Content | Phase | Format |
|--------|---------|-------|--------|
| `preprocessed/` | Prepared datasets, the handoff from data to machine learning | 3 | Parquet |
| `figures/` | Plots | any | PNG |
| `models/` | Trained models | 4 | LightGBM text file, joblib for scikit-learn |
| `predictions/` | Backtest predictions | 4 | CSV |
| `metrics/` | Evaluation results | 5 | CSV |
| `submissions/` | Challenge submissions | 6 | CSV, same layout as `sample_submission.csv` |
