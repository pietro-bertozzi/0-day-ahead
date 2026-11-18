# 0-day-ahead

**0-day-ahead** is our team name and the name of this repository. It is our entry for the **[INFORMS ENRE Energy Analytics Challenge 2026-2027](https://connect.informs.org/discussion/introducing-the-2026-2027-informs-enre-energy-analytics-challenge-sponsored-by-pg-e-amperon)**, organized by the INFORMS Section on Energy, Natural Resources, and the Environment (ENRE) and sponsored by PG&E and Amperon.

**Task:** short-term electricity price forecasting. Build a data-driven model that forecasts **hourly electricity prices two days ahead**.

## Methodology and roles

The project follows the [CRISP-DM](https://en.wikipedia.org/wiki/Cross-industry_standard_process_for_data_mining) methodology (Cross-Industry Standard Process for Data Mining), a standard, iterative process for data science projects. It splits the work into six phases. The process is iterative: later phases often send you back to earlier ones (for example, evaluation may reveal the need for different data preparation).

| # | Phase | Goal |
|---|-------|------|
| 1 | Business understanding | Define the objectives, success criteria and scope of the project. |
| 2 | Data understanding | Collect the data, explore it and assess its quality. |
| 3 | Data preparation | Clean, transform and assemble the final dataset used for modeling. |
| 4 | Modeling | Select and train models, and tune their parameters. |
| 5 | Evaluation | Assess the models against the business objectives and decide the next step. |
| 6 | Deployment | Deliver the results: put the model into use, document and hand over. |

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

## Where to go next

Each area has its own README with the details of its phases:

1. [data/README.md](data/README.md): Andrea Matulli's data work (phases 1-3).
2. [machine-learning/README.md](machine-learning/README.md): Pietro Bertozzi's machine-learning work (phases 4-6).
