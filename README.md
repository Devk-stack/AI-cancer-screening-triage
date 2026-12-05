# AI-assisted screening triage: catching cancer at the lowest total cost

> **[Open the live dashboard](https://devk-stack.github.io/AI-cancer-screening-triage/dashboard.html)** · [Excel models](excel/) · [Charts](charts/)

![Key chart](charts/01_model_comparison.png)

## The answer
**A cross-validated model separates malignant from benign samples with AUC 0.995. Choosing the alert threshold by cost, not the default 0.5, catches 99.5% of cancers (211 of 212) with 50 false alarms.**

## Charts

![01 model comparison](charts/01_model_comparison.png)

![02 cost threshold](charts/02_cost_threshold.png)

![03 outcomes](charts/03_outcomes.png)

![04 size tiers](charts/04_size_tiers.png)

*Interactive dashboard: [open it live](https://devk-stack.github.io/AI-cancer-screening-triage/dashboard.html) (also in the repo as `dashboard.html`).*

## What we found
1. **A simple model is enough.** Logistic regression AUC 0.995 vs gradient boosting 0.994.
2. **The threshold is a business decision.** Under an illustrative 50:1 miss-to-false-alarm cost, the best threshold is 0.06, cutting total error cost from 453 to 100 units versus 0.5. Flagging everyone would cost 357; flagging no one 10600.
3. **Size is a strong signal.** Malignancy goes from 2% to 96% across tumour-size quartiles.

## What we recommend
- Deploy as a second reader that prioritises cases, with clinician review of every flag.
- Set thresholds from the cost of errors.

- Validate on external data and check subgroup bias before real use.
- Prefer the explainable model.

> **Data note:** Small public research dataset (569 samples); not a clinical tool. The 50:1 cost ratio is an assumption. Real deployment needs external validation and regulatory review.

## How we got there
1. Score all 569 samples with 5-fold cross-validation so every prediction is out-of-sample.
2. Compare logistic regression and gradient boosting by AUC.
3. Sweep thresholds and pick the minimum-cost one under an assumed 50:1 cost ratio.
4. Summarise results with SQL (DuckDB) by size tier (see `ML_EXPLAINED.md`).

**Data:** Wisconsin Diagnostic Breast Cancer dataset (scikit-learn); 569 biopsy samples, 30 image features

## What is in this folder
| File | Purpose |
|---|---|
| `analysis.py` | Pipeline |
| `queries.sql` | SQL summaries |
| `ML_EXPLAINED.md` | Plain-English ML guide + interview Q&A |
| `dashboard.html` | Interactive dashboard |
| `charts/` | Four charts |
| `excel/` | Formula dashboard + native PivotTables |
| `data/` | Outputs |

## Reproduce
```bash
pip install pandas scikit-learn matplotlib plotly xlsxwriter duckdb
python analysis.py
```
