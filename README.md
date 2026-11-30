# MovieLens Movie Recommendation System

HarvardX **PH125.9x — Data Science: Capstone** project.
Author: **Sravya Mullagiri**

A recommendation system built on the [MovieLens 10M](https://grouplens.org/datasets/movielens/10m/)
dataset, predicting movie ratings and evaluated by RMSE on a held-out test set.

## Final result

**RMSE = 0.79134** on `final_holdout_test` (target for full marks: < 0.86490).

The holdout set is used only once, for the final evaluation; all tuning and model
selection is done on a train/test split carved from `edx`.

## Submission files

| File | Description |
|------|-------------|
| `movielens_report.pdf` | The report (PDF) |
| `movielens_report.Rmd` | The report source (R Markdown) |
| `movielens_script.R`   | The full modelling pipeline (R script) |

## Approach

A sequence of increasingly capable models, each building on the last:

1. Overall average
2. + movie effect
3. + user effect
4. Regularized movie + user effects (λ tuned on an internal split)
5. **+ release-year effect** — extracted from the movie title; older films are rated
   systematically higher (survivorship bias)
6. **+ matrix factorization on the residuals** (`recosystem` / LIBMF) — the final model

## Reproducing

```r
# install.packages(c("tidyverse", "caret", "data.table", "recosystem"))
source("movielens_script.R")   # downloads the 10M data, builds edx / final_holdout_test,
                               # runs the pipeline, and prints the final RMSE
```

To knit the report: open `movielens_report.Rmd` in RStudio and knit to PDF
(requires a LaTeX distribution, e.g. TinyTeX).

> Note: `recosystem` uses stochastic optimisation, so the final RMSE varies slightly
> between runs (~0.791). The report references the value inline, so it stays internally
> consistent with whatever a given run produces.
