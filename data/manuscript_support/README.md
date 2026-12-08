# Data for results reported in the manuscript text

Run the following command from the repository root to regenerate and check the results below. The input files contain recorded measurements, holdout predictions, or split scores from the analyses cited in the revised manuscript dated 2026-12-08.

```text
python code/rebuild_manuscript_support.py --output reproduced/manuscript_support
```

| Input | Manuscript use | Source and extraction |
| --- | --- | --- |
| [point_extents.csv](point_extents.csv) | §2.7 retained points and median density | Retains each fused table's four horizontal extent coordinates, point count, and source hash from the archived raw point-support manifest. The script checks the counts and hashes against the fused archive manifest and divides each count by its horizontal bounding rectangle area. |
| [shared_stage_spad.csv](shared_stage_spad.csv) | §3.1 paired-year SPAD means | Retains all 208 V12 and R2 rows from the 2021 and 2022 annual source tables in the `01_植被指数` archive. The script matches cultivar and nitrogen treatment within each stage and averages the 48 matched combinations per year. |
| [shared_stage_trait_predictions.csv.gz](shared_stage_trait_predictions.csv.gz) | §3.2 shared-stage EAL sensitivity | Filters `01_traits/heldout_trait_predictions.csv` from the second-round analyses to EAL, the four reported targets, and V12 and R2. It retains both the full-stage and shared-stage training runs. Yield scoring averages the two stage predictions for each plot in each split. |
| [ranking_rule_and_whole_plot_2d_predictions.csv.gz](ranking_rule_and_whole_plot_2d_predictions.csv.gz) | §4.4 earlier whole-plot 2D comparison and §4.5 eight ranking rules | Retains 40800 stage forecasts for the eight 3DUI ranking rules from `27_3dui_ranking_sensitivity/paired_texture_forecasts.csv` and 5100 for the earlier whole-plot 2D arm from `17_unified_yield/outcomes/test_plot_predictions.csv`. The script averages three stage predictions per plot before scoring each split. The earlier 2D arm uses the earlier feature list. The matched 3×3 GLCM comparator belongs to Figure 7 and Table 8. |
| [C4 parameter sensitivity](../c4_parameter_sensitivity/) | §4.5 sensitivity to gray levels, voxel size and coefficient magnitudes | Uses the same 100 plot splits and stored plot-stage texture metrics to refit the four settings. |

The script also reads the annual feature tables for the field-measurement statistics (§3.1) and the mean V6 AGB in 2022 (§3.2). It uses the nested feature-selection results to reproduce the overall Figure 4 scores and five median VI+TI yield EAL+FS weights (§3.2) and the budget-matched random comparison (§4.1). All reported paired confidence intervals use the same overlap correction as the original analyses. Each split comprises 39 development plots and 17 held-out plots.

The CGI aggregation reads the 100 sets of saved signed CGI weights (§3.5). Split 46 has three zero weights because LASSO shrank all coefficients to zero. The verified LCC median is 0.5634958516221853, reported as 0.563 in the revised manuscript.
