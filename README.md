# Reproducing the 3DUI maize yield manuscript

This package accompanies the revised manuscript dated 2026-12-08. It includes the processed inputs, code and reported results for Figures 1–7, Tables 1–8 and the analyses cited in the text. Figure 7 and Table 8 report the same seven model configurations.

## Reproduce the published results

From the repository root, create the environment with Python 3.12 and install the pinned dependencies. The figures were rendered with Python 3.12.14 and Times New Roman.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
~~~

This command redraws Figures 3–7 from the packaged inputs and archived records, rebuilds Tables 1–8 and recalculates the statistics reported in the text. Figures 1 and 2 are supplied as original image assets. The Figure 4 and 5 plots use archived held-out scores and feature-count records.

Use the following command to recompute the Figure 6 correlations, refit the seven Figure 7 models and the four parameter sensitivity settings across all 100 plot splits, and verify the PNGs.

~~~powershell
.\.venv\Scripts\python.exe reproduce.py --rebuild-associations --fit-yield --fit-c4 --verify-manuscript --workers 4
~~~

The yield refit checks 35700 held-out stage predictions and 2000 selected 3DUI entries. The C4 refit uses the stored unstandardized plot-stage texture metrics. The `--verify-manuscript` option compares PNG hashes with those of the images embedded in the manuscript. Exact rendering depends on the font and software environment.

## Find the manuscript outputs

| Manuscript item | Inputs and results |
| --- | --- |
| Figures 1–2, study design and workflow | [Study area and sampling](figures/Fig1_study_area_and_sampling.png) and [fusion workflow](figures/Fig2_LiDAR_multispectral_workflow.png) |
| Figure 3, field measurements | [Annual input tables](data/) and [Figure 3](figures/Fig3_field_measured_distributions.png) |
| Figures 4–5, trait and yield predictions | [Queries, controls, test predictions and feature counts](results/01_fig4_fig5_trait_prediction/) and [Figure 4](figures/Fig4_2022_VI_TI_VITI_AL_training_selection.png), [Figure 5](figures/Fig5_2022_VITI_AL_training_selection.png) |
| CGI and spatial inputs | [Split-specific upstream predictions, CGI coefficients and spatial features](results/02_cgi_and_spatial_features/) |
| Figure 6, yield associations | [Fixed correlations, split-specific selected-feature correlations and figure data](results/03_fig6_yield_associations/) and [Figure 6](figures/Fig6_2022_stage_dependent_3dui.png) |
| Figure 7, seven yield configurations | [Plot-stage input and reference tables](data/yield/), [seven-model results and paired intervals](results/04_fig7_yield_prediction/01_model_results/), and [Figure 7](figures/Fig7_2022_yield_prediction_short_labels.png) |
| Tables 1–8 | [Editable manuscript tables](results/05_manuscript_tables/) and [Word-derived reference tables](data/manuscript_table_references/) |
| Numerical findings in the text | [SPAD, shared-stage EAL, matched random controls, CGI and sensitivity results](results/06_manuscript_support/) and [source notes](data/manuscript_support/README.md) |
| C4 parameter sensitivity | [Four configurations, paired intervals and prediction records](results/07_c4_parameter_sensitivity/) and [stored plot-stage texture inputs](data/c4_parameter_sensitivity/) |

Tables 1–4 transcribe the sensor specifications, sampling dates and feature definitions from the manuscript. Tables 5–7 are recalculated from the 100 split-level VI+TI results and the per-split selected feature counts. Table 8 is recalculated from the seven-model predictions. The sensitivity summaries use the saved measurements, predictions or per-split scores described in the source notes.

The archived LCC median CGI weight is 0.5634958516221853. The revised manuscript reports 0.563, and the support table preserves the full-precision value.

## Model and scoring conventions

- The [split manifest](data/outer_splits.csv) assigns 39 development plots and 17 held-out physical plots in each of 100 splits. `Plot_ID` identifies a physical plot. `S` identifies V6, V12 or R2. `yield` is measured harvest yield and `yield_pred` is the VI+TI EAL+FS forecast called `yield_pre` in the manuscript. Both are in kg/ha.
- Each of the five EAL members queries 50 development plot-stage records. Ensemble weights are normalized inverse training RMSE. Figure 4 compares EAL with a single random model using the same full predictor columns for each feature set. The budget-matched random ensemble preserves the stage allocations and overlap between member queries. Figure 5 compares requested feature counts of 4, 8, 12 and 16 using grouped inner validation.
- CGI uses AGB, PNC and LCC, with signed LASSO coefficients scaled by the sum of their absolute values. All spatial methods use split-specific point-level estimates. The 3D extraction uses a 1.3 × 1.3 × 1.0 cm voxel grid, 256 occupied gray levels, 13 directions, and bounds checking. The 2D comparator uses four directions and shifted 3×3 windows on a 1.3 cm grid. Texture standardization uses development plots separately for each split and stage.
- The pooled-stage 3DUI screening rule ranks 144 candidates by absolute Pearson correlation with measured yield, using three stages pooled over unique queried development plots. It retains 20 trait–formula pairs. The matched 2D comparator applies those same pairs to the 2D base metrics.
- Figure 7 fits a separate random forest per stage and averages a plot's three stage predictions before scoring each split. The direct forecast uses the same stage average. The 56-plot scores average each physical plot's repeated holdout predictions and score it once. Figure 7d pairs model scores within each split and corrects intervals for repeated-split overlap.

| Configuration | Mean test R², 100 splits | Mean RMSE (kg/ha) | Pooled R², 56 plots | Pooled RMSE (kg/ha) |
| --- | ---: | ---: | ---: | ---: |
| Direct forecast | 0.4479 | 1486.62 | 0.5105 | 1484.22 |
| RF baseline | 0.3407 | 1601.34 | 0.5650 | 1399.15 |
| RF + CGI | 0.5407 | 1346.68 | 0.6553 | 1245.37 |
| RF + LiDAR geometry | 0.4902 | 1414.82 | 0.6055 | 1332.35 |
| RF + height-layer means | 0.5787 | 1296.00 | 0.6520 | 1251.40 |
| RF + matched 2D GLCM | 0.5855 | 1287.88 | 0.6589 | 1238.84 |
| RF + 3DUI | 0.5903 | 1279.98 | 0.6550 | 1245.97 |

## Data availability

The public package provides annual plot-stage model inputs, fixed splits and query records, processed spatial features, and reference predictions. The annual tables retain the four modeled outcomes, identifiers, the five multispectral bands, the 40 base texture measures and the stored candidate predictors used in the analysis. The corrected green–red-edge ARI is calculated in code.

Fused LiDAR–multispectral point clouds are subject to the laboratory's data-sharing agreement. The public workflow starts from the bundled plot-stage data and predictions. Point-level feature-extraction code documents the methods and requires authorized local access to the fused point clouds for execution. The optional `--verify-raw` command is for those authorized local workflows.

The annual regression refits use [A. Bemporad's IDEAL v3.0](https://cse.lab.imtlucca.it/~bemporad/ideal/) as a separate dependency. To repeat the Figure 4 random-control fits and the Figure 5 nested feature selection and model fits, place the original `ideal.py` under `code/` and run the commands below. The expected SHA-256 of that file is `cc78ad324ddd69bd16f2eb55343c0479e13d349bf1c202901e3e57649490bf1f`.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 code/refit_fig4_reference_controls.py --workers 4
.\.venv\Scripts\python.exe -X utf8 code/fit_fig4_fig5_al_training_selection.py --workers 4 --reference-scores rebuilt/results/01_fig4_fig5_trait_prediction/02_reference_models/fig4_scores_by_split.csv
~~~

## 中文速查

运行 `python reproduce.py` 可用随包数据重绘图3–7、生成表1–8并重算正文统计，图1–2随包提供原图。完整复现命令可重算图6相关性，并在100轮划分上重新拟合图7的七组模型和C4的四组参数设置。公开流程从小区×时期的处理后数据及归档预测开始。融合点云受实验室共享协议限制，从点云重新提取特征需要经授权的本地数据。
