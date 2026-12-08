# C4 parameter sensitivity

This analysis uses the pooled-stage 3DUI screening rule, the same 100 outer splits of 39 development and 17 held-out physical plots, and the same `yield_pre` baseline and random forest settings as Figure 7. It varies one parameter setting at a time.

| Scenario ID | Occupied gray levels | Voxel dimensions (mm) | Absolute coefficient magnitudes |
| --- | ---: | --- | --- |
| `final_s2` | 256 | 13 × 13 × 10 | 0.25, 0.50, 0.75 |
| `gray64` | 64 | 13 × 13 × 10 | 0.25, 0.50, 0.75 |
| `voxel26mm` | 256 | 26 × 26 × 20 | 0.25, 0.50, 0.75 |
| `equal_weights` | 256 | 13 × 13 × 10 | 0.50 only |

The spatial variants use the same split-specific point-level AGB, PNC, LCC and CGI values as the reference. All runs use 13 directions, nonperiodic bounds and an empty-voxel level of zero. The two spatial variants recalculate 16 raw plot-stage base metrics and fit their standardization using 39 development plots in each split and stage. The equal-magnitude variant uses the reference metrics and restricts the candidate catalogue to 12 distinct formulas per attribute, for a total of 48 candidates. The other scenarios use 36 formulas per attribute, for a total of 144 candidates.

Each setting ranks the eligible candidates by absolute Pearson correlation with measured harvest yield in the three pooled stage records of unique development plots queried by the five yield EAL members. It then retains 20 trait–formula pairs and refits each stage-specific random forest. The whole-season score averages the three predictions for each held-out plot and evaluates its single measured yield. The intervals use the same correction for overlapping splits as Figure 7. Differences are the setting's score minus the reference score.

## Inputs and outputs

- [64-level base metrics](gray64_raw.csv.gz) and [coarse-voxel base metrics](voxel26mm_raw.csv.gz). Each contains the 16 unstandardized metrics for 16800 split–plot–stage records, keyed by `split` and `ID`.
- [Extraction audit](extraction_audit.json). Where available, SHA-256 hashes link the native support manifest, packed trait-model batches, metadata, source tables and code. For the first split in each forest batch, the script regenerates all 168 reference texture panels and compares them with the archived reference.
- The split manifest, yield EAL queries, base predictors, selected 3DUI records and reference forecasts are in [the main data folder](../) and [the yield data folder](../yield/).
- [C4 output tables and stage forecasts](../../results/07_c4_parameter_sensitivity/). The summary reports mean held-out R², paired changes in R² and 95% confidence intervals. The output also records the 20 selected features per split and configuration and the scalers of both spatial variants.

## Reproduce

From the release root, `python reproduce.py` recalculates the C4 summaries from the archived stage forecasts. Run `python reproduce.py --fit-c4 --workers 4` to repeat screening, fitting and evaluation using the two bundled tables of precomputed plot-stage texture metrics.

The point-level implementation is in `code/rebuild_c4_texture_features.py`. Regenerating the base metrics from points requires authorized local access to the fused point clouds and fitted upstream models.
