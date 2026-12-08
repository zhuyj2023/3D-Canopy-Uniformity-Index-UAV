"""Shared locations for analysis tables and fitted models."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

TRAIT_PREDICTION = RESULTS / "01_fig4_fig5_trait_prediction"
QUERY_RECORDS = TRAIT_PREDICTION / "01_query_records"
REFERENCE_MODELS = TRAIT_PREDICTION / "02_reference_models"
NESTED_FEATURE_SELECTION = TRAIT_PREDICTION / "03_nested_feature_selection"

SPATIAL_ANALYSIS = RESULTS / "02_cgi_and_spatial_features"
UPSTREAM_MODELS = SPATIAL_ANALYSIS / "01_upstream_models"
CGI = SPATIAL_ANALYSIS / "02_cgi"
SPATIAL_FEATURES = SPATIAL_ANALYSIS / "03_spatial_features"

YIELD_ASSOCIATIONS = RESULTS / "03_fig6_yield_associations"
FIXED_INDICATORS = YIELD_ASSOCIATIONS / "01_fixed_indicators"
SELECTED_3DUI_BY_STAGE = YIELD_ASSOCIATIONS / "02_selected_3dui_by_stage"
WHOLE_SEASON = YIELD_ASSOCIATIONS / "03_whole_season"
FIG6_DATA = YIELD_ASSOCIATIONS / "04_figure_data"
SCREENING_TRACE = YIELD_ASSOCIATIONS / "05_screening_trace"

YIELD_PREDICTION = RESULTS / "04_fig7_yield_prediction"
YIELD_MODEL_RESULTS = YIELD_PREDICTION / "01_model_results"
