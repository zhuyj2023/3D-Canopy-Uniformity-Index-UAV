# 3D-Canopy-Uniformity-Index-UAV
Code and model for the paper: Novel 3D canopy uniformity index from UAV multi-source data fusion for improved cross-year yield estimation
## Overview
This repository contains the source code for the paper "Novel 3D canopy uniformity index from UAV multi-source data fusion for improved cross-year yield estimation".

Conventional 2D UAV remote sensing primarily captures the spectral response of the canopy surface, which is inherently limited in characterizing the 3D functional heterogeneity within the crop stand. To address this gap, this framework fuses UAV-borne LiDAR point clouds with co-registered multispectral imagery to construct a 3D functional trait point cloud for maize canopies. 

The repository implements an **Ensemble Active Learning (AL)** strategy combined with **advanced feature selection** (Random Forest & mRMR) to achieve robust cross-year estimation of key physiological traits and yield.
## Key Features of the Codebase
- **Hybrid Feature Selection**: Combines Random Forest importance with mRMR (Minimum Redundancy Maximum Relevance) to select the most informative 3D and spectral features.
- **Ensemble Active Learning**: Integrates multiple querying strategies (`ideal`, `greedy_x`, `greedy_xy`, `qbc`, `irdm`) with inverse-distance weighting to minimize labeling costs and maximize cross-year prediction accuracy.
## Directory Structure
```text
.
├── data/                       # Data Directory
│   ├── 2021全年.csv            # Training data (2021)
│   └── 2022全年.csv            # Testing data (2022)
│
├── results/                    # Output Directory for Results
│   ├── *_rf_fs.csv            # Random Forest Feature Selection results
│   ├── *_mrmr_fs.csv          # mRMR Feature Selection results
│   └── *_FS+EM_result.csv     # Final Ensemble Model metrics
│
── main_script.py              # Main entry point (Your code)
│                               # Contains: evaluate_model, feature selection loop
│
── utils.py                    # (Optional) Utility functions
│
└── README.md                   # Project documentation
