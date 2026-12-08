# Manuscript table references

The eight CSV files were extracted from `20261207_Revised Manuscript (B4 and C5 updated).docx` with `code/extract_manuscript_table_references.py`. Its SHA-256 is `cca670edf5d5173a08397c61051d169e3c02cbeb3c2c16c6b542ece4bb0de7bb`.

The four Table 4 feature labels were refreshed from the formatted manuscript `20261207_Revised Manuscript (Formatting checked).docx` with SHA-256 `bafe66afed919cd81369737b4e280759bbdf1ee0699d9a6488cbf269d174dd52`.

Table 1 was refreshed from `20261208_Revised Manuscript (Sampling and SPAD updated).docx` with SHA-256 `8007ef5f143e81aa75381fd4eb9ae200e62a4f8eec2444aacc6c481aa8bed595`. Its two year columns report the matched UAV acquisition and field sampling dates, growth stages, and days after planting (DAP; sowing date = day 0).

Tables 1–4 document the sensor bands, vegetation and texture index formulas, height-layer and whole-point descriptors, and fixed 3D texture formulas. Formulas are in LaTeX notation extracted from the Word equations. In Tables 3 and 4, `T` stands for AGB, PNC, LCC, or CGI. The standardized metrics in Table 4 use the 13-direction means.

Tables 5–8 contain the published display values. Run `code/build_manuscript_tables.py` to regenerate and compare them with these references. It derives Tables 5 and 6 from the 100 split-level VI+TI scores, uses those scores and selected feature counts for Table 7, and formats the full-precision seasonal summary of the seven final yield configurations for Table 8. PNC RMSE in Tables 5 and 6 is in percentage points. AGB and yield RMSE are in kg/ha and LCC RMSE is in μg/cm².

