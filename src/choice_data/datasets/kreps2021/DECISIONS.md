# Provenance and coding decisions for kreps2021

This document records the upstream archive contents, covariate harmonization rules, stimulus reconstruction sources, and audited export design for the Vaccines 2021 dataset based on Kreps et al. (2021, npj Vaccines, DOI 10.1038/s41541-021-00335-2). The study fielded a single-profile COVID-19 vaccine conjoint and misinformation survey experiment with United States adults in 2021 and serves as the Experiment 2 target dataset in our manuscript.

## Upstream archive and sample structure

The Harvard Dataverse replication archive (`dataverse_files.zip`, DOI 10.7910/DVN/ZYU6CO, CC0 1.0) contains the authors' Stata replication dataset and instrument documentation. Our loader reads the Stata table directly from `dataverse_files.zip` in memory without unpacking to disk. The analytic sample comprises 1,096 unique United States respondents who each evaluated seven hypothetical vaccine profiles, yielding 7,672 binary vaccination choice tasks (`vax_bin`) and 7,672 seven-point vaccination likelihood ratings (`vax_ord`), alongside substantive attitudinal and belief items. No PII columns are retained in the output table.

## Respondent covariate harmonization

All respondent background attributes for `kreps2021` are defined in `persona_spec.yaml` and loaded through `persona_loaders.py`. Country is assigned `United States` (`c_alphan = "US"`) for all 1,096 respondents, and demographic, geographic, socioeconomic, political, health, and pandemic-experience covariates are mapped strictly to canonical cross-study levels in `persona_spec.yaml`. Missing responses map to `NaN` and are omitted from respondent context strings. Locked covariate source columns are checked against `question_audit.csv` during export so no respondent covariate can appear as a target outcome.

## Stimulus reconstruction and audited export

Each hypothetical vaccine profile is serialized verbatim into a structured profile block (`format_profile_block_context`) indexed by a deterministic profile identifier (`PROFILE_ID_TO_TUPLE`), paired with the verbatim binary choice stem (`VAX_BIN_STEM`) or seven-point ordinal rating stem (`VAX_ORD_STEM`). In `vax_bin` (`type = "choice"`, 7,672 rows), respondents answer whether they would choose to take the described vaccine (`Yes` or `No`), with deterministic `qid` identifiers of the form `kreps2021:vax_bin:<profile_id>`. In `vax_ord` (`type = "score"`, `reversed = True`, 7,672 rows), respondents rate vaccination likelihood on the verbatim descending seven-point scale, with `qid` identifiers of the form `kreps2021:vax_ord:<profile_id>`. Across all audited items in `question_audit.csv`, including the binary and ordinal conjoint tasks plus the audited substantive health and vaccine-belief items (`SUBSTANTIVE_ITEM_SPECS`), the exporter outputs 27,355 rows across 1,096 respondents (17,534 `choice` rows and 9,821 `score` rows).

