# Provenance and coding decisions for forsythe2023

This document records the upstream archive contents, covariate harmonization rules, stimulus reconstruction sources, and audited export design for the EV adoption dataset based on Forsythe et al. (2023, Proceedings of the National Academy of Sciences, DOI 10.1073/pnas.2219396120). The study fielded pooled choice-based conjoint experiments on passenger car and SUV electrification preferences among United States new-vehicle buyers.

## Upstream archive and sample structure

The Zenodo replication archive (`DrivingElectrificationReplication-v1.0.2.zip`, DOI 10.5281/zenodo.7901414, MIT license) contains the pooled car and SUV discrete-choice workbooks alongside survey demographic sheets. Our loader reads the pooled car and SUV choice-based conjoint sheets directly from the zip archive in memory. Across the car and SUV arms, the analytic cohort comprises 1,626 unique United States respondents who completed 15 choice tasks each, yielding 24,390 three-alternative discrete choice tasks in total. No PII columns are present in the exported data.

## Respondent covariate harmonization

All respondent background attributes for `forsythe2023` are defined in `persona_spec.yaml` and loaded through `persona_loaders.py`. Country is assigned `United States` (`c_alphan = "US"`), and respondent demographic covariates (such as gender, age, education, income, and household vehicle/housing characteristics present in the pooled survey demographic tables) are mapped strictly to canonical levels in `persona_spec.yaml`. Any missing values map to `NaN` and are omitted from respondent context strings. Locked covariate columns are verified against `question_audit.csv` at build time so no persona attribute can be exported as a target outcome.

## Stimulus reconstruction and audited export

The two included conjoint tasks in `question_audit.csv` are `car_choice` and `suv_choice`, both exported with `type = "choice"` and three choice alternatives (`Vehicle 1`, `Vehicle 2`, and `Vehicle 3`) per task. Vehicle attribute profiles (powertrain type, purchase price, operating cost, acceleration, driving range, fast-charging time, and body/segment context) are reconstructed verbatim from the pooled choice-task sheets into `option_descriptions`, paired with the vehicle-segment context block (`CAR_CONTEXT_TEXT` or `SUV_CONTEXT_TEXT`) and choice stem (`CHOICE_STEM`). Each choice task receives a deterministic `qid` encoding the exact three-alternative profile combination (`forsythe2023:<car_choice|suv_choice>:<code1>_<code2>_<code3>`). The exported Parquet contains exactly 24,390 `choice` rows across 1,626 respondents.

