# Cross-study covariate harmonization

Public discrete-choice and conjoint datasets encode respondent demographics and background variables using incompatible column names, numeric codebooks, bracket boundaries, and missing-value conventions. Rather than scattering ad hoc recoding rules across scripts, this package centralizes all cross-study respondent covariate harmonization in a single declarative specification, `src/choice_data/persona_spec.yaml`, enforced by `src/choice_data/persona_spec.py`.

## Declarative specification structure

Each top-level entry under `attributes` in `persona_spec.yaml` defines one canonical respondent covariate (for example `country`, `state`, `region`, `gender`, `age`, `race`, `hispanic`, `education`, `income`, `family_income`, `political_party`, `political_ideology`, `urban_rural`, or `residence_type`). An attribute entry specifies a human-readable `prompt` label used when serializing respondent context strings, a boolean `shared` flag distinguishing core covariates present across multiple datasets from study-specific background covariates, an ordered `levels` vocabulary listing every permitted canonical string, optional global `aliases` mapping common raw text spellings to canonical levels, optional `numeric_bins` for bucketing continuous integer ages (`18-29`, `30-49`, `50-64`, and `65+`), an optional `multi_select` flag for select-all-that-apply items such as race checkboxes, and optional per-dataset `dataset_overrides` when one study uses a wording or code requiring explicit disambiguation.

## Strict union semantics and fail-fast validation

Harmonization follows a strict meaning-preserving union principle. Whenever two studies use identical or semantically equivalent wording (such as `"Female"` and `"Woman"` under `gender`, or matching US state codes across surveys), they map to one shared canonical level. Whenever a study uses non-nested response brackets that cross another study's cutoffs (such as six-band age brackets `25-34` and `45-54` in `berke2023` and `wu2025` versus four-band age brackets `18-29`, `30-49`, `50-64`, and `65+` in `covid` and `kriner2026`, or binary relative labels `Older`/`Younger` and `Higher income`/`Lower income` in `kantorowicz2026` where dollar and year thresholds are undocumented), those categories are preserved verbatim as distinct canonical levels rather than imputed or collapsed with guesswork.

Every standardization pass in `standardize_column` and `standardize_dataframe` is strictly fail-fast. Blank strings, explicit refusal or missing tokens declared in `missing_values`, and upstream `NA` values map cleanly to `NaN` so downstream adapters omit absent attributes from respondent context strings rather than silently folding missingness into `"Other"`. Any raw value that does not match an explicit canonical level, global alias, numeric bin, multi-select token rule, or dataset override raises an immediate `ValueError` naming the dataset, attribute, and offending value.

## Multi-select race and country-scoped geographic dispatch

Select-all-that-apply race questions (used in `wu2025`, `berke2023`, `kriner2026`, `grummon2025`, and `covid`) are decoded from raw checkboxes inside `src/choice_data/persona_loaders.py` before harmonization so multi-racial responses map consistently to `"Two or more races"` rather than overloading `"Other"`. Geographic variables in multi-country studies such as `magistro2025` dispatch strictly by respondent country (`United States` versus `Canada`) so overlapping integer codes (`1` through `4`) never collide between US Census regions and Canadian provinces.

## Preventing covariate leakage into target outcomes

Every dataset builder calls `get_persona_source_columns(dataset_key)` from `src/choice_data/persona_loaders.py` and asserts that zero columns included as target outcomes in `question_audit.csv` overlap with the raw source columns locked for respondent covariates. This structural guard ensures that choice training and unseen-study evaluation never leak a respondent background feature into the predicted outcome table.

