# Adding a new choice dataset

This package is designed so researchers can add a new public or proprietary discrete-choice dataset without modifying existing builders or redistributing raw microdata. Adding a dataset touches five well-defined interfaces and finishes with automated schema and parity verification.

## Step 1. Register the upstream archive in sources.yaml

Place the downloaded upstream archive locally under `raw/<new_dataset_key>/<raw_filename>`, compute its byte size and SHA-256 checksum (via `compute_file_sha256` in `src/choice_data/schema.py`), and append a new block under `datasets` in `sources.yaml`. Record `paper_label`, `role`, `paper_doi`, `archive_doi`, `archive_url`, `raw_filename`, `raw_size_bytes`, `sha256`, the primary choice-task counts (`expected_num_options`, `expected_respondents`, and `expected_tasks`), and the full audited Parquet counts (`expected_parquet_respondents` and `expected_parquet_rows`). Confirm that `choice-data verify-raw --raw-dir ./raw --dataset <new_dataset_key>` succeeds.

## Step 2. Map respondent covariates in persona_spec.yaml and persona_loaders.py

Add a raw respondent covariate loader function `load_raw_<new_dataset_key>_personas(raw_dir)` in `src/choice_data/persona_loaders.py` that reads directly from `raw_dir / <new_dataset_key> / <raw_filename>` in memory, strips any PII columns on read, and returns a one-row-per-respondent DataFrame containing `CASEID` (prefixed `<new_dataset_key>_`) and raw covariate columns named with canonical `persona_spec.yaml` keys. Register the loader in `RAW_PERSONA_LOADERS` and record its locked upstream column mapping in `PERSONA_SOURCE_COLUMNS`. Reuse existing canonical levels in `src/choice_data/persona_spec.yaml` whenever wording and thresholds match; add new canonical levels or `dataset_overrides` whenever brackets do not nest cleanly, avoiding silent coercions. Verify that `load_standardized_personas("<new_dataset_key>", raw_dir)` succeeds with zero unmapped-value errors.

## Step 3. Reconstruct verbatim stimuli and audit items

Create a new subpackage at `src/choice_data/datasets/<new_dataset_key>/` containing `__init__.py`, `stimulus.py`, `question_audit.csv`, optional `question_tags.json`, `build.py`, and `DECISIONS.md`. In `stimulus.py`, write pure CPU functions that read from an explicit archive path parameter (never from package-relative paths) and reconstruct every context screen, choice stem, alternative label, and inline `option_descriptions` string verbatim from the replication archive, codebook, or published supplement. Record every survey item in `question_audit.csv` with explicit `include`, `kev_type` (`choice` or `score`), `context_source`, `context_sep`, `drop_options`, and `review_note` decisions, documenting every exclusion (such as attention checks, truncated stems, missing randomized context screens, or locked covariate columns) in `DECISIONS.md`.

## Step 4. Implement the validated Parquet builder and register the key

In `src/choice_data/datasets/<new_dataset_key>/build.py`, expose `build_dataframe(raw_dir, *, verify_raw=True)` and `build_parquet(raw_dir, out_dir, *, verify_raw=True)` using the shared helpers in `src/choice_data/datasets/_common.py` (`resolve_raw_archive`, `resolve_context_text`, `apply_option_edits`, and `write_validated_parquet`). Add `<new_dataset_key>` to `DATASET_KEYS` in `src/choice_data/datasets/__init__.py`. Because `write_validated_parquet` invokes `validate_choice_table` before atomically renaming the temporary file to `<out_dir>/<new_dataset_key>_long.parquet`, any missing column, invalid `answer_code`, length mismatch in `option_descriptions`, non-canonical covariate level, or forbidden PII column fails loudly before output is written.

## Step 5. Verify build, outputs, and synthetic tests

Run `choice-data build --raw-dir ./raw --out-dir ./processed --dataset <new_dataset_key>` followed by `choice-data verify-out --out-dir ./processed --dataset <new_dataset_key>` to confirm exact schema compliance and row/respondent counts. Finally, add unit tests using synthetic fixtures under `tests/` (never committing real respondent rows or raw archives) and run `pytest` to confirm the entire test suite passes cleanly on CPU.

