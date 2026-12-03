# Public choice-data standardization pipeline (`sim-respondents-data`)

This standalone open-source package implements the choice-data standardization pipeline accompanying [Wadi and Ma (2026), Training decision models for simulating human respondents](https://arxiv.org/abs/2611.31613). It provides the canonical Parquet schema, cross-study respondent covariate harmonization rules, verbatim stimulus reconstructors, audited question metadata, and automated build and verification tooling that convert nine publicly archived discrete-choice studies into a uniform representation for decision-model choice training and econometric evaluation. No third-party respondent microdata, derived Parquet tables, or publisher PDFs are redistributed. Researchers download the original public replication archives from their upstream repositories and run a single CPU-only command to reproduce every training, validation, and held-out test dataset bit for bit.

## Quickstart

Install the lightweight CPU-only package into a Python 3.11 or newer environment using `pip install -e .` (or `pip install -e ".[dev]"` to include `pytest`). No GPU, PyTorch, or CUDA dependencies are required. Building `kantorowicz2026` additionally requires `Rscript` on `PATH` because its upstream replication files are distributed as serialized R `.RDS` objects.

Inspect all nine registered datasets and their upstream archive URLs with `choice-data list`, then place each downloaded public archive at `raw/<dataset_key>/<raw_filename>` as specified in `sources.yaml`. Verify raw archive integrity, build the standardized Parquet tables, and validate all output invariants and row counts with three commands.

```bash
choice-data list
choice-data verify-raw --raw-dir ./raw --dataset all
choice-data build --raw-dir ./raw --out-dir ./processed --dataset all
choice-data verify-out --out-dir ./processed --dataset all
```

Pass a comma-separated list of dataset keys (for example `--dataset covid,grummon2025,kreps2021`) to build or verify a subset of datasets. Run `pytest` from the repository root to execute the synthetic CPU-only unit and CLI test suite without downloading any upstream archives.

## Repository layout

```text
sim-respondents-data/
  .gitignore                    # Blocks raw archives, derived Parquet microdata, PDFs, and scratch files
  README.md                     # Quickstart, dataset overview, schema summary, and citation
  LICENSE                       # MIT license for pipeline code and curated metadata
  CITATION.cff                  # Machine-readable citation metadata
  pyproject.toml                # CPU-only package config (numpy, pandas, pyarrow, pyyaml, openpyxl)
  sources.yaml                  # Archive manifest: DOIs/URLs, raw filenames, SHA-256 digests, expected counts
  docs/
    schema.md                   # Output Parquet column specification, invariants, and toy example row
    harmonization.md            # Cross-study covariate harmonization rules and fail-fast contract
    adding-a-dataset.md         # Guide for adding a new public or proprietary choice dataset
  src/
    choice_data/
      __init__.py               # Public Python API for builders, validation, harmonization, and adapters
      cli.py                    # CLI: `choice-data list`, `verify-raw`, `build`, and `verify-out`
      schema.py                 # Output table validation, one-hot encoding, and PII-column guardrails
      persona_spec.yaml         # Single source of truth for canonical covariate names, levels, and aliases
      persona_spec.py           # Fail-fast YAML loader and DataFrame standardizer
      persona_loaders.py        # Per-dataset raw covariate extractors for the nine released datasets
      option_labels.py          # Shared Stata value-label formatting helpers
      adapters.py               # Model-agnostic adapters (Python/JSON records and KEV prompt views)
      datasets/
        __init__.py             # Dataset registry mapping canonical keys to builder modules
        _common.py              # Shared archive verification, option editing, and atomic Parquet export
        wu2025/                 # Electricity (Wu et al. 2025)
        berke2023/              # Drones (Berke et al. 2023)
        kriner2026/             # Flights (Goldfarb, Kriner et al. 2026)
        forsythe2023/           # EV adoption (Forsythe et al. 2023)
        grummon2025/            # Food labels (Grummon et al. 2025)
        covid/                  # Vaccines 2020 (Kreps et al. 2020)
        kantorowicz2026/        # Consumer rights (Kantorowicz-Reznichenko et al. 2026)
        magistro2025/           # AI & offshoring (Magistro et al. 2026)
        kreps2021/              # Vaccines 2021 (Kreps et al. 2021)
  tests/
    test_persona_spec.py        # Schema integrity, alias resolution, and fail-fast error tests
    test_schema.py              # Output contract, one-hot matching, and PII-exclusion tests
    test_cli.py                 # Synthetic end-to-end CLI verification tests
  raw/                          # Git-ignored local directory for downloaded upstream archives
  processed/                    # Git-ignored local directory written by `choice-data build`
```

Each dataset directory under `src/choice_data/datasets/<key>/` contains `stimulus.py` (verbatim stimulus reconstruction), `build.py` (validated Parquet exporter), `question_audit.csv` (curated item inclusion, type, and context metadata), optional `question_tags.json` (question taxonomy tags), and `DECISIONS.md` (provenance and coding decision log).

## Datasets covered by the release

The package covers the nine public discrete-choice datasets evaluated across Experiment 1 and Experiment 2 of Wadi and Ma (2026). The table below summarizes each dataset's primary choice task counts ($K$, primary respondents, and primary choice tasks) alongside the full audited long-table row count written to `<dataset_key>_long.parquet`.

| Dataset key | Paper label | Role in paper | $K$ | Primary $N$ | Primary tasks | Parquet rows | Expected raw archive |
|---|---|---|---:|---:|---:|---:|---|
| `wu2025` | Electricity (Wu et al. 2025) | Exp. 1 training dataset | 2 | 1,861 | 18,591 | 82,771 | `dataverse_files.zip` |
| `berke2023` | Drones (Berke et al. 2023) | Exp. 1 training dataset | 2 | 3,625 | 36,297 | 43,727 | `drones-consumer-privacy-master.zip` |
| `kriner2026` | Flights (Goldfarb, Kriner et al. 2026) | Exp. 1 validation dataset | 2 | 1,000 | 5,000 | 9,000 | `Goldfarb_etal_SAF_JCP_replication.dta` |
| `forsythe2023` | EV adoption (Forsythe et al. 2023) | Exp. 1 validation dataset | 3 | 1,626 | 24,390 | 24,390 | `DrivingElectrificationReplication-v1.0.2.zip` |
| `grummon2025` | Food labels (Grummon et al. 2025) | Exp. 1 held-out test dataset | 3 | 5,633 | 33,798 | 114,899 | `ParentFile_wide.dta` |
| `covid` | Vaccines 2020 (Kreps et al. 2020) | Exp. 1 held-out test dataset | 3 | 1,971 | 9,855 | 39,308 | `dataverse_files.zip` |
| `kantorowicz2026` | Consumer rights (Kantorowicz-Reznichenko et al. 2026) | Exp. 1 held-out test dataset | 2 | 2,242 | 26,823 | 26,823 | `dataverse_files.zip` |
| `magistro2025` | AI & offshoring (Magistro et al. 2026) | Exp. 1 held-out test dataset | 5 | 5,525 | 21,005 | 55,298 | `dataverse_files.zip` |
| `kreps2021` | Vaccines 2021 (Kreps et al. 2021) | Exp. 2 target dataset | 2 | 1,096 | 7,672 | 27,355 | `dataverse_files.zip` |

## Open-weight models

Open-weight decision models trained with this standardized choice format are published on Hugging Face in the [CHOICE Decision Models collection](https://huggingface.co/collections/davoodwadi/choice-decision-models-6b11ddb87d6ceedd5d080d80), linked with the accompanying [Hugging Face paper page](https://huggingface.co/papers/2611.31613). The release includes [`davoodwadi/choice-0.8b`](https://huggingface.co/davoodwadi/choice-0.8b), [`davoodwadi/choice-4b`](https://huggingface.co/davoodwadi/choice-4b), and [`davoodwadi/choice-9b`](https://huggingface.co/davoodwadi/choice-9b), initialized from KEV checkpoints and choice-trained across all eight non-validation studies while holding out Flights and EV adoption for validation checkpoint selection.

## Documentation and data governance

Detailed specifications are documented in `docs/schema.md` (exact Arrow and Pandas column types, list invariants, PII guardrails, and adapter record format), `docs/harmonization.md` (declarative covariate vocabulary and strict fail-fast rules), and `docs/adding-a-dataset.md` (workflow for adding new public or proprietary choice studies).

To respect dataset licenses, copyright, and respondent privacy, raw replication archives (`.zip`, `.dta`, `.csv`, `.xlsx`, `.rds`), derived Parquet microdata (`*_long.parquet`), and published journal articles or supplementary PDFs are never committed to this repository and are blocked via `.gitignore`. Any upstream Qualtrics IP or geolocation fields (such as `IPAddress`, `LocationLatitude`, and `LocationLongitude` in `wu2025`) are dropped in memory on read and verified absent by automated schema checks.

## Citation

If you use this standardization pipeline or its curated metadata in your research, please cite the accompanying preprint alongside the original public choice studies listed in `sources.yaml`.

```bibtex
@article{wadi2026training,
  title={Training decision models for simulating human respondents},
  author={Wadi, Davood and Ma, Yu},
  journal={arXiv preprint arXiv:2611.31613},
  year={2026}
}
```

## License

The standardization pipeline code, schemas, and curated metadata in this repository are released under the MIT License (see `LICENSE`). All underlying survey and choice microdata, as well as any verbatim survey text read from upstream replication archives, remain governed by the licenses and terms of use of their original authors and public repositories listed in `sources.yaml`.
