"""Command-line interface for listing datasets, verifying raw archives, building Parquets, and validating outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import pandas as pd

from choice_data.datasets import DATASET_KEYS, build_dataset_parquet
from choice_data.persona_spec import load_persona_spec
from choice_data.schema import (
    DEFAULT_SOURCES_PATH,
    load_sources_manifest,
    validate_choice_table,
    verify_raw_archive,
)


def resolve_target_datasets(dataset_arg: str, manifest: dict[str, dict[str, object]]) -> list[str]:
    """Expand `--dataset` (`all` or comma-separated keys) into an ordered list of canonical dataset keys."""
    if dataset_arg == "all":
        return [key for key in DATASET_KEYS if key in manifest]
    requested = [token.strip() for token in dataset_arg.split(",") if token.strip()]
    if not requested:
        raise ValueError("--dataset must be 'all' or one or more comma-separated dataset keys")
    unknown = [key for key in requested if key not in manifest]
    if unknown:
        raise KeyError(f"Unknown dataset key(s) {unknown!r}; expected 'all' or subset of {list(manifest)}")
    return requested


def run_list(sources_path: Path = DEFAULT_SOURCES_PATH) -> None:
    """Print every dataset entry declared in `sources.yaml`."""
    manifest = load_sources_manifest(sources_path)
    for key, entry in manifest.items():
        print(
            f"{key:16s} role={entry['role']:11s} file={entry['raw_filename']} "
            f"url={entry['archive_url']}"
        )


def run_verify_raw(
    raw_dir: Path,
    dataset: str = "all",
    *,
    sources_path: Path = DEFAULT_SOURCES_PATH,
) -> list[Path]:
    """Verify byte size and SHA-256 checksums for the requested raw archives."""
    manifest = load_sources_manifest(sources_path)
    targets = resolve_target_datasets(dataset, manifest)
    verified_paths: list[Path] = []
    for key in targets:
        archive_path = verify_raw_archive(key, raw_dir, manifest=manifest)
        verified_paths.append(archive_path)
        print(f"OK verify-raw {key:16s} {archive_path} ({archive_path.stat().st_size:,} bytes)")
    return verified_paths


def run_build(
    raw_dir: Path,
    out_dir: Path,
    dataset: str = "all",
    *,
    verify_raw: bool = True,
    sources_path: Path = DEFAULT_SOURCES_PATH,
) -> list[Path]:
    """Build validated standardized Parquet tables for the requested datasets."""
    manifest = load_sources_manifest(sources_path)
    targets = resolve_target_datasets(dataset, manifest)
    built_paths: list[Path] = []
    for key in targets:
        started_at = time.monotonic()
        out_path = build_dataset_parquet(key, raw_dir, out_dir, verify_raw=verify_raw)
        elapsed = time.monotonic() - started_at
        df = pd.read_parquet(out_path, columns=["CASEID"])
        built_paths.append(out_path)
        print(
            f"OK build      {key:16s} rows={len(df):7,d} respondents={df['CASEID'].nunique():5,d} "
            f"-> {out_path} ({elapsed:.1f}s)"
        )
    return built_paths


def run_verify_out(
    out_dir: Path,
    dataset: str = "all",
    *,
    sources_path: Path = DEFAULT_SOURCES_PATH,
) -> list[Path]:
    """Validate generated Parquet tables against schema, PII guardrails, persona levels, and manifest counts."""
    manifest = load_sources_manifest(sources_path)
    targets = resolve_target_datasets(dataset, manifest)
    persona_specs = load_persona_spec()
    verified_paths: list[Path] = []
    for key in targets:
        parquet_path = out_dir / f"{key}_long.parquet"
        if not parquet_path.is_file():
            raise FileNotFoundError(f"{key}: expected built Parquet at {parquet_path}")
        df = pd.read_parquet(parquet_path)
        entry = manifest[key]
        expected_rows = int(entry["expected_parquet_rows"]) if "expected_parquet_rows" in entry else None
        expected_respondents = (
            int(entry["expected_parquet_respondents"]) if "expected_parquet_respondents" in entry else None
        )
        validate_choice_table(
            df,
            dataset_key=key,
            expected_respondents=expected_respondents,
            expected_tasks=expected_rows,
            persona_specs=persona_specs,
        )
        verified_paths.append(parquet_path)
        print(
            f"OK verify-out {key:16s} rows={len(df):7,d} respondents={df['CASEID'].nunique():5,d} "
            f"cols={len(df.columns):2d}"
        )
    return verified_paths


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI parser for `choice-data` subcommands."""
    parser = argparse.ArgumentParser(
        prog="choice-data",
        description="Verify public choice archives, build standardized Parquet tables, and validate outputs.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_cmd = subparsers.add_parser("list", help="List all nine datasets and their upstream archive URLs.")
    list_cmd.add_argument("--sources", type=Path, default=DEFAULT_SOURCES_PATH, help="Path to sources.yaml manifest.")

    verify_raw = subparsers.add_parser("verify-raw", help="Verify downloaded raw archive SHA-256 checksums.")
    verify_raw.add_argument("--raw-dir", type=Path, required=True, help="Directory holding downloaded raw archives.")
    verify_raw.add_argument("--dataset", default="all", help="Dataset key, comma-separated keys, or 'all'.")
    verify_raw.add_argument("--sources", type=Path, default=DEFAULT_SOURCES_PATH, help="Path to sources.yaml manifest.")

    build_cmd = subparsers.add_parser("build", help="Build standardized Parquet files from raw archives.")
    build_cmd.add_argument("--raw-dir", type=Path, required=True, help="Directory holding downloaded raw archives.")
    build_cmd.add_argument("--out-dir", type=Path, required=True, help="Directory for generated Parquet outputs.")
    build_cmd.add_argument("--dataset", default="all", help="Dataset key, comma-separated keys, or 'all'.")
    build_cmd.add_argument(
        "--skip-verify-raw",
        action="store_true",
        help="Skip raw archive SHA-256 verification before building.",
    )
    build_cmd.add_argument("--sources", type=Path, default=DEFAULT_SOURCES_PATH, help="Path to sources.yaml manifest.")

    verify_out = subparsers.add_parser("verify-out", help="Validate generated Parquet schemas and expected counts.")
    verify_out.add_argument("--out-dir", type=Path, required=True, help="Directory holding generated Parquet outputs.")
    verify_out.add_argument("--dataset", default="all", help="Dataset key, comma-separated keys, or 'all'.")
    verify_out.add_argument("--sources", type=Path, default=DEFAULT_SOURCES_PATH, help="Path to sources.yaml manifest.")

    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and dispatch to the requested pipeline subcommand."""
    args = build_argument_parser().parse_args(argv)
    if args.command == "list":
        run_list(sources_path=args.sources)
    elif args.command == "verify-raw":
        run_verify_raw(args.raw_dir, args.dataset, sources_path=args.sources)
    elif args.command == "build":
        run_build(
            args.raw_dir,
            args.out_dir,
            args.dataset,
            verify_raw=not args.skip_verify_raw,
            sources_path=args.sources,
        )
    elif args.command == "verify-out":
        run_verify_out(args.out_dir, args.dataset, sources_path=args.sources)
    else:
        raise ValueError(f"Unsupported CLI subcommand: {args.command!r}")


if __name__ == "__main__":
    main()

