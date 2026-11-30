"""Shared builder helpers used across all nine dataset subpackages."""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path

import pandas as pd

from choice_data.persona_spec import load_persona_spec
from choice_data.schema import (
    DEFAULT_SOURCES_PATH,
    load_sources_manifest,
    resolve_raw_archive_path,
    validate_choice_table,
    verify_raw_archive,
)


def resolve_raw_archive(
    dataset_key: str,
    raw_dir: Path | str,
    *,
    verify_raw: bool = True,
    sources_path: Path = DEFAULT_SOURCES_PATH,
) -> Path:
    """Resolve and optionally SHA-256 verify a dataset's raw archive under `raw_dir`."""
    manifest = load_sources_manifest(sources_path)
    if verify_raw:
        return verify_raw_archive(dataset_key, Path(raw_dir), manifest=manifest)
    return resolve_raw_archive_path(dataset_key, Path(raw_dir), manifest=manifest)


def load_optional_overrides(overrides_path: Path | None) -> dict[str, dict]:
    """Load `question_overrides.json` when present, returning an empty mapping otherwise."""
    if overrides_path is None or not overrides_path.exists():
        return {}
    return json.loads(overrides_path.read_text(encoding="utf-8"))


def resolve_context_text(
    context_source: str,
    in_block_ctx: str,
    study_db_texts: Mapping[str, str],
    *,
    allow_empty_in_block: bool = False,
) -> str:
    """Resolve an audit `context_source` directive into prompt context text."""
    cs = context_source.strip()
    if cs == "":
        return ""
    if cs == "in_block_db":
        if in_block_ctx == "" and not allow_empty_in_block:
            raise ValueError("context_source is in_block_db but the row has no in-block context")
        return in_block_ctx
    if cs.startswith("prefix:"):
        return cs[len("prefix:") :].strip()
    if cs.startswith("qid:"):
        parts: list[str] = []
        for q in cs[len("qid:") :].split("+"):
            q = q.strip()
            if not q:
                continue
            if q not in study_db_texts:
                raise KeyError(f"Unknown context_source qid {q!r} (available: {sorted(study_db_texts)})")
            parts.append(study_db_texts[q])
        return "\n\n".join(parts)
    raise ValueError(f"Unsupported context_source: {context_source!r}")


def apply_option_edits(
    raw_pairs: list[tuple[int, str]],
    drop_set: set[str],
    opt_overrides: Mapping[str, str],
    variable_name: str,
) -> tuple[list[int], list[str], set[int]]:
    """Filter dropped options and apply optional text overrides while verifying at least two options remain."""
    unknown = drop_set - {text for _, text in raw_pairs}
    if unknown:
        raise ValueError(f"{variable_name}: drop_options not among the options: {sorted(unknown)}")
    kept_codes: list[int] = []
    kept_texts: list[str] = []
    dropped_codes: set[int] = set()
    for code, raw_text in raw_pairs:
        if raw_text in drop_set:
            dropped_codes.add(int(code))
            continue
        kept_codes.append(int(code))
        kept_texts.append(opt_overrides[raw_text] if raw_text in opt_overrides else raw_text)
    if len(kept_codes) < 2:
        raise ValueError(f"{variable_name}: fewer than 2 options remain after drop_options={drop_set}")
    return kept_codes, kept_texts, dropped_codes


def write_validated_parquet(
    dataframe: pd.DataFrame,
    dataset_key: str,
    output_dir: Path | str,
    *,
    filename: str | None = None,
) -> Path:
    """Validate `dataframe` against the canonical schema and write it atomically to Parquet."""
    specs = load_persona_spec()
    validate_choice_table(dataframe, dataset_key=dataset_key, persona_specs=specs)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (filename if filename is not None else f"{dataset_key}_long.parquet")
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    dataframe.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, out_path)
    return out_path
