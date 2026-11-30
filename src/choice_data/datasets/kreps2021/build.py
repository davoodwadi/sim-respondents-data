"""Standardized long-format Parquet builder for Vaccines 2021 (Kreps et al. 2021) (`kreps2021`)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from choice_data.datasets._common import (
    apply_option_edits,
    load_optional_overrides,
    resolve_context_text,
    resolve_raw_archive,
    write_validated_parquet,
)
from choice_data.datasets.kreps2021.stimulus import (
    N_RESPONDENTS,
    PROFILE_ID_TO_TUPLE,
    SUBSTANTIVE_ITEM_SPECS,
    VAX_BIN_OPTIONS,
    VAX_BIN_STEM,
    VAX_ORD_OPTIONS,
    VAX_ORD_STEM,
    extract_conjoint_tasks_df,
    format_profile_block_context,
    load_raw_dta,
)
from choice_data.persona_loaders import get_persona_source_columns, load_raw_kreps2021_personas
from choice_data.persona_spec import load_persona_spec, standardize_dataframe

DATASET_KEY = "kreps2021"
DATASET_DIR = Path(__file__).resolve().parent
DEFAULT_AUDIT_CSV_PATH = DATASET_DIR / "question_audit.csv"
DEFAULT_OVERRIDES_PATH = DATASET_DIR / "question_overrides.json"

STUDY_DB_TEXTS: dict[str, str] = {}


def _build_persona_df(raw_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    specs = load_persona_spec()
    raw_personas = load_raw_kreps2021_personas(raw_dir)
    persona_cols = [attr for attr in specs if attr in raw_personas.columns]
    std = standardize_dataframe(raw_personas[["CASEID", *persona_cols]].copy(), dataset_key=DATASET_KEY, specs=specs)
    std["c_alphan"] = "US"
    out = std[["CASEID", "c_alphan", *persona_cols]].reset_index(drop=True)
    if len(out) != N_RESPONDENTS or out["CASEID"].nunique() != N_RESPONDENTS:
        raise ValueError(f"kreps2021: expected {N_RESPONDENTS} unique respondents in persona table, got {len(out)}")
    return out, persona_cols


def build_dataframe(
    raw_dir: Path | str,
    *,
    verify_raw: bool = True,
    audit_csv_path: Path = DEFAULT_AUDIT_CSV_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
) -> pd.DataFrame:
    """Build the standardized long-format DataFrame for `kreps2021`."""
    raw_root = Path(raw_dir)
    raw_zip = resolve_raw_archive(DATASET_KEY, raw_root, verify_raw=verify_raw)
    if not audit_csv_path.exists():
        raise FileNotFoundError(f"Audit CSV not found: {audit_csv_path}")
    overrides = load_optional_overrides(overrides_path)

    audit_df = pd.read_csv(audit_csv_path, dtype=str, keep_default_na=False)
    inc_df = audit_df[audit_df["include"] == "True"].reset_index(drop=True)
    if len(inc_df) == 0:
        raise ValueError(f"No included questions found in {audit_csv_path}")

    persona_source_cols = get_persona_source_columns(DATASET_KEY)
    overlap = [q for q in inc_df["QuestionID"] if q in persona_source_cols]
    if overlap:
        raise ValueError(
            f"kreps2021: refusing to export questions that overlap locked persona attributes: {overlap}"
        )

    raw_df, _, _ = load_raw_dta(zip_path=raw_zip)
    tasks_df = extract_conjoint_tasks_df(raw_df)
    resp_persona, persona_cols = _build_persona_df(raw_root)
    persona_by_id = resp_persona.set_index("CASEID")

    frames: list[pd.DataFrame] = []
    for _, a_row in inc_df.iterrows():
        v_name = str(a_row["QuestionID"])
        row_key = f"{a_row['catalog_idx']}:{v_name}"
        q_type = str(a_row["kev_type"]).strip()
        if q_type not in {"choice", "score"}:
            raise ValueError(f"{v_name}: unexpected kev_type {q_type!r}")

        ctx_source = str(a_row["context_source"]).strip()
        raw_sep = str(a_row["context_sep"])
        ctx_sep = "\n\n" if raw_sep == "" else raw_sep.replace("\\n", "\n")
        drop_set = {s.strip() for s in str(a_row["drop_options"]).split("|") if s.strip()}

        ov = overrides[row_key] if row_key in overrides else {}
        stem_override = ov["stem"] if "stem" in ov else None
        opt_overrides: dict[str, str] = ov["options"] if "options" in ov else {}

        if v_name in ("vax_bin", "vax_ord"):
            raw_opts = VAX_BIN_OPTIONS if v_name == "vax_bin" else VAX_ORD_OPTIONS
            default_stem = VAX_BIN_STEM if v_name == "vax_bin" else VAX_ORD_STEM
            is_reversed = v_name == "vax_ord"

            kept_codes, kept_texts, dropped_codes = apply_option_edits(
                raw_opts, drop_set, opt_overrides, v_name
            )
            code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
            valid_tasks = (
                tasks_df.loc[~tasks_df[v_name].isin(dropped_codes)].reset_index(drop=True)
                if dropped_codes
                else tasks_df
            )

            stem_text = stem_override if stem_override is not None else default_stem
            q_by_pid: dict[str, str] = {}
            for pid in PROFILE_ID_TO_TUPLE:
                ctx_text = resolve_context_text(ctx_source, format_profile_block_context(pid), STUDY_DB_TEXTS)
                q_by_pid[pid] = f"{ctx_text}{ctx_sep}{stem_text}" if ctx_text else stem_text

            sub = persona_by_id.loc[valid_tasks["CASEID"]].reset_index()
            sub = sub[["CASEID", "c_alphan", *persona_cols]].copy()
            pids = valid_tasks["profile_id"].astype(str).tolist()
            ans_codes = [int(c) for c in valid_tasks[v_name]]
            ans_texts = [code_to_text[c] for c in ans_codes]

            sub["v"] = v_name
            sub["qid"] = [f"kreps2021:{v_name}:{pid}" for pid in pids]
            sub["label"] = [f"{v_name} ({pid})" for pid in pids]
            sub["question"] = [q_by_pid[pid] for pid in pids]
            sub["type"] = q_type
            sub["reversed"] = is_reversed
            sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
            sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
            sub["option_descriptions"] = [None for _ in range(len(sub))]
            sub["answer_code"] = ans_codes
            sub["answer_text"] = ans_texts
            frames.append(sub.reset_index(drop=True))
            continue

        if v_name not in SUBSTANTIVE_ITEM_SPECS:
            raise KeyError(f"Unsupported kreps2021 QuestionID included for export: {v_name!r}")

        spec = SUBSTANTIVE_ITEM_SPECS[v_name]
        raw_map: dict[int, int] = spec["raw_code_map"]
        kept_codes, kept_texts, dropped_codes = apply_option_edits(
            spec["options"], drop_set, opt_overrides, v_name
        )
        code_to_text = dict(zip(kept_codes, kept_texts, strict=True))

        col_s = raw_df[v_name]
        valid_idx = col_s.notna()
        raw_vals = pd.to_numeric(col_s.loc[valid_idx], errors="raise").astype(int)
        unexpected = set(raw_vals.unique()) - set(raw_map.keys())
        if unexpected:
            raise ValueError(f"kreps2021.{v_name}: unexpected raw answer values {sorted(unexpected)}")
        mapped_vals = raw_vals.map(raw_map)
        keep_mask = ~mapped_vals.isin(dropped_codes) if dropped_codes else pd.Series(True, index=mapped_vals.index)
        kept_mapped = mapped_vals.loc[keep_mask]
        kept_caseids = raw_df.loc[kept_mapped.index, "ResponseId"].astype(str)

        sub = persona_by_id.loc[kept_caseids].reset_index()
        sub = sub[["CASEID", "c_alphan", *persona_cols]].copy()
        ctx_text = resolve_context_text(ctx_source, spec["in_block_db_text"], STUDY_DB_TEXTS)
        stem_text = stem_override if stem_override is not None else spec["question_stem"]
        full_q = f"{ctx_text}{ctx_sep}{stem_text}" if ctx_text else stem_text

        ans_codes = [int(c) for c in kept_mapped]
        ans_texts = [code_to_text[c] for c in ans_codes]

        sub["v"] = v_name
        sub["qid"] = f"kreps2021:{v_name}"
        sub["label"] = v_name
        sub["question"] = full_q
        sub["type"] = q_type
        sub["reversed"] = bool(spec["reversed"])
        sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
        sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
        sub["option_descriptions"] = [None for _ in range(len(sub))]
        sub["answer_code"] = ans_codes
        sub["answer_text"] = ans_texts
        frames.append(sub.reset_index(drop=True))

    return pd.concat(frames, ignore_index=True)


def build_parquet(raw_dir: Path | str, out_dir: Path | str, *, verify_raw: bool = True) -> Path:
    """Build, validate, and atomically write the standardized Parquet table for `kreps2021`."""
    df = build_dataframe(raw_dir, verify_raw=verify_raw)
    return write_validated_parquet(df, DATASET_KEY, out_dir)

