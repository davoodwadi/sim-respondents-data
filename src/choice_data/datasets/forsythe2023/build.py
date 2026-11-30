"""Standardized long-format Parquet builder for EV adoption (Forsythe et al. 2023) (`forsythe2023`)."""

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
from choice_data.datasets.forsythe2023.stimulus import (
    CAR_CONTEXT_TEXT,
    CHOICE_OPTIONS,
    CHOICE_STEM,
    N_TOTAL_RESPONDENTS,
    SUV_CONTEXT_TEXT,
    extract_all_tasks,
    load_raw_pooled_sheets,
)
from choice_data.persona_loaders import get_persona_source_columns, load_raw_forsythe2023_personas
from choice_data.persona_spec import load_persona_spec, standardize_dataframe

DATASET_KEY = "forsythe2023"
DATASET_DIR = Path(__file__).resolve().parent
DEFAULT_AUDIT_CSV_PATH = DATASET_DIR / "question_audit.csv"
DEFAULT_OVERRIDES_PATH = DATASET_DIR / "question_overrides.json"

STUDY_DB_TEXTS: dict[str, str] = {}


def _build_persona_df(raw_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    specs = load_persona_spec()
    raw_personas = load_raw_forsythe2023_personas(raw_dir)
    persona_cols = [attr for attr in specs if attr in raw_personas.columns]
    std = standardize_dataframe(
        raw_personas[["CASEID", *persona_cols]].copy(), dataset_key=DATASET_KEY, specs=specs
    )
    std["c_alphan"] = "US"
    out = std[["CASEID", "c_alphan", *persona_cols]].reset_index(drop=True)
    if len(out) != N_TOTAL_RESPONDENTS or out["CASEID"].nunique() != N_TOTAL_RESPONDENTS:
        raise ValueError(
            f"forsythe2023: expected {N_TOTAL_RESPONDENTS} unique respondents in persona table, got {len(out)}"
        )
    return out, persona_cols


def build_dataframe(
    raw_dir: Path | str,
    *,
    verify_raw: bool = True,
    audit_csv_path: Path = DEFAULT_AUDIT_CSV_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
) -> pd.DataFrame:
    """Build the standardized long-format DataFrame for `forsythe2023`."""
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
            f"forsythe2023: refusing to export questions that overlap locked persona attributes: {overlap}"
        )

    cbc_car, cbc_suv, _, _ = load_raw_pooled_sheets(zip_path=raw_zip)
    car_tasks, suv_tasks = extract_all_tasks(cbc_car, cbc_suv)
    resp_persona, persona_cols = _build_persona_df(raw_root)
    persona_by_id = resp_persona.set_index("CASEID")

    conjoint_map = {
        "car_choice": (car_tasks, CAR_CONTEXT_TEXT),
        "suv_choice": (suv_tasks, SUV_CONTEXT_TEXT),
    }

    frames: list[pd.DataFrame] = []
    for _, a_row in inc_df.iterrows():
        v_name = str(a_row["QuestionID"])
        row_key = f"{a_row['catalog_idx']}:{v_name}"
        q_type = str(a_row["kev_type"]).strip()
        if q_type != "choice":
            raise ValueError(f"{v_name}: must be exported as kev_type 'choice', got {q_type!r}")
        if v_name not in conjoint_map:
            raise KeyError(f"Unsupported forsythe2023 QuestionID included for export: {v_name!r}")

        tasks_df, in_block_ctx = conjoint_map[v_name]
        ctx_source = str(a_row["context_source"]).strip()
        raw_sep = str(a_row["context_sep"])
        ctx_sep = "\n\n" if raw_sep == "" else raw_sep.replace("\\n", "\n")
        drop_set = {s.strip() for s in str(a_row["drop_options"]).split("|") if s.strip()}

        ov = overrides[row_key] if row_key in overrides else {}
        stem_override = ov["stem"] if "stem" in ov else None
        opt_overrides: dict[str, str] = ov["options"] if "options" in ov else {}

        kept_codes, kept_texts, dropped = apply_option_edits(
            CHOICE_OPTIONS, drop_set, opt_overrides, v_name
        )
        if dropped:
            raise ValueError(f"{v_name}: dropping vehicle choice options is not supported")

        code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
        ctx_text = resolve_context_text(ctx_source, in_block_ctx, STUDY_DB_TEXTS)
        stem_text = stem_override if stem_override is not None else CHOICE_STEM
        full_q = f"{ctx_text}{ctx_sep}{stem_text}" if ctx_text else stem_text

        sub = persona_by_id.loc[tasks_df["CASEID"]].reset_index()
        sub = sub[["CASEID", "c_alphan", *persona_cols]].copy()
        designs = [
            f"{r.code_1}_{r.code_2}_{r.code_3}" for r in tasks_df.itertuples(index=False)
        ]
        ans_codes = [int(c) for c in tasks_df["choice_code"]]
        ans_texts = [code_to_text[c] for c in ans_codes]

        sub["v"] = v_name
        sub["qid"] = [f"forsythe2023:{v_name}:{d}" for d in designs]
        sub["label"] = [f"{v_name} ({d})" for d in designs]
        sub["question"] = full_q
        sub["type"] = q_type
        sub["reversed"] = False
        sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
        sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
        sub["option_descriptions"] = [
            [str(r.desc_1), str(r.desc_2), str(r.desc_3)]
            for r in tasks_df.itertuples(index=False)
        ]
        sub["answer_code"] = ans_codes
        sub["answer_text"] = ans_texts
        frames.append(sub.reset_index(drop=True))

    return pd.concat(frames, ignore_index=True)


def build_parquet(raw_dir: Path | str, out_dir: Path | str, *, verify_raw: bool = True) -> Path:
    """Build, validate, and atomically write the standardized Parquet table for `forsythe2023`."""
    df = build_dataframe(raw_dir, verify_raw=verify_raw)
    return write_validated_parquet(df, DATASET_KEY, out_dir)

