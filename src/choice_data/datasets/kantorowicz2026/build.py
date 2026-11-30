"""Standardized long-format Parquet builder for Consumer rights (Kantorowicz-Reznichenko et al. 2026) (`kantorowicz2026`)."""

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
from choice_data.datasets.kantorowicz2026.stimulus import (
    COMPUTER_CHOICE_OPTIONS,
    COMPUTER_CHOICE_STEM,
    LAUNDRY_CHOICE_OPTIONS,
    LAUNDRY_CHOICE_STEM,
    N_TOTAL_RESPONDENTS,
    build_survey_audit_artifacts,
    extract_all_tasks,
    extract_respondent_df,
    load_raw_dfs,
)
from choice_data.persona_loaders import get_persona_source_columns, load_raw_kantorowicz2026_personas
from choice_data.persona_spec import standardize_dataframe

DATASET_KEY = "kantorowicz2026"
DATASET_DIR = Path(__file__).resolve().parent
DEFAULT_AUDIT_CSV_PATH = DATASET_DIR / "question_audit.csv"
DEFAULT_OVERRIDES_PATH = DATASET_DIR / "question_overrides.json"

KANTOROWICZ2026_PERSONA_COLS = ["gender", "age", "education", "income"]
STUDY_DB_TEXTS: dict[str, str] = {}


def _build_persona_df(comp_df: pd.DataFrame, laundry_df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    resp_df = extract_respondent_df(comp_df, laundry_df)
    std = standardize_dataframe(load_raw_kantorowicz2026_personas(raw_dir), dataset_key=DATASET_KEY)
    persona_cols = [c for c in std.columns if c not in ("CASEID", "country")]
    if persona_cols != KANTOROWICZ2026_PERSONA_COLS:
        raise ValueError(f"kantorowicz2026 persona column drift: {persona_cols} != {KANTOROWICZ2026_PERSONA_COLS}")
    case_ids = "kantorowicz2026_" + resp_df["Response.ID"].astype(str)
    if set(case_ids) != set(std["CASEID"].astype(str)):
        raise ValueError("kantorowicz2026: CASEID mismatch between raw_df and persona_loaders")
    std_by_case = std.set_index("CASEID")
    aligned = std_by_case.loc[case_ids.values].reset_index()
    aligned.insert(1, "Response.ID", resp_df["Response.ID"].values)
    aligned.insert(2, "c_alphan", aligned["country"])
    out = aligned[["CASEID", "Response.ID", "c_alphan", "country", *KANTOROWICZ2026_PERSONA_COLS]].reset_index(
        drop=True
    )
    if len(out) != N_TOTAL_RESPONDENTS or out["CASEID"].nunique() != N_TOTAL_RESPONDENTS:
        raise ValueError(f"Expected {N_TOTAL_RESPONDENTS} unique respondents in persona table, got {len(out)}")
    return out


def build_dataframe(
    raw_dir: Path | str,
    *,
    verify_raw: bool = True,
    audit_csv_path: Path = DEFAULT_AUDIT_CSV_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
) -> pd.DataFrame:
    """Build the standardized long-format DataFrame for `kantorowicz2026`."""
    raw_root = Path(raw_dir)
    raw_zip = resolve_raw_archive(DATASET_KEY, raw_root, verify_raw=verify_raw)
    if not audit_csv_path.exists():
        raise FileNotFoundError(f"Audit CSV not found: {audit_csv_path}")
    overrides = load_optional_overrides(overrides_path)

    comp_df, laundry_df = load_raw_dfs(raw_zip=raw_zip)
    resp_persona = _build_persona_df(comp_df, laundry_df, raw_root)
    persona_by_resp = resp_persona.set_index("Response.ID")
    comp_tasks, laundry_tasks = extract_all_tasks(comp_df, laundry_df)

    catalog_df, _, details = build_survey_audit_artifacts(raw_zip=raw_zip)
    catalog = catalog_df.set_index(catalog_df["catalog_idx"] + ":" + catalog_df["QuestionID"])

    audit_df = pd.read_csv(audit_csv_path, dtype=str, keep_default_na=False)
    inc_df = audit_df[audit_df["include"] == "True"].reset_index(drop=True)
    if len(inc_df) == 0:
        raise ValueError(f"No included questions found in {audit_csv_path}")

    persona_src_cols = get_persona_source_columns(DATASET_KEY)
    overlap = sorted(set(inc_df["QuestionID"]) & set(persona_src_cols))
    if overlap:
        raise ValueError(
            "kantorowicz2026: refusing to export questions that overlap with locked persona columns: "
            + ", ".join(f"{c} -> {persona_src_cols[c]}" for c in overlap)
        )

    conjoint_map = {
        "computer_choice": (comp_tasks, COMPUTER_CHOICE_OPTIONS, COMPUTER_CHOICE_STEM),
        "laundry_choice": (laundry_tasks, LAUNDRY_CHOICE_OPTIONS, LAUNDRY_CHOICE_STEM),
    }

    frames: list[pd.DataFrame] = []
    for _, a_row in inc_df.iterrows():
        v_name = a_row["QuestionID"]
        row_key = f"{a_row['catalog_idx']}:{v_name}"
        if row_key not in catalog.index:
            raise KeyError(f"{row_key}: not in the current survey catalog (stimulus.py)")
        cat_row = catalog.loc[row_key]
        if a_row["QuestionText"] != cat_row["QuestionText"]:
            raise ValueError(f"{row_key}: QuestionText in the audit CSV differs from stimulus.py; use overrides instead")
        q_type = a_row["kev_type"].strip()
        if q_type not in {"choice", "score"}:
            raise ValueError(f"{v_name}: unexpected kev_type {q_type!r}")

        raw_sep = a_row["context_sep"]
        ctx_sep = "\n\n" if raw_sep == "" else raw_sep.replace("\\n", "\n")
        drop_set = {s.strip() for s in a_row["drop_options"].split("|") if s.strip()}
        ov = overrides[row_key] if row_key in overrides else {}
        stem_text = ov["stem"] if "stem" in ov else cat_row["QuestionText"]
        opt_overrides: dict[str, str] = ov["options"] if "options" in ov else {}
        ctx_text = resolve_context_text(
            a_row["context_source"], details["items"][row_key]["in_block_db_text"], STUDY_DB_TEXTS
        )
        full_q = f"{ctx_text}{ctx_sep}{stem_text}" if ctx_text else stem_text

        if v_name not in conjoint_map:
            raise KeyError(f"{v_name}: export supports {sorted(conjoint_map)} only")
        if q_type != "choice":
            raise ValueError(f"{v_name} must be exported as kev_type 'choice'")
        tasks_df, raw_options, expected_stem = conjoint_map[v_name]
        if stem_text != expected_stem and "stem" not in ov:
            raise ValueError(f"{v_name}: catalog stem differs from the expected choice stem")
        kept_codes, kept_texts, dropped = apply_option_edits(raw_options, drop_set, opt_overrides, v_name)
        if dropped:
            raise ValueError(f"{v_name}: dropping Option A or Option B is not supported")

        code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
        sub = persona_by_resp.loc[tasks_df["Response.ID"]].reset_index()
        sub = sub[["CASEID", "Response.ID", "c_alphan", "country", *KANTOROWICZ2026_PERSONA_COLS]].copy()
        designs = [f"{r.code_a}_{r.code_b}" for r in tasks_df.itertuples(index=False)]
        sub["v"] = v_name
        sub["qid"] = [f"kantorowicz2026:{v_name}:{d}" for d in designs]
        sub["label"] = [f"{v_name} ({d})" for d in designs]
        sub["question"] = full_q
        sub["type"] = q_type
        sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
        sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
        sub["option_descriptions"] = [[str(r.desc_a), str(r.desc_b)] for r in tasks_df.itertuples(index=False)]
        sub["answer_code"] = [int(a) for a in tasks_df["choice_code"]]
        sub["answer_text"] = [code_to_text[int(a)] for a in tasks_df["choice_code"]]
        frames.append(sub.reset_index(drop=True))

    return pd.concat(frames, ignore_index=True)


def build_parquet(raw_dir: Path | str, out_dir: Path | str, *, verify_raw: bool = True) -> Path:
    """Build, validate, and atomically write the standardized Parquet table for `kantorowicz2026`."""
    df = build_dataframe(raw_dir, verify_raw=verify_raw)
    return write_validated_parquet(df, DATASET_KEY, out_dir)

