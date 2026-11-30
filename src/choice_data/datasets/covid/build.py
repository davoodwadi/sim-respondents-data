"""Standardized long-format Parquet builder for Vaccines 2020 (Kreps et al. 2020) (`covid`)."""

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
from choice_data.datasets.covid.stimulus import (
    CHOICE_OPTIONS,
    CHOICE_STEM,
    CONJOINT_PAIR_INTRO,
    CONSENT_TEXT,
    DEMOGRAPHICS_INTRO_TEXT,
    EMPLOYMENT_INTRO_TEXT,
    END_OF_SURVEY_TEXT,
    INTRO_CONJOINT_TEXT,
    LIKERT_OPTIONS_DESC,
    LIKERT_STEM,
    POST_CONJOINT_SPECS,
    PROFILE_ID_TO_TUPLE,
    extract_choice_pairs_df,
    extract_respondent_df,
    format_profile_block_context,
    format_profile_description,
    load_raw_conjoint_df,
)
from choice_data.persona_loaders import get_persona_source_columns, load_raw_covid_personas
from choice_data.persona_spec import standardize_dataframe

DATASET_KEY = "covid"
DATASET_DIR = Path(__file__).resolve().parent
DEFAULT_AUDIT_CSV_PATH = DATASET_DIR / "question_audit.csv"
DEFAULT_OVERRIDES_PATH = DATASET_DIR / "question_overrides.json"

COVID_PERSONA_COLS = [
    "state",
    "gender",
    "age",
    "education",
    "religion",
    "political_ideology",
    "political_party",
    "income",
    "race",
    "health_insurance",
    "evangelical_christian",
    "recent_employment_change",
    "able_to_work_from_home",
    "flu_vaccination_frequency",
    "knows_someone_tested_positive_covid",
    "knows_someone_hospitalized_or_died_covid",
]

STUDY_DB_TEXTS = {
    "consent_info": CONSENT_TEXT,
    "intro_conjoint": INTRO_CONJOINT_TEXT,
    "employment_intro": EMPLOYMENT_INTRO_TEXT,
    "demographics_intro": DEMOGRAPHICS_INTRO_TEXT,
    "end_of_survey": END_OF_SURVEY_TEXT,
}


def _build_persona_df(raw_df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    resp_raw = extract_respondent_df(raw_df)
    std = standardize_dataframe(load_raw_covid_personas(raw_dir), dataset_key=DATASET_KEY)
    persona_cols = [c for c in std.columns if c not in ("CASEID", "country")]
    if persona_cols != COVID_PERSONA_COLS:
        raise ValueError(f"covid persona column drift: {persona_cols} != {COVID_PERSONA_COLS}")
    case_ids = "covid_" + resp_raw["respondent"].astype(str)
    if set(case_ids) != set(std["CASEID"].astype(str)):
        raise ValueError("covid: CASEID mismatch between raw_df and persona_loaders")
    std_by_case = std.set_index("CASEID")
    aligned = std_by_case.loc[case_ids.values].reset_index()
    aligned.insert(1, "respondent", resp_raw["respondent"].values)
    aligned.insert(2, "c_alphan", aligned["country"])
    cols = ["CASEID", "respondent", "c_alphan", "country", *COVID_PERSONA_COLS]
    out = aligned[cols].copy().reset_index(drop=True)
    if len(out) != 1_971 or out["CASEID"].nunique() != 1_971:
        raise ValueError(f"Expected 1,971 unique respondents in persona table, got {len(out)}")
    return out


def build_dataframe(
    raw_dir: Path | str,
    *,
    verify_raw: bool = True,
    audit_csv_path: Path = DEFAULT_AUDIT_CSV_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
) -> pd.DataFrame:
    """Build the standardized long-format DataFrame for `covid`."""
    raw_root = Path(raw_dir)
    raw_zip = resolve_raw_archive(DATASET_KEY, raw_root, verify_raw=verify_raw)
    if not audit_csv_path.exists():
        raise FileNotFoundError(f"Audit CSV not found: {audit_csv_path}")
    overrides = load_optional_overrides(overrides_path)

    raw_df = load_raw_conjoint_df(raw_path=raw_zip)
    audit_df = pd.read_csv(audit_csv_path, dtype=str, keep_default_na=False)
    inc_df = audit_df[audit_df["include"] == "True"].reset_index(drop=True)
    if len(inc_df) == 0:
        raise ValueError(f"No included questions found in {audit_csv_path}")

    persona_src_cols = get_persona_source_columns(DATASET_KEY)
    overlap = sorted(set(inc_df["QuestionID"]) & set(persona_src_cols))
    if overlap:
        raise ValueError(
            "covid: refusing to export questions that overlap with locked persona columns: "
            + ", ".join(f"{c} -> {persona_src_cols[c]}" for c in overlap)
        )

    resp_raw = extract_respondent_df(raw_df)
    resp_persona = _build_persona_df(raw_df, raw_root)
    persona_by_resp = resp_persona.set_index("respondent")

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

        if v_name == "vax_choice":
            pairs_df = extract_choice_pairs_df(raw_df)
            kept_codes, kept_texts, dropped_codes = apply_option_edits(
                CHOICE_OPTIONS, drop_set, opt_overrides, v_name
            )
            code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
            valid_pairs = (
                pairs_df.loc[~pairs_df["choice_code"].isin(dropped_codes)].reset_index(drop=True)
                if dropped_codes
                else pairs_df
            )

            ctx_text = resolve_context_text(
                ctx_source, CONJOINT_PAIR_INTRO, STUDY_DB_TEXTS, allow_empty_in_block=True
            )
            stem_text = stem_override if stem_override is not None else CHOICE_STEM
            full_q = f"{ctx_text}{ctx_sep}{stem_text}" if ctx_text else stem_text

            sub = persona_by_resp.loc[valid_pairs["respondent"]].reset_index()
            sub = sub[["CASEID", "respondent", "c_alphan", "country", *COVID_PERSONA_COLS]].copy()

            descs_col: list[list[str | None]] = []
            for pa, pb in zip(valid_pairs["profile_a"], valid_pairs["profile_b"], strict=True):
                raw_descs_by_code: dict[int, str | None] = {
                    1: format_profile_description(str(pa)),
                    2: format_profile_description(str(pb)),
                    3: None,
                }
                descs_col.append([raw_descs_by_code[c] for c in kept_codes])

            ans_codes = [int(c) for c in valid_pairs["choice_code"]]
            ans_texts: list[str] = []
            for c in ans_codes:
                if c not in code_to_text:
                    raise ValueError(f"vax_choice: unexpected answer code {c!r}")
                ans_texts.append(code_to_text[c])

            sub["v"] = "vax_choice"
            sub["qid"] = "covid:vax_choice:" + valid_pairs["pair_key"].astype(str)
            sub["label"] = "vax_choice (" + valid_pairs["pair_key"].astype(str) + ")"
            sub["question"] = full_q
            sub["type"] = q_type
            sub["reversed"] = False
            sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
            sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
            sub["option_descriptions"] = descs_col
            sub["answer_code"] = ans_codes
            sub["answer_text"] = ans_texts
            frames.append(sub.reset_index(drop=True))
            continue

        if v_name == "vax_likert":
            kept_codes, kept_texts, dropped_codes = apply_option_edits(
                LIKERT_OPTIONS_DESC, drop_set, opt_overrides, v_name
            )
            code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
            vaxord_int = raw_df["vaxord"].astype(int)
            valid_mask = ~vaxord_int.isin(dropped_codes) if dropped_codes else pd.Series(True, index=raw_df.index)
            valid_prof = raw_df.loc[valid_mask].reset_index(drop=True)

            stem_text = stem_override if stem_override is not None else LIKERT_STEM
            q_by_pid: dict[str, str] = {}
            for pid in PROFILE_ID_TO_TUPLE:
                ctx_text = resolve_context_text(
                    ctx_source, format_profile_block_context(pid), STUDY_DB_TEXTS, allow_empty_in_block=True
                )
                q_by_pid[pid] = f"{ctx_text}{ctx_sep}{stem_text}" if ctx_text else stem_text

            sub = persona_by_resp.loc[valid_prof["respondent"]].reset_index()
            sub = sub[["CASEID", "respondent", "c_alphan", "country", *COVID_PERSONA_COLS]].copy()

            pids = valid_prof["profile_id"].astype(str).tolist()
            ans_codes = [int(v) for v in valid_prof["vaxord"]]
            ans_texts = []
            for c in ans_codes:
                if c not in code_to_text:
                    raise ValueError(f"vax_likert: unexpected vaxord code {c!r}")
                ans_texts.append(code_to_text[c])

            sub["v"] = "vax_likert"
            sub["qid"] = ["covid:vax_likert:" + pid for pid in pids]
            sub["label"] = ["vax_likert (" + pid + ")" for pid in pids]
            sub["question"] = [q_by_pid[pid] for pid in pids]
            sub["type"] = q_type
            sub["reversed"] = True
            sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
            sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
            sub["option_descriptions"] = [None for _ in range(len(sub))]
            sub["answer_code"] = ans_codes
            sub["answer_text"] = ans_texts
            frames.append(sub.reset_index(drop=True))
            continue

        if v_name not in POST_CONJOINT_SPECS:
            raise KeyError(f"Unsupported COVID QuestionID included for export: {v_name!r}")

        spec = POST_CONJOINT_SPECS[v_name]
        kept_codes, kept_texts, dropped_codes = apply_option_edits(
            spec["options"], drop_set, opt_overrides, v_name
        )
        code_to_text = dict(zip(kept_codes, kept_texts, strict=True))

        col_s = resp_raw[v_name]
        valid_mask = col_s.notna()
        if dropped_codes:
            col_num = pd.to_numeric(col_s, errors="raise")
            valid_mask = valid_mask & (~col_num.isin(dropped_codes))

        sub = resp_persona.loc[valid_mask].reset_index(drop=True).copy()
        ans_raw = pd.to_numeric(col_s.loc[valid_mask], errors="raise")
        ans_codes = []
        ans_texts = []
        for val in ans_raw:
            ival = int(val)
            if ival not in code_to_text or float(ival) != float(val):
                raise ValueError(f"{v_name}: unexpected answer value {val!r}")
            ans_codes.append(ival)
            ans_texts.append(code_to_text[ival])

        ctx_text = resolve_context_text(
            ctx_source, spec["in_block_db_text"], STUDY_DB_TEXTS, allow_empty_in_block=True
        )
        stem_text = stem_override if stem_override is not None else spec["question_stem"]
        full_q = f"{ctx_text}{ctx_sep}{stem_text}" if ctx_text else stem_text

        sub["v"] = v_name
        sub["qid"] = f"covid:{v_name}"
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
    """Build, validate, and atomically write the standardized Parquet table for `covid`."""
    df = build_dataframe(raw_dir, verify_raw=verify_raw)
    return write_validated_parquet(df, DATASET_KEY, out_dir)

