"""Standardized long-format Parquet builder for Food labels (Grummon et al. 2025) (`grummon2025`)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from choice_data.datasets._common import (
    load_optional_overrides,
    resolve_context_text,
    resolve_raw_archive,
    write_validated_parquet,
)
from choice_data.datasets.grummon2025.stimulus import (
    ARM_NAMES,
    CONSUMER_UNDERSTANDING_INTRO,
    DEBRIEF_TEXT,
    SHOPPING_INTRO_TEXT,
    get_arm_variant_spec,
    load_analytic_cohort,
)
from choice_data.persona_loaders import get_persona_source_columns, load_raw_grummon2025_personas
from choice_data.persona_spec import standardize_dataframe

DATASET_KEY = "grummon2025"
DATASET_DIR = Path(__file__).resolve().parent
DEFAULT_AUDIT_CSV_PATH = DATASET_DIR / "question_audit.csv"
DEFAULT_OVERRIDES_PATH = DATASET_DIR / "question_overrides.json"

GRUMMON2025_PERSONA_COLS = [
    "gender",
    "age",
    "education",
    "family_income",
    "hispanic",
    "race",
    "household_size",
    "children_in_household",
    "nutrition_label_use",
    "snap_benefits",
    "wic_benefits",
    "online_grocery_share",
    "nutrition_literacy_score",
]

STUDY_DB_TEXTS = {
    "shopping_intro": SHOPPING_INTRO_TEXT,
    "consumer_understanding_intro": CONSUMER_UNDERSTANDING_INTRO,
    "debrief": DEBRIEF_TEXT,
}


def _build_persona_df(clean_df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    std = standardize_dataframe(load_raw_grummon2025_personas(raw_dir), dataset_key=DATASET_KEY)
    persona_cols = [c for c in std.columns if c not in ("CASEID", "country")]
    if persona_cols != GRUMMON2025_PERSONA_COLS:
        raise ValueError(f"grummon2025 persona column drift: {persona_cols} != {GRUMMON2025_PERSONA_COLS}")

    case_ids = "grummon2025_" + clean_df["participantid"].astype(str)
    if set(case_ids) != set(std["CASEID"].astype(str)):
        raise ValueError("grummon2025: CASEID mismatch between clean_df and persona_loaders")
    std_by_case = std.set_index("CASEID")
    aligned = std_by_case.loc[case_ids.values].reset_index()
    aligned.insert(1, "participantid", clean_df["participantid"].astype(str).values)
    aligned.insert(2, "arm", clean_df["foplcond"].astype(str).values)
    aligned.insert(3, "c_alphan", aligned["country"])
    expected_cols = ["CASEID", "participantid", "arm", "c_alphan", "country", *GRUMMON2025_PERSONA_COLS]
    resp_df = aligned[expected_cols].copy()
    resp_df.index = clean_df.index
    if len(resp_df) != len(clean_df) or resp_df["CASEID"].nunique() != len(clean_df):
        raise ValueError(f"Expected {len(clean_df)} unique respondents in persona table, got {len(resp_df)}")
    return resp_df


def build_dataframe(
    raw_dir: Path | str,
    *,
    verify_raw: bool = True,
    audit_csv_path: Path = DEFAULT_AUDIT_CSV_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
) -> pd.DataFrame:
    """Build the standardized long-format DataFrame for `grummon2025`."""
    raw_root = Path(raw_dir)
    raw_dta = resolve_raw_archive(DATASET_KEY, raw_root, verify_raw=verify_raw)
    if not audit_csv_path.exists():
        raise FileNotFoundError(f"Audit CSV not found: {audit_csv_path}")
    overrides = load_optional_overrides(overrides_path)

    clean_df = load_analytic_cohort(raw_path=raw_dta)
    audit_df = pd.read_csv(audit_csv_path, dtype=str, keep_default_na=False)
    inc_df = audit_df[audit_df["include"] == "True"].reset_index(drop=True)
    if len(inc_df) == 0:
        raise ValueError(f"No included questions found in {audit_csv_path}")

    persona_src_cols = get_persona_source_columns(DATASET_KEY)
    overlap = sorted(set(inc_df["QuestionID"]) & set(persona_src_cols))
    if overlap:
        raise ValueError(
            "grummon2025: refusing to export questions that overlap with locked persona columns: "
            + ", ".join(f"{c} -> {persona_src_cols[c]}" for c in overlap)
        )

    resp_df = _build_persona_df(clean_df, raw_root)
    frames: list[pd.DataFrame] = []

    for _, a_row in inc_df.iterrows():
        v_name = str(a_row["QuestionID"])
        row_key = f"{a_row['catalog_idx']}:{v_name}"
        q_type = str(a_row["kev_type"]).strip()
        if q_type not in {"choice", "score"}:
            raise ValueError(f"{v_name}: unexpected kev_type {q_type!r}")

        ctx_source = str(a_row["context_source"]).strip() if "context_source" in a_row else ""
        raw_sep = str(a_row["context_sep"]) if "context_sep" in a_row else ""
        ctx_sep = "\n\n" if raw_sep == "" else raw_sep.replace("\\n", "\n")
        drop_raw = str(a_row["drop_options"]) if "drop_options" in a_row else ""
        drop_set = {s.strip() for s in drop_raw.split("|") if s.strip()}

        ov = overrides.get(row_key, {})
        stem_override = ov.get("stem")
        opt_overrides: dict[str, str] = ov.get("options", {})

        arm_specs: dict[str, dict] = {}
        dropped_codes: set[int] = set()
        for arm_name in ARM_NAMES:
            raw_spec = get_arm_variant_spec(v_name, arm_name)
            raw_codes = [int(c) for c in raw_spec["option_codes"]]
            raw_texts = [str(t) for t in raw_spec["option_texts"]]
            raw_descs = raw_spec["option_descriptions"]

            kept_codes: list[int] = []
            kept_texts: list[str] = []
            kept_descs: list[str | None] | None = [] if raw_descs is not None else None
            for idx_o, (c, rt) in enumerate(zip(raw_codes, raw_texts, strict=True)):
                if rt in drop_set:
                    dropped_codes.add(c)
                    continue
                kept_codes.append(c)
                kept_texts.append(opt_overrides.get(rt, rt))
                if kept_descs is not None and raw_descs is not None:
                    kept_descs.append(raw_descs[idx_o])

            if len(kept_codes) < 2:
                raise ValueError(f"{v_name} ({arm_name}): fewer than 2 options remain after drop_options={drop_set}")

            ctx_text = resolve_context_text(
                ctx_source, raw_spec["context"], STUDY_DB_TEXTS, allow_empty_in_block=True
            )
            stem_text = stem_override if stem_override is not None else raw_spec["question_stem"]
            full_q = f"{ctx_text}{ctx_sep}{stem_text}" if ctx_text else stem_text

            arm_specs[arm_name] = {
                "question": full_q,
                "option_codes": kept_codes,
                "option_texts": kept_texts,
                "option_descriptions": kept_descs,
                "code_to_text": dict(zip(kept_codes, kept_texts, strict=True)),
            }

        valid_mask = clean_df[v_name].notna()
        if dropped_codes:
            col_num = pd.to_numeric(clean_df[v_name], errors="raise")
            valid_mask = valid_mask & (~col_num.isin(dropped_codes))

        sub = resp_df.loc[valid_mask].copy()
        ans_raw = pd.to_numeric(clean_df.loc[valid_mask, v_name], errors="raise")
        arms = sub["arm"].tolist()

        q_col: list[str] = []
        codes_col: list[list[int]] = []
        texts_col: list[list[str]] = []
        descs_col: list[list[str | None] | None] = []
        ans_codes: list[int] = []
        ans_texts: list[str] = []

        for arm_name, val in zip(arms, ans_raw, strict=True):
            sp = arm_specs[arm_name]
            ival = int(val)
            if ival not in sp["code_to_text"] or float(ival) != float(val):
                raise ValueError(f"{v_name} ({arm_name}): unexpected answer value {val!r}")
            q_col.append(sp["question"])
            codes_col.append(list(sp["option_codes"]))
            texts_col.append(list(sp["option_texts"]))
            descs_col.append(
                list(sp["option_descriptions"]) if sp["option_descriptions"] is not None else None
            )
            ans_codes.append(ival)
            ans_texts.append(sp["code_to_text"][ival])

        sub["v"] = v_name
        sub["qid"] = "grummon2025:" + sub["arm"] + ":" + v_name
        sub["label"] = sub["arm"] + ": " + v_name
        sub["question"] = q_col
        sub["type"] = q_type
        sub["reversed"] = False
        sub["option_codes"] = codes_col
        sub["option_texts"] = texts_col
        sub["option_descriptions"] = descs_col
        sub["answer_code"] = ans_codes
        sub["answer_text"] = ans_texts
        frames.append(sub.reset_index(drop=True))

    return pd.concat(frames, ignore_index=True)


def build_parquet(raw_dir: Path | str, out_dir: Path | str, *, verify_raw: bool = True) -> Path:
    """Build, validate, and atomically write the standardized Parquet table for `grummon2025`."""
    df = build_dataframe(raw_dir, verify_raw=verify_raw)
    return write_validated_parquet(df, DATASET_KEY, out_dir)

