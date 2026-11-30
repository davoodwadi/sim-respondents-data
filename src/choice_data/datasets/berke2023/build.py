"""Standardized long-format Parquet builder for Drones (Berke et al. 2023) (`berke2023`)."""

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
from choice_data.datasets.berke2023.stimulus import (
    CHOICE_OPTIONS,
    FREQ_OPTIONS,
    N_RESPONDENTS,
    PRIVACY_EXPLAINER_TEXT,
    VENDOR_INTRO_TEXTS,
    YES_NO_DK_OPTIONS,
    build_survey_audit_artifacts,
    choice_stem,
    extract_choices_df,
    load_raw_df,
    option_descriptions,
)
from choice_data.persona_loaders import get_persona_source_columns, load_raw_berke2023_personas
from choice_data.persona_spec import standardize_dataframe

DATASET_KEY = "berke2023"
DATASET_DIR = Path(__file__).resolve().parent
DEFAULT_AUDIT_CSV_PATH = DATASET_DIR / "question_audit.csv"
DEFAULT_OVERRIDES_PATH = DATASET_DIR / "question_overrides.json"

BERKE2023_PERSONA_COLS = [
    "state",
    "gender",
    "age",
    "race",
    "family_income",
    "urban_rural",
    "residence_type",
    "online_shopping_frequency",
    "takeout_delivery_frequency",
    "online_grocery_frequency",
]

STUDY_DB_TEXTS = {
    "privacy_explainer": PRIVACY_EXPLAINER_TEXT,
    **{f"intro_v{v}": text for v, text in enumerate(VENDOR_INTRO_TEXTS)},
}

SINGLE_QUESTION_OPTIONS: dict[str, list[tuple[int, str]]] = {
    "Q_online_shopping": FREQ_OPTIONS,
    "Q_takeout_food": FREQ_OPTIONS,
    "Q_online_groceries": FREQ_OPTIONS,
    "Q_v_1": YES_NO_DK_OPTIONS,
    "Q_v_2": YES_NO_DK_OPTIONS,
}


def _build_persona_df(raw_df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    std = standardize_dataframe(load_raw_berke2023_personas(raw_dir), dataset_key=DATASET_KEY)
    persona_cols = [c for c in std.columns if c not in ("CASEID", "country")]
    if persona_cols != BERKE2023_PERSONA_COLS:
        raise ValueError(f"berke2023 persona column drift: {persona_cols} != {BERKE2023_PERSONA_COLS}")
    case_ids = "berke2023_" + raw_df["ResponseId"].astype(str)
    if set(case_ids) != set(std["CASEID"].astype(str)):
        raise ValueError("berke2023: CASEID mismatch between raw_df and persona_loaders")
    std_by_case = std.set_index("CASEID")
    aligned = std_by_case.loc[case_ids.values].reset_index()
    aligned.insert(1, "ResponseId", raw_df["ResponseId"].astype(str).values)
    aligned.insert(2, "c_alphan", aligned["country"])
    out = aligned[["CASEID", "ResponseId", "c_alphan", "country", *BERKE2023_PERSONA_COLS]].reset_index(drop=True)
    if len(out) != N_RESPONDENTS or out["CASEID"].nunique() != N_RESPONDENTS:
        raise ValueError(f"Expected {N_RESPONDENTS} unique respondents in persona table, got {len(out)}")
    return out


def build_dataframe(
    raw_dir: Path | str,
    *,
    verify_raw: bool = True,
    audit_csv_path: Path = DEFAULT_AUDIT_CSV_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
) -> pd.DataFrame:
    """Build the standardized long-format DataFrame for `berke2023`."""
    raw_root = Path(raw_dir)
    raw_zip = resolve_raw_archive(DATASET_KEY, raw_root, verify_raw=verify_raw)
    if not audit_csv_path.exists():
        raise FileNotFoundError(f"Audit CSV not found: {audit_csv_path}")
    overrides = load_optional_overrides(overrides_path)

    raw_df = load_raw_df(raw_zip=raw_zip)
    resp_persona = _build_persona_df(raw_df, raw_root)
    persona_by_resp = resp_persona.set_index("ResponseId")
    choices_df = extract_choices_df(raw_df)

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
            "berke2023: refusing to export questions that overlap with locked persona columns: "
            + ", ".join(f"{c} -> {persona_src_cols[c]}" for c in overlap)
        )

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

        if v_name.startswith("delivery_choice_v"):
            if q_type != "choice":
                raise ValueError(f"{v_name} must be exported as kev_type 'choice'")
            v = int(v_name[len("delivery_choice_v") :])
            if stem_text != choice_stem(v) and "stem" not in ov:
                raise ValueError(f"{v_name}: catalog stem differs from the generated choice stem")
            kept_codes, kept_texts, dropped = apply_option_edits(CHOICE_OPTIONS, drop_set, opt_overrides, v_name)
            if dropped:
                raise ValueError(f"{v_name}: dropping Ground vehicle or Drone is not supported")
            sub_c = choices_df[choices_df["v"] == v].reset_index(drop=True)
            designs = [f"gc{r.gc}_gt{r.gt}_dc{r.dc}_dt{r.dt}_dp{r.dp}" for r in sub_c.itertuples(index=False)]
            sub = persona_by_resp.loc[sub_c["ResponseId"]].reset_index()
            sub = sub[["CASEID", "ResponseId", "c_alphan", "country", *BERKE2023_PERSONA_COLS]].copy()
            code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
            sub["v"] = v_name
            sub["qid"] = [f"berke2023:{v_name}:{d}" for d in designs]
            sub["label"] = [f"{v_name} ({d})" for d in designs]
            sub["question"] = full_q
            sub["type"] = q_type
            sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
            sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
            sub["option_descriptions"] = [
                list(option_descriptions(v, r.gc, r.gt, r.dc, r.dt, r.dp)) for r in sub_c.itertuples(index=False)
            ]
            sub["answer_code"] = [int(a) for a in sub_c["answer"]]
            sub["answer_text"] = [code_to_text[int(a)] for a in sub_c["answer"]]
            frames.append(sub.reset_index(drop=True))
            continue

        if v_name not in SINGLE_QUESTION_OPTIONS:
            raise KeyError(f"{v_name}: export supports the delivery choices and {sorted(SINGLE_QUESTION_OPTIONS)} only")
        kept_codes, kept_texts, dropped = apply_option_edits(
            SINGLE_QUESTION_OPTIONS[v_name], drop_set, opt_overrides, v_name
        )
        code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
        ans = pd.to_numeric(raw_df[v_name], errors="raise")
        valid = ans.notna() & ~ans.isin(dropped)
        sub = resp_persona.loc[valid.values].reset_index(drop=True).copy()
        ans_codes = []
        for val in ans[valid]:
            ival = int(val)
            if float(ival) != float(val) or ival not in code_to_text:
                raise ValueError(f"{v_name}: unexpected answer value {val!r}")
            ans_codes.append(ival)
        sub["v"] = v_name
        sub["qid"] = f"berke2023:{v_name}"
        sub["label"] = v_name
        sub["question"] = full_q
        sub["type"] = q_type
        sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
        sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
        sub["option_descriptions"] = [None for _ in range(len(sub))]
        sub["answer_code"] = ans_codes
        sub["answer_text"] = [code_to_text[c] for c in ans_codes]
        frames.append(sub)

    return pd.concat(frames, ignore_index=True)


def build_parquet(raw_dir: Path | str, out_dir: Path | str, *, verify_raw: bool = True) -> Path:
    """Build, validate, and atomically write the standardized Parquet table for `berke2023`."""
    df = build_dataframe(raw_dir, verify_raw=verify_raw)
    return write_validated_parquet(df, DATASET_KEY, out_dir)

