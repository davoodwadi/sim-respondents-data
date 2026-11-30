"""Standardized long-format Parquet builder for AI & offshoring (Magistro et al. 2026) (`magistro2025`)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from choice_data.datasets._common import (
    apply_option_edits,
    load_optional_overrides,
    resolve_raw_archive,
    write_validated_parquet,
)
from choice_data.datasets.magistro2025.stimulus import (
    AGREE_OPTIONS,
    ARM_WORDING,
    CONJOINT_AI_STEM,
    CONJOINT_OFFSHORING_STEM,
    N_TOTAL_RESPONDENTS,
    POLICY_ITEMS,
    POLICY_STEM_TEMPLATE,
    SUPPORT_OPTIONS,
    build_survey_audit_artifacts,
    extract_conjoint_tasks,
    load_raw_df,
)
from choice_data.persona_loaders import get_persona_source_columns, load_raw_magistro2025_personas
from choice_data.persona_spec import standardize_dataframe

DATASET_KEY = "magistro2025"
DATASET_DIR = Path(__file__).resolve().parent
DEFAULT_AUDIT_CSV_PATH = DATASET_DIR / "question_audit.csv"
DEFAULT_OVERRIDES_PATH = DATASET_DIR / "question_overrides.json"

MAGISTRO2025_PERSONA_COLS = [
    "region",
    "state",
    "gender",
    "age",
    "education",
    "income",
    "political_party",
]


def _build_persona_df(raw_df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    std = standardize_dataframe(load_raw_magistro2025_personas(raw_dir), dataset_key=DATASET_KEY)
    persona_cols = [c for c in std.columns if c not in ("CASEID", "country")]
    if persona_cols != MAGISTRO2025_PERSONA_COLS:
        raise ValueError(f"magistro2025 persona column drift: {persona_cols} != {MAGISTRO2025_PERSONA_COLS}")
    ids = raw_df["ID"].astype(int)
    case_ids = "magistro2025_" + ids.astype(str)
    if set(case_ids) != set(std["CASEID"].astype(str)):
        raise ValueError("magistro2025: CASEID mismatch between raw_df and persona_loaders")
    std_by_case = std.set_index("CASEID")
    aligned = std_by_case.loc[case_ids.values].reset_index()
    aligned.insert(1, "respondent", ids.values)
    aligned.insert(2, "c_alphan", aligned["country"])
    out = aligned[["CASEID", "respondent", "c_alphan", "country", *MAGISTRO2025_PERSONA_COLS]].reset_index(drop=True)
    if len(out) != N_TOTAL_RESPONDENTS or out["CASEID"].nunique() != N_TOTAL_RESPONDENTS:
        raise ValueError(f"Expected {N_TOTAL_RESPONDENTS} unique respondents in persona table, got {len(out)}")
    return out


def _combine_context(context_source: str, row_ctx: str, stem: str, ctx_sep: str) -> str:
    cs = context_source.strip()
    if cs == "":
        return stem
    if cs == "in_block_db":
        if row_ctx == "":
            raise ValueError("context_source is in_block_db but row has no in-block context")
        return f"{row_ctx}{ctx_sep}{stem}"
    if cs.startswith("prefix:"):
        pref = cs[len("prefix:") :].strip()
        return f"{pref}{ctx_sep}{stem}" if pref else stem
    raise ValueError(f"Unsupported context_source: {context_source!r}")


def build_dataframe(
    raw_dir: Path | str,
    *,
    verify_raw: bool = True,
    audit_csv_path: Path = DEFAULT_AUDIT_CSV_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
) -> pd.DataFrame:
    """Build the standardized long-format DataFrame for `magistro2025`."""
    raw_root = Path(raw_dir)
    raw_zip = resolve_raw_archive(DATASET_KEY, raw_root, verify_raw=verify_raw)
    if not audit_csv_path.exists():
        raise FileNotFoundError(f"Audit CSV not found: {audit_csv_path}")
    overrides = load_optional_overrides(overrides_path)

    raw_df = load_raw_df(raw_path=raw_zip)
    resp_persona = _build_persona_df(raw_df, raw_root)
    persona_by_id = resp_persona.set_index("respondent")
    ai_tasks, off_tasks = extract_conjoint_tasks(raw_df)

    catalog_df, _, _ = build_survey_audit_artifacts(raw_df)
    catalog = catalog_df.set_index(catalog_df["catalog_idx"] + ":" + catalog_df["QuestionID"])

    audit_df = pd.read_csv(audit_csv_path, dtype=str, keep_default_na=False)
    inc_df = audit_df[audit_df["include"] == "True"].reset_index(drop=True)
    if len(inc_df) == 0:
        raise ValueError(f"No included questions found in {audit_csv_path}")

    persona_src_cols = get_persona_source_columns(DATASET_KEY)
    overlap = sorted(set(inc_df["QuestionID"]) & set(persona_src_cols))
    if overlap:
        raise ValueError(
            "magistro2025: refusing to export questions that overlap with locked persona columns: "
            + ", ".join(f"{c} -> {persona_src_cols[c]}" for c in overlap)
        )

    conjoint_map = {
        "conjoint_ai": (ai_tasks, CONJOINT_AI_STEM),
        "conjoint_offshoring": (off_tasks, CONJOINT_OFFSHORING_STEM),
    }
    policy_specs: dict[str, tuple[str, bool]] = {}
    for prefix in ("policy_ai_offshoregr", "tables_policygr"):
        for idx, text, has_ph in POLICY_ITEMS:
            policy_specs[f"{prefix}_{idx}"] = (text, has_ph)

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
        stem_override = ov["stem"] if "stem" in ov else None
        opt_overrides: dict[str, str] = ov["options"] if "options" in ov else {}

        if v_name in conjoint_map:
            tasks_df, expected_stem = conjoint_map[v_name]
            stem_text = stem_override if stem_override is not None else expected_stem
            kept_codes, kept_texts, dropped = apply_option_edits(SUPPORT_OPTIONS, drop_set, opt_overrides, v_name)
            code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
            kept_tasks = tasks_df[~tasks_df["answer_code"].isin(dropped)].reset_index(drop=True)
            sub = persona_by_id.loc[kept_tasks["ID"]].reset_index()
            sub = sub[["CASEID", "respondent", "c_alphan", "country", *MAGISTRO2025_PERSONA_COLS]].copy()
            codes = list(kept_tasks["profile_code"])
            sub["v"] = v_name
            sub["qid"] = [f"magistro2025:{v_name}:{c}" for c in codes]
            sub["label"] = [f"{v_name} ({c})" for c in codes]
            sub["question"] = [
                _combine_context(a_row["context_source"], str(ctx), stem_text, ctx_sep)
                for ctx in kept_tasks["context"]
            ]
            sub["type"] = q_type
            sub["reversed"] = False
            sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
            sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
            sub["option_descriptions"] = [None for _ in range(len(sub))]
            sub["answer_code"] = [int(a) for a in kept_tasks["answer_code"]]
            sub["answer_text"] = [code_to_text[int(a)] for a in kept_tasks["answer_code"]]
            frames.append(sub.reset_index(drop=True))
        elif v_name in policy_specs:
            item_text, has_ph = policy_specs[v_name]
            kept_codes, kept_texts, dropped = apply_option_edits(AGREE_OPTIONS, drop_set, opt_overrides, v_name)
            code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
            valid_mask = raw_df[v_name].notna()
            sub_raw = raw_df.loc[valid_mask, ["ID", "treat_offshoring", v_name]].copy()
            sub_raw["answer_code"] = sub_raw[v_name].astype(int)
            sub_raw = sub_raw[~sub_raw["answer_code"].isin(dropped)].reset_index(drop=True)
            sub = persona_by_id.loc[sub_raw["ID"].astype(int)].reset_index()
            sub = sub[["CASEID", "respondent", "c_alphan", "country", *MAGISTRO2025_PERSONA_COLS]].copy()
            arms = list(sub_raw["treat_offshoring"])
            questions = []
            for arm_name in arms:
                if stem_override is not None:
                    q_txt = stem_override
                else:
                    w = ARM_WORDING[str(arm_name)]
                    formatted = item_text.format(policy_regulate=w["policy_regulate"]) if has_ph else item_text
                    q_txt = POLICY_STEM_TEMPLATE.format(
                        policy_challenge=w["policy_challenge"],
                        policy_text=formatted,
                    )
                questions.append(_combine_context(a_row["context_source"], "", q_txt, ctx_sep))
            sub["v"] = v_name
            sub["qid"] = [f"magistro2025:{v_name}:{str(a).lower()}" for a in arms]
            sub["label"] = [f"{v_name} ({a})" for a in arms]
            sub["question"] = questions
            sub["type"] = q_type
            sub["reversed"] = False
            sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
            sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
            sub["option_descriptions"] = [None for _ in range(len(sub))]
            sub["answer_code"] = [int(a) for a in sub_raw["answer_code"]]
            sub["answer_text"] = [code_to_text[int(a)] for a in sub_raw["answer_code"]]
            frames.append(sub.reset_index(drop=True))
        else:
            raise KeyError(f"{v_name}: export supports {sorted([*conjoint_map, *policy_specs])} only")

    return pd.concat(frames, ignore_index=True)


def build_parquet(raw_dir: Path | str, out_dir: Path | str, *, verify_raw: bool = True) -> Path:
    """Build, validate, and atomically write the standardized Parquet table for `magistro2025`."""
    df = build_dataframe(raw_dir, verify_raw=verify_raw)
    return write_validated_parquet(df, DATASET_KEY, out_dir)

