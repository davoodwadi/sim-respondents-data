"""Standardized long-format Parquet builder for Electricity (Wu et al. 2025) (`wu2025`)."""

from __future__ import annotations

import itertools
from pathlib import Path

import pandas as pd

from choice_data.datasets._common import (
    apply_option_edits,
    load_optional_overrides,
    resolve_context_text,
    resolve_raw_archive,
    write_validated_parquet,
)
from choice_data.datasets.wu2025.stimulus import (
    ATTR_LOCAL,
    ATTR_MONEY,
    ATTR_PERCENT,
    CONJOINT_INTRO_TEXT,
    CONJOINT_OPTIONS,
    CONJOINT_STEM,
    N_RESPONDENTS,
    Q,
    build_survey_audit_artifacts,
    extract_choice_tasks_df,
    extract_respondent_df,
    format_plan_description,
    load_raw_df,
)
from choice_data.persona_loaders import get_persona_source_columns, load_raw_wu2025_personas
from choice_data.persona_spec import standardize_dataframe

DATASET_KEY = "wu2025"
DATASET_DIR = Path(__file__).resolve().parent
DEFAULT_AUDIT_CSV_PATH = DATASET_DIR / "question_audit.csv"
DEFAULT_OVERRIDES_PATH = DATASET_DIR / "question_overrides.json"

WU2025_PERSONA_COLS = [
    "state",
    "gender",
    "age",
    "race",
    "hispanic",
    "education",
    "family_income",
    "political_party",
    "political_ideology",
    "marital_status",
    "employment_status",
    "residence_type",
    "sexual_orientation",
    "political_label",
    "owns_home",
    "rents_home",
    "military_service",
    "electric_heating",
    "political_interest",
    "electricity_included_in_rent",
    "knows_electricity_bill",
    "uses_investor_owned_utility",
    "uses_community_choice_aggregation",
    "knows_community_choice_aggregation",
]
STUDY_DB_TEXTS = {"conjoint_intro": CONJOINT_INTRO_TEXT}
PLAN_ATTRIBUTES = [ATTR_MONEY, ATTR_PERCENT, ATTR_LOCAL]


def _build_persona_df(raw_df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    resp = extract_respondent_df(raw_df)
    std = standardize_dataframe(load_raw_wu2025_personas(raw_dir), dataset_key=DATASET_KEY)
    persona_cols = [c for c in std.columns if c not in ("CASEID", "country")]
    if persona_cols != WU2025_PERSONA_COLS:
        raise ValueError(f"wu2025 persona column drift: {persona_cols} != {WU2025_PERSONA_COLS}")
    case_ids = "wu2025_" + resp["CaseID"].astype(int).astype(str)
    if set(case_ids) != set(std["CASEID"].astype(str)):
        raise ValueError("wu2025: CASEID mismatch between raw_df and persona_loaders")
    std_by_case = std.set_index("CASEID")
    aligned = std_by_case.loc[case_ids.values].reset_index()
    aligned.insert(1, "CaseID", resp["CaseID"].values)
    aligned.insert(2, "c_alphan", aligned["country"])
    out = aligned[["CASEID", "CaseID", "c_alphan", "country", *WU2025_PERSONA_COLS]].reset_index(drop=True)
    if len(out) != N_RESPONDENTS or out["CASEID"].nunique() != N_RESPONDENTS:
        raise ValueError(f"Expected {N_RESPONDENTS} unique respondents in persona table, got {len(out)}")
    return out


def _plan_stimulus_ids(tasks_df: pd.DataFrame) -> list[str]:
    """Stable id per displayed pair: `<plan 1>_<plan 2>_<attribute order>` (same screen -> same id)."""
    levels: dict[str, set[str]] = {a: set() for a in PLAN_ATTRIBUTES}
    for r in tasks_df.itertuples(index=False):
        for plan in (r.plan1, r.plan2):
            for a, lvl in zip(r.attributes, plan, strict=True):
                levels[a].add(lvl)
    profile_id = {
        combo: f"p{i:02d}"
        for i, combo in enumerate(itertools.product(*[sorted(levels[a]) for a in PLAN_ATTRIBUTES]), start=1)
    }
    order_id = {perm: f"o{i}" for i, perm in enumerate(itertools.permutations(PLAN_ATTRIBUTES), start=1)}
    ids = []
    for r in tasks_df.itertuples(index=False):
        pos = {a: i for i, a in enumerate(r.attributes)}
        p1 = profile_id[tuple(r.plan1[pos[a]] for a in PLAN_ATTRIBUTES)]
        p2 = profile_id[tuple(r.plan2[pos[a]] for a in PLAN_ATTRIBUTES)]
        ids.append(f"{p1}_{p2}_{order_id[tuple(r.attributes)]}")
    return ids


def build_dataframe(
    raw_dir: Path | str,
    *,
    verify_raw: bool = True,
    audit_csv_path: Path = DEFAULT_AUDIT_CSV_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
) -> pd.DataFrame:
    """Build the standardized long-format DataFrame for `wu2025`."""
    raw_root = Path(raw_dir)
    raw_zip = resolve_raw_archive(DATASET_KEY, raw_root, verify_raw=verify_raw)
    if not audit_csv_path.exists():
        raise FileNotFoundError(f"Audit CSV not found: {audit_csv_path}")
    overrides = load_optional_overrides(overrides_path)

    raw_df = load_raw_df(raw_zip=raw_zip)
    resp_raw = extract_respondent_df(raw_df)
    resp_persona = _build_persona_df(raw_df, raw_root)
    persona_by_case = resp_persona.set_index("CaseID")
    if not (resp_raw["CaseID"].values == resp_persona["CaseID"].values).all():
        raise ValueError("Respondent order differs between raw and persona tables")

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
            "wu2025: refusing to export questions that overlap with locked persona columns: "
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

        if v_name == "plan_choice":
            if q_type != "choice":
                raise ValueError("plan_choice must be exported as kev_type 'choice'")
            if stem_text != CONJOINT_STEM and "stem" not in ov:
                raise ValueError("plan_choice: catalog stem differs from CONJOINT_STEM")
            pairs = [(i + 1, t) for i, t in enumerate(CONJOINT_OPTIONS)]
            kept_codes, kept_texts, dropped = apply_option_edits(pairs, drop_set, opt_overrides, v_name)
            if dropped:
                raise ValueError("plan_choice: dropping Choice 1 or Choice 2 is not supported")
            tasks_df = extract_choice_tasks_df(raw_df)
            stim_ids = _plan_stimulus_ids(tasks_df)
            sub = persona_by_case.loc[tasks_df["CaseID"]].reset_index()
            sub = sub[["CASEID", "CaseID", "c_alphan", "country", *WU2025_PERSONA_COLS]].copy()
            code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
            sub["v"] = v_name
            sub["qid"] = [f"wu2025:plan_choice:{s}" for s in stim_ids]
            sub["label"] = [f"plan_choice ({s})" for s in stim_ids]
            sub["question"] = full_q
            sub["type"] = q_type
            sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
            sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
            sub["option_descriptions"] = [
                [format_plan_description(r.attributes, r.plan1), format_plan_description(r.attributes, r.plan2)]
                for r in tasks_df.itertuples(index=False)
            ]
            sub["answer_code"] = [int(c) for c in tasks_df["choice_code"]]
            sub["answer_text"] = [code_to_text[int(c)] for c in tasks_df["choice_code"]]
            frames.append(sub.reset_index(drop=True))
            continue

        if v_name not in Q or "options" not in Q[v_name] or Q[v_name]["family"].startswith("0_"):
            raise KeyError(f"{v_name}: export supports plan_choice and the catalog's answer-option questions only")
        pairs = [(i + 1, t) for i, t in enumerate(Q[v_name]["options"])]
        kept_codes, kept_texts, dropped = apply_option_edits(pairs, drop_set, opt_overrides, v_name)
        label_to_code = {t: c for c, t in pairs}
        code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
        answers = resp_raw[v_name]
        unexpected = set(answers[answers != ""]) - set(label_to_code)
        if unexpected:
            raise ValueError(f"{v_name}: answers not in the option list: {unexpected}")
        codes = answers.map(lambda t: label_to_code[t] if t != "" else None)
        valid = codes.notna() & ~codes.isin(dropped)
        sub = resp_persona.loc[valid.values].reset_index(drop=True).copy()
        ans_codes = [int(c) for c in codes[valid]]
        sub["v"] = v_name
        sub["qid"] = f"wu2025:{v_name}"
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
    """Build, validate, and atomically write the standardized Parquet table for `wu2025`."""
    df = build_dataframe(raw_dir, verify_raw=verify_raw)
    return write_validated_parquet(df, DATASET_KEY, out_dir)

