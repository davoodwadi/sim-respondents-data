"""Standardized long-format Parquet builder for Flights (Goldfarb, Kriner et al. 2026) (`kriner2026`)."""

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
from choice_data.datasets.kriner2026.stimulus import (
    CHOICE_OPTIONS,
    CONJOINT_INTRO_TEXT,
    N_RESPONDENTS,
    SAF_DEFINITION_TEXT,
    build_survey_audit_artifacts,
    extract_choice_tasks_df,
    extract_respondent_df,
    format_flight_description,
    load_raw_df,
)
from choice_data.persona_loaders import get_persona_source_columns, load_raw_kriner2026_personas
from choice_data.persona_spec import standardize_dataframe

DATASET_KEY = "kriner2026"
DATASET_DIR = Path(__file__).resolve().parent
DEFAULT_AUDIT_CSV_PATH = DATASET_DIR / "question_audit.csv"
DEFAULT_OVERRIDES_PATH = DATASET_DIR / "question_overrides.json"

KRINER2026_PERSONA_COLS = [
    "state",
    "region",
    "gender",
    "age",
    "education",
    "religion",
    "political_ideology",
    "political_party",
    "income",
    "urban_rural",
    "voted_last_election",
    "race",
    "vote_choice_2024",
    "trump_approval",
]

STUDY_DB_TEXTS = {
    "saf_definition": SAF_DEFINITION_TEXT,
    "saf_conjoint_intro": CONJOINT_INTRO_TEXT,
}

FLIGHT_ATTRIBUTES = ["Airline", "Fuel type", "Included baggage", "Legroom", "Price", "Seat type"]


def _build_persona_df(raw_df: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    resp_raw = extract_respondent_df(raw_df)
    std = standardize_dataframe(load_raw_kriner2026_personas(raw_dir), dataset_key=DATASET_KEY)
    persona_cols = [c for c in std.columns if c not in ("CASEID", "country")]
    if persona_cols != KRINER2026_PERSONA_COLS:
        raise ValueError(f"kriner2026 persona column drift: {persona_cols} != {KRINER2026_PERSONA_COLS}")
    case_ids = "kriner2026_" + resp_raw["respondent"].astype(str)
    if set(case_ids) != set(std["CASEID"].astype(str)):
        raise ValueError("kriner2026: CASEID mismatch between raw_df and persona_loaders")
    std_by_case = std.set_index("CASEID")
    aligned = std_by_case.loc[case_ids.values].reset_index()
    aligned.insert(1, "respondent", resp_raw["respondent"].values)
    aligned.insert(2, "c_alphan", aligned["country"])
    out = aligned[["CASEID", "respondent", "c_alphan", "country", *KRINER2026_PERSONA_COLS]].reset_index(drop=True)
    if len(out) != N_RESPONDENTS or out["CASEID"].nunique() != N_RESPONDENTS:
        raise ValueError(f"Expected {N_RESPONDENTS} unique respondents in persona table, got {len(out)}")
    return out


def _flight_stimulus_ids(tasks_df: pd.DataFrame) -> list[str]:
    """Stable id per displayed pair: `<profile A>_<profile B>_<attribute order>` (same screen -> same id)."""
    levels: dict[str, set[str]] = {a: set() for a in FLIGHT_ATTRIBUTES}
    for r in tasks_df.itertuples(index=False):
        for flight in (r.flight1, r.flight2):
            for a, lvl in zip(r.attributes, flight, strict=True):
                levels[a].add(lvl)
    level_lists = [sorted(levels[a]) for a in FLIGHT_ATTRIBUTES]
    profile_id = {combo: f"p{i:03d}" for i, combo in enumerate(itertools.product(*level_lists), start=1)}
    order_id = {perm: f"o{i:03d}" for i, perm in enumerate(itertools.permutations(FLIGHT_ATTRIBUTES), start=1)}
    ids = []
    for r in tasks_df.itertuples(index=False):
        pos = {a: i for i, a in enumerate(r.attributes)}
        pa = profile_id[tuple(r.flight1[pos[a]] for a in FLIGHT_ATTRIBUTES)]
        pb = profile_id[tuple(r.flight2[pos[a]] for a in FLIGHT_ATTRIBUTES)]
        ids.append(f"{pa}_{pb}_{order_id[tuple(r.attributes)]}")
    return ids


def build_dataframe(
    raw_dir: Path | str,
    *,
    verify_raw: bool = True,
    audit_csv_path: Path = DEFAULT_AUDIT_CSV_PATH,
    overrides_path: Path = DEFAULT_OVERRIDES_PATH,
) -> pd.DataFrame:
    """Build the standardized long-format DataFrame for `kriner2026`."""
    raw_root = Path(raw_dir)
    raw_dta = resolve_raw_archive(DATASET_KEY, raw_root, verify_raw=verify_raw)
    if not audit_csv_path.exists():
        raise FileNotFoundError(f"Audit CSV not found: {audit_csv_path}")
    overrides = load_optional_overrides(overrides_path)

    raw_df, _, value_labels = load_raw_df(raw_dta=raw_dta)
    resp_raw = extract_respondent_df(raw_df)
    resp_persona = _build_persona_df(raw_df, raw_root)
    persona_by_resp = resp_persona.set_index("respondent")
    if not (resp_raw["respondent"].values == resp_persona["respondent"].values).all():
        raise ValueError("Respondent order differs between raw and persona tables")

    catalog_df, _, details = build_survey_audit_artifacts(raw_dta=raw_dta)
    catalog = catalog_df.set_index(catalog_df["catalog_idx"] + ":" + catalog_df["QuestionID"])

    audit_df = pd.read_csv(audit_csv_path, dtype=str, keep_default_na=False)
    inc_df = audit_df[audit_df["include"] == "True"].reset_index(drop=True)
    if len(inc_df) == 0:
        raise ValueError(f"No included questions found in {audit_csv_path}")

    persona_src_cols = get_persona_source_columns(DATASET_KEY)
    overlap = sorted(set(inc_df["QuestionID"]) & set(persona_src_cols))
    if overlap:
        raise ValueError(
            "kriner2026: refusing to export questions that overlap with locked persona columns: "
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

        if v_name == "flight_choice":
            if q_type != "choice":
                raise ValueError("flight_choice must be exported as kev_type 'choice'")
            tasks_df = extract_choice_tasks_df(raw_df)
            kept_codes, kept_texts, dropped = apply_option_edits(CHOICE_OPTIONS, drop_set, opt_overrides, v_name)
            if dropped:
                raise ValueError("flight_choice: dropping Flight 1 or Flight 2 is not supported")
            stim_ids = _flight_stimulus_ids(tasks_df)
            sub = persona_by_resp.loc[tasks_df["respondent"]].reset_index()
            sub = sub[["CASEID", "respondent", "c_alphan", "country", *KRINER2026_PERSONA_COLS]].copy()
            code_to_text = dict(zip(kept_codes, kept_texts, strict=True))
            sub["v"] = v_name
            sub["qid"] = [f"kriner2026:flight_choice:{s}" for s in stim_ids]
            sub["label"] = [f"flight_choice ({s})" for s in stim_ids]
            sub["question"] = full_q
            sub["type"] = q_type
            sub["option_codes"] = [list(kept_codes) for _ in range(len(sub))]
            sub["option_texts"] = [list(kept_texts) for _ in range(len(sub))]
            sub["option_descriptions"] = [
                [format_flight_description(r.attributes, r.flight1), format_flight_description(r.attributes, r.flight2)]
                for r in tasks_df.itertuples(index=False)
            ]
            sub["answer_code"] = [int(c) for c in tasks_df["choice_code"]]
            sub["answer_text"] = [code_to_text[int(c)] for c in tasks_df["choice_code"]]
            frames.append(sub.reset_index(drop=True))
            continue

        if v_name not in value_labels or v_name not in resp_raw.columns:
            raise KeyError(f"{v_name}: export supports the flight choice and single-variable labelled questions only")
        labels = value_labels[v_name]
        raw_pairs = [(c, labels[c]) for c in sorted(labels)]
        kept_codes, kept_texts, dropped = apply_option_edits(raw_pairs, drop_set, opt_overrides, v_name)
        code_to_text = dict(zip(kept_codes, kept_texts, strict=True))

        ans = pd.to_numeric(resp_raw[v_name], errors="raise")
        valid = ans.notna() & ~ans.isin(dropped)
        sub = resp_persona.loc[valid].reset_index(drop=True).copy()
        ans_codes = []
        for val in ans[valid]:
            ival = int(val)
            if float(ival) != float(val) or ival not in code_to_text:
                raise ValueError(f"{v_name}: unexpected answer value {val!r}")
            ans_codes.append(ival)
        sub["v"] = v_name
        sub["qid"] = f"kriner2026:{v_name}"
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
    """Build, validate, and atomically write the standardized Parquet table for `kriner2026`."""
    df = build_dataframe(raw_dir, verify_raw=verify_raw)
    return write_validated_parquet(df, DATASET_KEY, out_dir)

