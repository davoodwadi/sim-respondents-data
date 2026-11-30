# Output Parquet schema specification

Every standardized table emitted by `choice-data build` is stored in Apache Parquet format at `<out_dir>/<dataset_key>_long.parquet` using a uniform one-row-per-respondent-task layout. This representation separates verbatim experimental stimuli, canonical respondent covariates, and respondent answers so that downstream workflows can inspect, audit, and consume all nine public choice datasets through a single schema without coupling to any specific neural architecture or software framework.

## Required core columns

Every exported Parquet table contains thirteen mandatory columns validated by `validate_choice_table` in `src/choice_data/schema.py`. All twelve scalar and list columns other than `option_descriptions` are strictly non-null on every row.

| Column | Arrow and Pandas type | Description and invariants |
|---|---|---|
| `CASEID` | string | Globally unique respondent identifier prefixed by dataset key (e.g., `wu2025_101`), never an upstream panel email or IP address. |
| `qid` | string | Deterministic task identifier combining dataset key, item name, and stimulus profile or arm code (e.g., `covid:vax_choice:p014_p209`) so identical on-screen tasks share one identifier. |
| `v` | string | Survey item or conjoint task family name matching `QuestionID` in `question_audit.csv` (e.g., `plan_choice`, `delivery_choice_v0`, `vax_choice`). |
| `label` | string | Human-readable task label pairing `v` with the stimulus design or experimental arm code. |
| `type` | string | Task primitive taking strictly `"choice"` (discrete alternative selection) or `"score"` (ordered rating scale). |
| `question` | string | Verbatim context block (when configured by `context_source` and `context_sep` in `question_audit.csv`) followed by the verbatim question stem shown to respondents. |
| `option_texts` | list of string | Ordered alternative labels as shown to respondents, containing at least two non-empty entries. |
| `option_descriptions` | list of nullable string, or null | Optional per-alternative attribute descriptions aligned positionally with `option_texts` (e.g., conjoint profile attributes or nutrition badges, with `None` for opt-out alternatives like `"They're the same"`), or `None` for single-stem items without profile cards. |
| `option_codes` | list of int | Unique integer response codes aligned positionally with `option_texts`. |
| `answer_code` | int | Observed integer response code for the respondent on this row, guaranteed to belong to `option_codes`. |
| `answer_text` | string | Observed alternative text matching `answer_code` inside `option_texts`. |
| `country` | string | Canonical respondent country (`"United States"` or `"Canada"`). |
| `c_alphan` | string | Country identifier column retained for compatibility with existing multi-study training loaders. |

## Optional columns and respondent covariates

Datasets may also carry an experimental `arm` column (e.g., randomized front-of-package label conditions in `grummon2025`), a boolean `reversed` indicator recording whether the original survey scale ran in descending order, or an upstream non-PII respondent index column (`CaseID`, `ResponseId`, `respondent`, `participantid`, or `Response.ID`). Every harmonized respondent background attribute declared in `src/choice_data/persona_spec.yaml` appears as a nullable string column whose non-missing entries are restricted to the canonical level set for that attribute. Missing demographic answers are stored as `NaN` so downstream adapters omit missing attributes from respondent context strings rather than inventing an `"Other"` level.

## Structural invariants and privacy guardrails

At write time and during `choice-data verify-out`, `validate_choice_table` enforces five strict invariants across every row. First, every required column must be present and every non-nullable column must contain zero missing values. Second, `type` must belong to `{"choice", "score"}`. Third, `option_texts` and `option_codes` must have equal length of at least two, `option_codes` must contain no duplicates, `answer_code` must appear in `option_codes`, and non-null `option_descriptions` must match `len(option_texts)`. Fourth, every harmonized covariate column present in the table must contain only canonical levels from `persona_spec.yaml` (or canonically sorted semicolon-delimited combinations for multi-select attributes). Fifth, no column name may match the forbidden PII set (`ipaddress`, `ip_address`, `locationlatitude`, `locationlongitude`, `latitude`, `longitude`, `recipientemail`, `recipientfirstname`, `recipientlastname`, or `email`), ensuring upstream Qualtrics IP and geolocation fields (such as those dropped on read in `wu2025`) can never enter derived artifacts.

## Model-agnostic adapter contract

Downstream users can convert any standardized Parquet table into framework-agnostic Python dictionaries or JSONL records via `to_choice_records` and `to_json_records` in `src/choice_data/adapters.py`, or into single-question decision-model prompt views via `to_kev_prompt_view` using deterministic seeded choice-letter randomization (`A`, `B`, `C`, ...). The `add_one_hot` helper attaches a respondent-level one-hot target vector (`one_hot`) aligned with `option_codes` for conditional maximum likelihood choice training or evaluation.

```json
{
  "CASEID": "demo_1",
  "qid": "demo:plan_choice:p01_p02_o1",
  "year": "demo",
  "v": "plan_choice",
  "type": "choice",
  "question": "Which electricity plan do you prefer?",
  "option_texts": ["Choice 1", "Choice 2"],
  "option_descriptions": [
    "Monthly bill: $100; Percentage of renewables: 50%",
    "Monthly bill: $110; Percentage of renewables: 100%"
  ],
  "personas": {"gender": "Female", "age": "25-34"},
  "attribute": "gender+age",
  "persona": "Gender=Female, Age=25-34",
  "n": 1,
  "human_dist": [0.0, 1.0]
}
```

