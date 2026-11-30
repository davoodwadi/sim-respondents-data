"""End-to-end CLI tests using synthetic mock archives and synthetic Parquet tables (no real microdata)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from choice_data import cli
from choice_data.schema import compute_file_sha256


def _write_synthetic_manifest(tmp_path: Path, archive_bytes: bytes) -> tuple[Path, Path]:
    """Create a synthetic raw archive and matching single-dataset manifest under `tmp_path`."""
    raw_dir = tmp_path / "raw"
    archive_path = raw_dir / "wu2025" / "mock_archive.bin"
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.write_bytes(archive_bytes)

    manifest_path = tmp_path / "sources.yaml"
    manifest_payload = {
        "datasets": {
            "wu2025": {
                "paper_label": "Synthetic Electricity",
                "role": "exp1_train",
                "archive_url": "https://example.org/wu2025",
                "raw_filename": "mock_archive.bin",
                "raw_size_bytes": len(archive_bytes),
                "sha256": compute_file_sha256(archive_path),
                "expected_parquet_respondents": 2,
                "expected_parquet_rows": 2,
            }
        }
    }
    manifest_path.write_text(yaml.safe_dump(manifest_payload), encoding="utf-8")
    return raw_dir, manifest_path


def _synthetic_valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "CASEID": "wu2025_1",
                "qid": "wu2025:plan_choice:p01_p02_o1",
                "v": "plan_choice",
                "label": "plan_choice (p01_p02_o1)",
                "type": "choice",
                "question": "Which electricity plan do you prefer?",
                "option_texts": ["Choice 1", "Choice 2"],
                "option_descriptions": ["$100; 50% renewable", "$110; 100% renewable"],
                "option_codes": [1, 2],
                "answer_code": 2,
                "answer_text": "Choice 2",
                "country": "United States",
                "c_alphan": "United States",
                "gender": "Female",
                "age": "25-34",
            },
            {
                "CASEID": "wu2025_2",
                "qid": "wu2025:plan_choice:p01_p02_o1",
                "v": "plan_choice",
                "label": "plan_choice (p01_p02_o1)",
                "type": "choice",
                "question": "Which electricity plan do you prefer?",
                "option_texts": ["Choice 1", "Choice 2"],
                "option_descriptions": ["$100; 50% renewable", "$110; 100% renewable"],
                "option_codes": [1, 2],
                "answer_code": 1,
                "answer_text": "Choice 1",
                "country": "United States",
                "c_alphan": "United States",
                "gender": "Male",
                "age": "35-44",
            },
        ]
    )


def test_cli_list_prints_all_nine_datasets(capsys: pytest.CaptureFixture[str]) -> None:
    """`choice-data list` outputs all nine canonical dataset keys from `sources.yaml`."""
    cli.main(["list"])
    stdout = capsys.readouterr().out
    for key in ("wu2025", "berke2023", "kriner2026", "forsythe2023", "grummon2025", "covid", "kantorowicz2026", "magistro2025", "kreps2021"):
        assert key in stdout


def test_cli_verify_raw_succeeds_and_rejects_corrupted_archive(tmp_path: Path) -> None:
    """`choice-data verify-raw` passes on matching SHA-256 and fails loudly when bytes change."""
    raw_dir, manifest_path = _write_synthetic_manifest(tmp_path, b"synthetic-archive-payload")
    cli.main(["verify-raw", "--raw-dir", str(raw_dir), "--dataset", "wu2025", "--sources", str(manifest_path)])

    (raw_dir / "wu2025" / "mock_archive.bin").write_bytes(b"corrupted-archive-payload")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        cli.main(["verify-raw", "--raw-dir", str(raw_dir), "--dataset", "wu2025", "--sources", str(manifest_path)])


def test_cli_verify_out_accepts_valid_parquet_and_rejects_count_mismatch(tmp_path: Path) -> None:
    """`choice-data verify-out` checks schema, persona levels, and manifest row/respondent counts."""
    _, manifest_path = _write_synthetic_manifest(tmp_path, b"payload")
    out_dir = tmp_path / "processed"
    out_dir.mkdir()
    df = _synthetic_valid_df()
    parquet_path = out_dir / "wu2025_long.parquet"
    df.to_parquet(parquet_path, index=False)

    cli.main(["verify-out", "--out-dir", str(out_dir), "--dataset", "wu2025", "--sources", str(manifest_path)])

    df.iloc[:1].to_parquet(parquet_path, index=False)
    with pytest.raises(ValueError, match="expected 2 tasks, got 1"):
        cli.main(["verify-out", "--out-dir", str(out_dir), "--dataset", "wu2025", "--sources", str(manifest_path)])


def test_cli_build_dispatches_builder_and_rejects_unknown_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`choice-data build` invokes the dataset builder and fails loudly on unknown dataset keys."""
    raw_dir, manifest_path = _write_synthetic_manifest(tmp_path, b"payload")
    out_dir = tmp_path / "processed"

    def _fake_build(dataset_key: str, raw_root: Path, dest_dir: Path, *, verify_raw: bool = True) -> Path:
        assert dataset_key == "wu2025"
        assert verify_raw is True
        dest_dir.mkdir(parents=True, exist_ok=True)
        out_path = dest_dir / "wu2025_long.parquet"
        _synthetic_valid_df().to_parquet(out_path, index=False)
        return out_path

    monkeypatch.setattr(cli, "build_dataset_parquet", _fake_build)
    cli.main(
        [
            "build",
            "--raw-dir",
            str(raw_dir),
            "--out-dir",
            str(out_dir),
            "--dataset",
            "wu2025",
            "--sources",
            str(manifest_path),
        ]
    )
    assert (out_dir / "wu2025_long.parquet").is_file()

    with pytest.raises(KeyError, match="Unknown dataset key"):
        cli.main(
            [
                "build",
                "--raw-dir",
                str(raw_dir),
                "--out-dir",
                str(out_dir),
                "--dataset",
                "nonexistent_study",
                "--sources",
                str(manifest_path),
            ]
        )

