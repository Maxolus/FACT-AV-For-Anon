from pathlib import Path

import pandas as pd

INCOMPLETE_CORRECT_DNC_IDS = {
    "5edabe1c28a45e161cd15325",
    "5c8f9fa8dfbf30001697845d",
    "63f79194eb27c9dc523185bd",
    "5e9c8deb90dd470441c7f98e",
}

DATA_FILES = {
    "all_combined_prepared.xlsx": (
        2600,
        {"mIoU", "Trust1", "SCENARIO", "INTRODUCTION", "ProlificID", "HumanID"},
    ),
    "all_combined_prepared_removed_REI.xlsx": (
        2310,
        {"mIoU", "Trust1", "SCENARIO", "INTRODUCTION", "ProlificID", "HumanID"},
    ),
    "all_combined_prepared_with_demographics.xlsx": (
        2600,
        {"mIoU", "Trust1", "SCENARIO", "INTRODUCTION", "Age", "Gender", "ProlificID", "HumanID"},
    ),
    "all_combined_prepared_with_demographics_with_baseline.xlsx": (
        2730,
        {"mIoU", "Trust1", "SCENARIO", "INTRODUCTION", "Age", "Gender", "ProlificID", "HumanID"},
    ),
}


def test_data_files_exist_and_have_required_columns():
    data_dir = Path("data")
    missing_files = [name for name in DATA_FILES if not (data_dir / name).exists()]
    assert not missing_files, f"Missing data files: {missing_files}"

    for name, (expected_rows, required_columns) in DATA_FILES.items():
        df = pd.read_excel(data_dir / name)
        assert len(df) == expected_rows, f"{name}: expected {expected_rows} rows, got {len(df)}"
        missing_columns = required_columns - set(df.columns)
        assert not missing_columns, f"{name} missing columns: {sorted(missing_columns)}"
        assert df["ProlificID"].nunique() == 130, f"{name}: expected 130 sessions"
        assert df["HumanID"].nunique() == 118, f"{name}: expected 118 unique HumanIDs"
        assert not set(df["HumanID"].astype(str)) & INCOMPLETE_CORRECT_DNC_IDS, (
            f"{name}: contains correctDNC-excluded sessions"
        )
