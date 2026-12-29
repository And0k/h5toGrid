"""Regression tests for workbook time handling and GUI export bounds."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from tcm_gui import make_xsls_calculator as xls
from tcm_gui import tcm_power_query, tcm_schema
from tcm_gui.app.run import _edited_time_bounds

_CSV_PREFIX = (
    "Inkl P05 Firmware 2560_V1.2b\n",
    "comment line\n",
    "Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,P_counts,Temp,TempP,Battery\n",
)


def _write_csv(path: Path, moments: tuple[datetime, ...]) -> Path:
    """Write a minimal 16-column TCM text file with three firmware header rows."""
    lines = list(_CSV_PREFIX)
    for index, moment in enumerate(moments):
        values = (
            moment.year,
            moment.month,
            moment.day,
            moment.hour,
            moment.minute,
            moment.second,
            11 + index,
            12,
            13,
            14,
            15,
            16,
            17,
            18.0,
            19.0,
            20.0,
        )
        lines.append(",".join(str(value) for value in values) + "\n")
    path.write_text("".join(lines), encoding="cp1251")
    return path


def _row_datetime(row: list[Any]) -> datetime:
    return datetime(*(int(value) for value in row[:6]))


@pytest.mark.parametrize(
    ("time_start", "time_end", "expected"),
    [
        (None, None, ("17:09:59", "17:10:00", "17:10:30", "17:11:00")),
        ("2026-06-25T17:10:00", "2026-06-25T17:11:00", ("17:10:00", "17:10:30")),
        ("2026-06-25T17:10:00", None, ("17:10:00", "17:10:30", "17:11:00")),
        (None, "2026-06-25T17:11:00", ("17:09:59", "17:10:00", "17:10:30")),
    ],
    ids=("all-rows", "start-inclusive-end-exclusive", "start-only", "end-only"),
)
def test_load_tcm_csv_rows_filters_by_time_window(
    tmp_path: Path, time_start: str | None, time_end: str | None, expected: tuple[str, ...]
) -> None:
    """Embedded rows honor the same sorted time window as Power Query."""
    moments = (
        datetime(2026, 6, 25, 17, 9, 59),
        datetime(2026, 6, 25, 17, 10, 0),
        datetime(2026, 6, 25, 17, 10, 30),
        datetime(2026, 6, 25, 17, 11, 0),
    )
    path = _write_csv(tmp_path / "time_range.TXT", moments)

    rows = xls.load_tcm_csv_rows(path, time_start=time_start, time_end=time_end)

    actual = tuple(_row_datetime(row).strftime("%H:%M:%S") for row in rows)
    assert actual == expected, f"time window {time_start!r}..{time_end!r}: {actual=!r}"


def test_power_query_adds_datetime_and_uses_sorted_skip_firstn(tmp_path: Path) -> None:
    """Power Query computes DateTime and filters sorted rows without a full scan."""
    path = _write_csv(tmp_path / "time_range.TXT", (datetime(2026, 6, 25, 17, 10, 0),))

    query = tcm_power_query.build_tcm_m_query(
        path,
        time_start="2026-06-25T17:10:00",
        time_end="2026-06-25T17:11:00",
    )

    assert query.count("Table.TransformColumnTypes") == 1, "types must be converted in a single pass"
    assert '#"Changed Type" = Table.TransformColumnTypes(#"Renamed Columns"' in query
    assert '{"Year", Int64.Type}' in query, "typing must use the renamed headers"
    assert '{"Column1", Int64.Type}' not in query, "typing must not reference raw ColumnN names"
    assert '}, "en-US")' in query, "numeric parsing must use the file's decimal culture"
    assert '#"Without Errors" = Table.RemoveRowsWithErrors(#"Changed Type")' in query, (
        "bad numeric rows must be dropped before DateTime is built"
    )
    assert '#"Added DateTime" = Table.AddColumn' in query, "DateTime must be computed in Power Query"
    assert 'Table.RemoveRowsWithErrors(\n        #"Added DateTime", {"DateTime"}\n    )' in query, (
        "invalid date/time rows must be dropped"
    )
    assert (
        '#"After Time Start" = Table.Skip(#"Valid DateTime", '
        "each [DateTime] < #datetime(2026, 6, 25, 17, 10, 0))"
    ) in query, "time_start must skip rows before the inclusive boundary"
    assert (
        '#"Before Time End" = Table.FirstN(#"After Time Start", '
        "each [DateTime] < #datetime(2026, 6, 25, 17, 11, 0))"
    ) in query, "time_end must stop at the exclusive boundary"
    assert query.rstrip().endswith('#"Before Time End"'), "filtered table must remain the final step"


def test_power_query_keeps_row_bounds_before_dropping_errors(tmp_path: Path) -> None:
    """Row bounds address the original measurement sequence, then bad rows are removed."""
    path = _write_csv(tmp_path / "row_bounds.TXT", (datetime(2026, 6, 25, 17, 10, 0),))

    query = tcm_power_query.build_tcm_m_query(path, row_start=2, row_end=4)

    assert '#"Skipped Measurement Rows" = Table.Skip(#"Changed Type", 1)' in query
    assert '#"Selected Measurement Rows" = Table.FirstN(#"Skipped Measurement Rows", 3)' in query
    assert '#"Without Errors" = Table.RemoveRowsWithErrors(#"Selected Measurement Rows")' in query, (
        "error removal must follow row slicing to preserve row indices"
    )


def test_power_query_preview_returns_one_valid_row(tmp_path: Path) -> None:
    """Preview ignores user bounds and initializes formulas only after error guards."""
    path = _write_csv(tmp_path / "preview.TXT", (datetime(2026, 6, 25, 17, 10, 0),))

    query = tcm_power_query.build_tcm_m_query(
        path,
        row_start=10,
        row_end=20,
        time_start="2026-06-25T17:10:00",
        time_end="2026-06-25T17:11:00",
        preview=True,
    )

    assert '#"Preview Row" = Table.FirstN(#"Valid DateTime", 1)' in query
    assert "Skipped Measurement Rows" not in query, "preview must ignore row bounds"
    assert "After Time Start" not in query, "preview must ignore time bounds"
    assert query.rstrip().endswith('#"Preview Row"'), "preview must remain the final step"


def test_datetime_is_loaded_not_an_excel_formula() -> None:
    """Excel must not duplicate the DateTime calculation."""
    assert xls.LOADED_HEADERS[-1] == "DateTime", "DateTime must be the 17th loaded column"
    assert "DateTime" not in xls.CALC_HEADERS, "DateTime must not be a calculated Excel column"
    assert "DateTime" not in xls.table_formulas(), "DateTime must have no Excel formula"


def test_schema_layout_matches_workbook_contract() -> None:
    """The shared schema keeps Power Query and Excel column counts aligned."""
    assert len(tcm_schema.RAW_HEADERS) == 16, "default variant must stay the full 16 columns"
    assert len(tcm_schema.LOADED_HEADERS) == 17, "raw plus DateTime must stay 17 loaded columns"
    assert len(tcm_schema.CALC_HEADERS) == 22, "full variant: 14 intermediates + 8 outputs"
    assert len(tcm_schema.TABLE_HEADERS) == 39, "full tblTCM must stay 39 columns"
    # Absent pressure columns are not drawn: basic drops P_counts/TempP and
    # Pressure; the 15-column variant drops only TempP (t falls back to Temp).
    assert len(tcm_schema.SCHEMA_BASIC.table) == 36, "basic tblTCM: 14 raw + DateTime + 21 calc"
    assert "Pressure" not in tcm_schema.SCHEMA_BASIC.table
    assert len(tcm_schema.SCHEMA_PRESSURE.table) == 38, "15-col tblTCM: 15 raw + DateTime + 22 calc"
    assert tcm_schema.SCHEMA_PRESSURE.pt_t_header == "Temp"
    assert tcm_schema.SCHEMA_FULL.pt_t_header == "TempP"
    assert all("PT_u" not in schema.calc and "PT_t" not in schema.calc for schema in tcm_schema.ALL_SCHEMAS)


@pytest.mark.parametrize(
    ("saved_cfg", "edited_patch", "expected"),
    [
        (
            {"time_ranges": ["2026-06-25T17:08:50", "2026-06-25T17:28:50"]},
            {},
            ("2026-06-25T17:08:50", "2026-06-25T17:28:50"),
        ),
        (
            {"time_ranges": ["2026-06-25T17:08:50", "2026-06-25T17:28:50"]},
            {"raw": {"time_ranges": ["2026-06-25T17:10:00", "2026-06-25T17:11:00"]}},
            ("2026-06-25T17:10:00", "2026-06-25T17:11:00"),
        ),
        ({}, {}, (None, None)),
    ],
    ids=("saved-fallback", "unsaved-edit-wins", "missing"),
)
def test_edited_time_bounds_prefers_unsaved_sheet_values(
    saved_cfg: dict[str, Any], edited_patch: dict[str, Any], expected: tuple[Any, Any]
) -> None:
    """GUI export uses the live tksheet window, not only the persisted config."""
    assert _edited_time_bounds(saved_cfg, edited_patch) == expected, (
        f"saved={saved_cfg!r}, edited={edited_patch!r}"
    )


def test_normalize_coefficients_treats_none_optional_leaves_as_unset() -> None:
    """Regression: GUI-materialized defaults carry P_t=None; export must not crash.

    ``P_t=None`` is the documented unset state (all-zero polynomial); the same
    ``None``-as-absent rule covers Rz (identity) and azimuth_shift_deg (180).
    """
    out = xls.normalize_coefficients({**xls.COEFFICIENTS, "P_t": None, "Rz": None, "azimuth_shift_deg": None})

    assert out["P_t"] == ((0.0, 0.0, 0.0),) * 3, "unset P_t must normalize to the zero matrix"
    assert out["Rz"] == ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    assert out["azimuth_shift_deg"] == 180.0
    # A real P_t matrix is preserved untouched.
    kept = xls.normalize_coefficients({**xls.COEFFICIENTS, "P_t": [[1, 2, 3], [4, 5, 6], [7, 8, 9]]})
    assert kept["P_t"] == ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (7.0, 8.0, 9.0))


def _write_variant_csv(path: Path, header: str, row: str) -> Path:
    """Write a minimal firmware file with the given header/row width."""
    path.write_text(f"Firmware line\ncomment line\n{header}\n{row}\n", encoding="cp1251")
    return path


@pytest.mark.parametrize(
    ("header", "row", "expected"),
    [
        (
            "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz,Battery,Temp",
            "2022,11,3,7,52,32,-4560,-4528,-15344,237,151,394,2.46,25.00",
            tcm_schema.SCHEMA_BASIC,
        ),
        (
            "Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,T,Bat",
            "2024,3,15,10,30,0,8000,12000,-6500,-300,-500,35,0,22.5,9.8",
            tcm_schema.SCHEMA_PRESSURE,
        ),
    ],
    ids=("basic-14col", "pressure-15col-no-TempP"),
)
def test_schema_for_csv_detects_variant(
    tmp_path: Path, header: str, row: str, expected: tcm_schema.WorkbookSchema
) -> None:
    """Schema detection follows the file's own columns, incl. Battery/Temp order."""
    path = _write_variant_csv(tmp_path / "variant.TXT", header, row)

    assert tcm_schema.schema_for_csv(path) is expected


def test_basic_workbook_draws_no_absent_pressure_columns(tmp_path: Path) -> None:
    """Incl coefficients (P_t=None) yield a basic workbook: no Pressure, no P_T block."""
    coefs = {**xls.COEFFICIENTS, "P_t": None}
    out = tmp_path / "basic.xlsx"

    xls.build_workbook(coefficients=coefs).save(out)
    xls.validate(out)

    from openpyxl import load_workbook

    check = load_workbook(out)
    try:
        headers = tuple(col.name for col in check["Data"].tables["tblTCM"].tableColumns)
        assert headers == tcm_schema.SCHEMA_BASIC.table, "basic workbook must use the 14-column schema"
        assert "Pressure" not in xls.table_formulas(tcm_schema.SCHEMA_BASIC)
        assert check["Coefficients"]["B21"].value is None, "no P_T block without pressure columns"
        assert check["Coefficients"]["A24"].value is None
    finally:
        check.close()


def test_power_query_basic_variant_uses_file_columns(tmp_path: Path) -> None:
    """14-column files map positionally to Battery/Temp — no phantom P_counts."""
    path = _write_variant_csv(
        tmp_path / "basic.TXT",
        "yyyy,mm,dd,HH,MM,SS,Ax,Ay,Az,Mx,My,Mz,Battery,Temp",
        "2022,11,3,7,52,32,-4560,-4528,-15344,237,151,394,2.46,25.00",
    )

    query = tcm_power_query.build_tcm_m_query(path)

    assert "Columns=14" in query
    assert '{"Column13", "Battery"}' in query
    assert '{"Column14", "Temp"}' in query
    assert "P_counts" not in query and "TempP" not in query
