"""Create an advanced TCM workbook based on an auto-expanding Excel Table.

Design:
    * Data starts with the source file's raw columns (14/15/16 by variant; see
      ``tcm_schema``) — absent pressure columns are never drawn.
    * One Excel Table spans the raw input and calculated columns. This is the key
      to automatic formula propagation: Excel Table formulas auto-fill only
      inside the same table, not into a separate table on another worksheet.
    * DateTime follows the raw columns; calculated intermediates are grouped
      and hidden initially; visible final outputs follow. Expand the outline
      on Data to inspect the intermediates.
    * Calculations is a selected-record inspector. Set the 1-based table row in
      Calculations!B2 to inspect intermediate calculations.
    * Final outputs are visible calculated columns in the SAME Data Table.
      They auto-expand with every new table row; no prefilled range is needed.
    * Results documents the output columns. A separate mirrored table cannot
      auto-resize with tblTCM in Excel 2016 without VBA or a refresh operation.
    * Summary uses structured references and follows the table as it expands.

No CSV is read by Python unless ``--csv`` is given; import or paste data in Excel.
No charts or macros.

Performance warning:
    Embedding all CSV rows into the workbook (``--csv`` without Power Query) is
    very slow and memory-hungry even for a few-megabyte source file: openpyxl
    must write every row and translate every calculated-cell formula.
    Use the default ``--csv`` behaviour (Power Query, loads on open) or
    ``--rows`` for a small sample.  The Power Query workbook stays small because
    the CSV is not stored in the XLSX.

Requirements: python -m pip install openpyxl; Power Query needs Excel + pywin32.

Examples:
    python tcm_gui.make_xsls_calculator.py
    python tcm_gui.make_xsls_calculator.py -o TCM_advanced.xlsx
    python -m tcm_gui.make_xsls_calculator -o TCM.xlsx --csv data.TXT --russian

"""

import argparse
import csv
import io
import locale
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.formula.translate import Translator
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.table import Table, TableFormula, TableStyleInfo
from utils import log_init

from tcm import config, config_migrate, to_omegaconf
from tcm_gui import tcm_power_query, tcm_schema

lf = log_init.LoggingStyleAdapter(__name__)

# Default coefficient source exported from the TCM calibration pipeline.
DEFAULT_COEFFICIENTS_PATH = (
    Path(__file__).resolve().parents[1] / "tcm" / "cfg" / "coef" / "yaml_export" / "incl_p01.yaml"
)


def normalize_coefficients(coefs: dict[str, Any], *, source: Any = "mapping") -> dict[str, Any]:
    """Normalize coefficients to the native TCM run-config names."""
    if not isinstance(coefs, dict):
        raise ValueError(f"Coefficient source {source} does not contain a mapping")
    # Accept the older workbook spellings as input, but always return TCM names.
    legacy = {
        "AG": "Ag",
        "AH": "Ah",
        "CG": "Cg",
        "CH": "Ch",
        "RZ": "Rz",
        "KVABS": "kVabs",
        "KVABS_THRESHOLD": "kVabs_switch_to_linear",
        "AZIMUTH_SHIFT_DEG": "azimuth_shift_deg",
        "PT": "P_t",
    }
    if "Ag" not in coefs and any(key in coefs for key in legacy):
        coefs = {legacy.get(key, key): value for key, value in coefs.items()}

    def _matrix(key: str) -> tuple[tuple[float, ...], ...]:
        return tuple(tuple(float(value) for value in row) for row in coefs[key])

    def _vector(key: str) -> tuple[float, ...]:
        values: list[float] = []
        for item in coefs[key]:
            if isinstance(item, (list, tuple)):
                values.extend(float(value) for value in item)
            else:
                values.append(float(item))
        return tuple(values)

    kvabs = _vector("kVabs")
    if len(kvabs) >= 6 and "kVabs_switch_to_linear" not in coefs:
        threshold = float(kvabs[-1])
        kvabs = kvabs[:5]
    elif "kVabs_switch_to_linear" in coefs:
        threshold_value = coefs["kVabs_switch_to_linear"]
        threshold = (
            float(threshold_value[0])
            if isinstance(threshold_value, (list, tuple))
            else float(threshold_value)
        )
    else:
        raise ValueError(f"Coefficient source {source} must provide kVabs switch threshold")

    # Optional leaves treat None (the schema default for P_t) as absent:
    # unset P_t is the all-zero polynomial, unset Rz/azimuth their defaults.
    azimuth = coefs.get("azimuth_shift_deg")
    if azimuth is None:
        azimuth = (180.0,)
    if isinstance(azimuth, (list, tuple)):
        azimuth = float(azimuth[0]) if azimuth else 180.0
    else:
        azimuth = float(azimuth)

    pt_key = next((key for key in ("P_t", "PT") if coefs.get(key) is not None), "P_t")
    return {
        "Ag": _matrix("Ag"),
        "Ah": _matrix("Ah"),
        "Cg": _vector("Cg"),
        "Ch": _vector("Ch"),
        "Rz": _matrix("Rz")
        if coefs.get("Rz") is not None
        else ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        "kVabs": kvabs,
        "kVabs_switch_to_linear": threshold,
        "azimuth_shift_deg": azimuth,
        "P_t": _matrix(pt_key)
        if coefs.get(pt_key) is not None
        else ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    }


def load_coefficients(path: Path | str | None = None) -> dict[str, Any]:
    """Load TCM calibration coefficients from a coefficient YAML file.

    The document is a run config or coefficient export: its unified
    ``coefficients`` section (nested matrices/lists plus ``kVabs`` and
    ``azimuth_shift_deg``) is flattened to the native coefficient names.  A
    legacy-wrapped document is migrated in memory first; a bare flat mapping
    is taken as-is.
    """
    import yaml

    source = Path(path) if path is not None else DEFAULT_COEFFICIENTS_PATH
    with source.open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream) or {}
    migrated = config_migrate.migrate_mapping(document) if isinstance(document, dict) else {}
    prepare = to_omegaconf.select_path(migrated, "coefficients")
    return normalize_coefficients(
        config.flatten_prepare(prepare) if prepare is not None else document, source=source
    )


COEFFICIENTS = load_coefficients()
Ag = COEFFICIENTS["Ag"]
Ah = COEFFICIENTS["Ah"]
Cg = COEFFICIENTS["Cg"]
Ch = COEFFICIENTS["Ch"]
Rz = COEFFICIENTS["Rz"]
kVabs = COEFFICIENTS["kVabs"]
kVabs_switch_to_linear = COEFFICIENTS["kVabs_switch_to_linear"]
azimuth_shift_deg = COEFFICIENTS["azimuth_shift_deg"]
P_t = COEFFICIENTS["P_t"]

# Keep local names readable while the canonical schema stays in one module.
# The defaults spell the full (16-column) variant; builders pass the resolved
# schema explicitly so a workbook only draws columns its source file has.
RAW_HEADERS = tcm_schema.RAW_HEADERS
LOADED_HEADERS = tcm_schema.LOADED_HEADERS
INTERMEDIATE_HEADERS = tcm_schema.INTERMEDIATE_HEADERS
OUTPUT_HEADERS = tcm_schema.OUTPUT_HEADERS
CALC_HEADERS = tcm_schema.CALC_HEADERS
TABLE_HEADERS = tcm_schema.TABLE_HEADERS
_DEFAULT_SCHEMA = tcm_schema.SCHEMA_FULL


def _column_letter(header: str, schema: tcm_schema.WorkbookSchema = _DEFAULT_SCHEMA) -> str:
    """Return the worksheet column letter for a table header."""
    return get_column_letter(schema.table.index(header) + 1)


def _row_ref(header: str, row: int = 3, schema: tcm_schema.WorkbookSchema = _DEFAULT_SCHEMA) -> str:
    """Return an A1 reference to *header* in *row* of the Data table."""
    return f"{_column_letter(header, schema)}{row}"


def _row_range(
    first: str, last: str, row: int = 3, schema: tcm_schema.WorkbookSchema = _DEFAULT_SCHEMA
) -> str:
    """Return an A1 range spanning two table headers in one row."""
    return f"{_row_ref(first, row, schema)}:{_row_ref(last, row, schema)}"


def resolve_schema(
    csv_path: Path | str | None = None,
    *,
    coefficients: dict[str, Any] | None = None,
    schema: tcm_schema.WorkbookSchema | None = None,
) -> tcm_schema.WorkbookSchema:
    """Pick the workbook variant: explicit > CSV columns > non-zero ``P_t`` > basic."""
    if schema is not None:
        return schema
    if csv_path is not None and (detected := tcm_schema.schema_for_csv(csv_path)) is not None:
        return detected
    pt = (coefficients or {}).get("P_t")
    if pt is not None and any(value for row in pt for value in row):
        return tcm_schema.SCHEMA_FULL
    return tcm_schema.SCHEMA_BASIC


def _decode_tcm_text(csv_path: Path) -> str:
    """Decode a TCM text file, trying the encodings used by the firmware exports."""
    raw = csv_path.read_bytes()
    for encoding in ("utf-8-sig", "cp1251", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("cp1251", errors="replace")


def _coerce_cell(text: str) -> Any:
    """Convert a numeric CSV cell to int/float while keeping text values intact."""
    text = text.strip()
    if not text:
        return ""
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def _parse_time_boundary(value: Any) -> datetime | None:
    """Parse a CLI/GUI time boundary into a naive or aware datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def load_tcm_csv_rows(
    csv_path: Path | str,
    *,
    skip_rows: int = 3,
    n_columns: int = len(RAW_HEADERS),
    row_start: int | None = None,
    row_end: int | None = None,
    time_start: Any = None,
    time_end: Any = None,
) -> list[list[Any]]:
    """Read TCM TXT/CSV measurement rows, skipping the firmware header block.

    ``row_start``/``row_end`` are 1-based indices into the measurement rows
    (after ``skip_rows``), inclusive. ``time_start``/``time_end`` filter the
    surviving rows by the six date/time columns; ``time_end`` is exclusive.
    ``None`` means "from the beginning" / "to the end".
    """
    source = Path(csv_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"CSV file not found: {source}")
    reader = csv.reader(io.StringIO(_decode_tcm_text(source)), delimiter=",", quotechar='"')
    all_rows: list[list[Any]] = []
    start_dt = _parse_time_boundary(time_start)
    end_dt = _parse_time_boundary(time_end)
    for index, row in enumerate(reader):
        if index < skip_rows or not any(cell.strip() for cell in row):
            continue
        values = [_coerce_cell(cell) for cell in row[:n_columns]]
        if len(values) < n_columns:
            values.extend([""] * (n_columns - len(values)))
        if start_dt is not None or end_dt is not None:
            try:
                row_dt = datetime(
                    int(float(values[0])),
                    int(float(values[1])),
                    int(float(values[2])),
                    int(float(values[3])),
                    int(float(values[4])),
                    int(float(values[5])),
                )
            except (TypeError, ValueError, OverflowError):
                row_dt = None
            if row_dt is not None:
                if start_dt is not None and row_dt < start_dt:
                    continue
                if end_dt is not None and row_dt >= end_dt:
                    continue
        all_rows.append(values)
    start = 0 if row_start is None else max(0, int(row_start) - 1)
    end = len(all_rows) if row_end is None else min(len(all_rows), int(row_end))
    if start > end:
        start, end = end, start
    lf.debug(
        "Loaded {} measurement rows from {}; selecting rows {}..{} ({} rows)",
        len(all_rows),
        source,
        start + 1,
        end,
        end - start,
    )
    return all_rows[start:end]


DARK = "17365D"
BLUE = "D9EAF7"
PALE = "EAF3F8"
YELLOW = "FFF2CC"
GREEN = "E2F0D9"
WHITE = "FFFFFF"
LINE = "B7C9D6"
SCI_FORMAT = "0.000000000000000E+00"
SOURCE_HEADER_COLOR = 0x5D3617
CALC_HEADER_COLOR = 0x3A6B1F
BORDER = Border(bottom=Side(style="thin", color=LINE))


def normalize_language(value: Any = None, **kwargs: Any) -> str:
    """Normalize a language selector to ``en`` or ``ru``."""
    candidates = [value]
    for key in ("language", "lang", "locale", "ui_language", "headers_language", "lang_code"):
        candidates.append(kwargs.get(key))
    for candidate in candidates:
        if candidate is None or isinstance(candidate, bool):
            continue
        text = str(candidate).strip().lower()
        if text in {"ru", "rus", "russian", "рус", "русский"}:
            return "ru"
        if text in {"en", "eng", "english"}:
            return "en"
    if kwargs.get("russian") or kwargs.get("ru"):
        return "ru"
    if kwargs.get("english") or kwargs.get("en"):
        return "en"
    return "en"


def default_language() -> str:
    """Resolve the CLI language from the system locale, defaulting to English."""
    try:
        code = (locale.getlocale()[0] or "").casefold()
    except Exception:
        return "en"
    return "ru" if code.startswith("ru") else "en"


def parse_args() -> argparse.Namespace:
    """Parse the output path and coefficient source."""
    parser = argparse.ArgumentParser(description="Create an advanced auto-expanding TCM XLSX template.")
    parser.add_argument("-o", "--output", type=Path, default=Path("TCM_calibrated_velocity_advanced_v5.xlsx"))
    parser.add_argument(
        "-c",
        "--coefficients",
        "--coeffs",
        "--coefficients-yaml",
        "--coef-yaml",
        "--yaml",
        dest="coefficients",
        type=Path,
        default=DEFAULT_COEFFICIENTS_PATH,
        help="YAML file containing TCM calibration coefficients.",
    )
    parser.add_argument("--coefficients-path", dest="coefficients", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--coeffs-path", dest="coefficients", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--yaml-path", dest="coefficients", type=Path, help=argparse.SUPPRESS)
    for flag in ("--language", "--lang", "--locale", "--ui-language", "--headers-language"):
        parser.add_argument(
            flag,
            dest="language",
            default=None,
            help="Worksheet language: en or ru (omit to follow the system locale).",
        )
    parser.add_argument("-l", dest="language", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--russian",
        "--ru",
        dest="language",
        action="store_const",
        const="ru",
        help="Use Russian headers and descriptions.",
    )
    parser.add_argument(
        "--english",
        "--en",
        dest="language",
        action="store_const",
        const="en",
        help="Use English headers and descriptions.",
    )
    parser.add_argument(
        "--csv-path",
        "--csv",
        "--data",
        dest="csv_path",
        type=Path,
        default=None,
        help=(
            "TCM TXT/CSV source. With Power Query (default) the workbook stays small and loads "
            "rows on open; use --embed to write all rows into the XLSX (very slow)."
        ),
    )
    parser.add_argument(
        "--rows",
        dest="rows",
        default=None,
        help="Optional 1-based measurement-row range in the CSV, e.g. '10:100' or '50:'.",
    )
    parser.add_argument(
        "--row-start",
        dest="row_start",
        type=int,
        default=None,
        help="First measurement row to load (1-based).",
    )
    parser.add_argument(
        "--row-end",
        dest="row_end",
        type=int,
        default=None,
        help="Last measurement row to load (1-based, inclusive).",
    )
    parser.add_argument(
        "--time-start",
        dest="time_start",
        default=None,
        help="First measurement timestamp to load (inclusive), ISO-8601.",
    )
    parser.add_argument(
        "--time-end",
        dest="time_end",
        default=None,
        help="Last measurement timestamp to load (exclusive), ISO-8601.",
    )
    parser.add_argument(
        "--power-query",
        "--pq",
        dest="power_query",
        action="store_true",
        help="Attach the CSV as a Power Query that refreshes on open (default when --csv is given).",
    )
    parser.add_argument(
        "--embed",
        "--no-power-query",
        dest="embed",
        action="store_true",
        help=(
            "Write all CSV rows into the XLSX instead of using Power Query. "
            "Warning: very slow even for a few-megabyte file."
        ),
    )
    return parser.parse_args()


def title(ws, text: str, end_col: int) -> None:
    """Add a dark merged title band."""
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=end_col)
    cell = ws.cell(1, 1, text)
    cell.fill = PatternFill("solid", fgColor=DARK)
    cell.font = Font(name="Aptos", size=12, bold=True, color=WHITE)
    cell.alignment = Alignment(vertical="center")
    ws.row_dimensions[1].height = 25


def section(ws, row: int, text: str, end_col: int = 4) -> None:
    """Add a compact section heading."""
    cell = ws.cell(row, 1, text)
    cell.fill = PatternFill("solid", fgColor=BLUE)
    cell.font = Font(name="Aptos", bold=True, color=DARK)


def header_row(ws, row: int, headers: tuple[str, ...] | list[str]) -> None:
    """Format column headers."""
    for col, text in enumerate(headers, 1):
        cell = ws.cell(row, col, text)
        cell.fill = PatternFill("solid", fgColor=DARK)
        cell.font = Font(name="Aptos", bold=True, color=WHITE)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
    ws.row_dimensions[row].height = 34


def write_matrix(ws, row: int, matrix: tuple[tuple[float, ...], ...], labels: tuple[str, ...]) -> None:
    """Write a matrix beginning in column B."""
    for i, values in enumerate(matrix):
        ws.cell(row + i, 1, labels[i])
        for j, value in enumerate(values, 2):
            cell = ws.cell(row + i, j, value)
            cell.number_format = SCI_FORMAT


def write_column_vector(ws, column: int, row: int, values: tuple[float, ...], label: str) -> None:
    """Write a vertical vector so Excel never needs TRANSPOSE or implicit intersection."""
    ws.cell(row - 1, column, label)
    for offset, value in enumerate(values):
        cell = ws.cell(row + offset, column, value)
        cell.number_format = SCI_FORMAT


def write_vector(ws, row: int, values: tuple[float, ...], label: str) -> None:
    """Write a row vector beginning in column B."""
    ws.cell(row, 1, label)
    for col, value in enumerate(values, 2):
        cell = ws.cell(row, col, value)
        cell.number_format = SCI_FORMAT


def build_coefficient_sheet(
    ws,
    coeffs: dict[str, Any] | None = None,
    *,
    language: Any = None,
    lang: Any = None,
    locale: Any = None,
    schema: tcm_schema.WorkbookSchema = _DEFAULT_SCHEMA,
    **kwargs: Any,
) -> None:
    """Create compact coefficient blocks and one-time derived matrices.

    The ``P_t`` block exists only in pressure variants; a basic workbook
    never draws it.
    """
    coeffs = coeffs or COEFFICIENTS
    lang_code = normalize_language(language, lang=lang, locale=locale, **kwargs)
    ru = lang_code == "ru"
    ag = coeffs["Ag"]
    ah = coeffs["Ah"]
    cg = coeffs["Cg"]
    ch = coeffs["Ch"]
    rz = coeffs["Rz"]
    kvabs = coeffs["kVabs"]
    threshold = coeffs["kVabs_switch_to_linear"]
    azimuth = coeffs["azimuth_shift_deg"]
    pt = coeffs["P_t"]

    title(ws, "КОЭФФИЦИЕНТЫ КАЛИБРОВКИ TCM" if ru else "TCM CALIBRATION COEFFICIENTS", 10)
    section(ws, 2, "Калибровка акселерометра — Ag / Cg" if ru else "Accelerometer calibration — Ag / Cg", 4)
    write_matrix(
        ws,
        3,
        ag,
        ("Строка Ag 1", "Строка Ag 2", "Строка Ag 3") if ru else ("Ag row 1", "Ag row 2", "Ag row 3"),
    )
    write_vector(ws, 6, cg, "Смещение Cg →" if ru else "Cg offset →")
    section(ws, 7, "Калибровка магнитометра — Ah / Ch" if ru else "Magnetometer calibration — Ah / Ch", 4)
    write_matrix(
        ws,
        8,
        ah,
        ("Строка Ah 1", "Строка Ah 2", "Строка Ah 3") if ru else ("Ah row 1", "Ah row 2", "Ah row 3"),
    )
    write_vector(ws, 11, ch, "Смещение Ch →" if ru else "Ch offset →")
    section(ws, 12, "Поворот координат — Rz" if ru else "Coordinate rotation — Rz", 4)
    write_matrix(
        ws,
        13,
        rz,
        ("Строка Rz 1", "Строка Rz 2", "Строка Rz 3") if ru else ("Rz row 1", "Rz row 2", "Rz row 3"),
    )
    ws["A16"], ws["B16"] = ("Сдвиг азимута (градусы)" if ru else "Azimuth shift (degrees)", azimuth)
    ws["B16"].number_format = "0.000000"
    section(
        ws, 17, "Калибровка абсолютной скорости — kVabs" if ru else "Absolute velocity calibration — kVabs", 6
    )
    write_vector(ws, 18, kvabs, "Коэффициенты kVabs" if ru else "kVabs coefficients")
    ws["A19"], ws["B19"] = (
        "Переход к линейной аппроксимации (градусы)" if ru else "Switch to linear approximation (degrees)",
        threshold,
    )
    ws["B19"].number_format = "0.000000"
    if schema.has_pressure:
        section(
            ws, 20, "Полином калибровки давления — P_T" if ru else "Pressure calibration polynomial — P_T", 4
        )
        write_matrix(
            ws,
            21,
            pt,
            ("P_T строка 1 (u⁰)", "P_T строка 2 (u¹)", "P_T строка 3 (u²)")
            if ru
            else ("P_T row 1 (u⁰)", "P_T row 2 (u¹)", "P_T row 3 (u²)"),
        )
        # Inputs are the raw P_counts / pt_t_header cells themselves; the
        # formulas reference them directly, so no selector cells exist.
        ws["A24"], ws["B24"] = "Polynomial", "Pressure = sum(P_T[i,j] * u^i * t^j)"
        ws.merge_cells("B24:F24")
        ws["A25"], ws["B25"] = (
            "Coefficient convention",
            "P_T[i,j] multiplies u**i * t**j (NumPy polynomial convention).",
        )
        ws.merge_cells("B25:F25")

    # INDEX(MMULT(...), row, col) produces scalar values without Ctrl+Shift+Enter.
    ws["G2"] = "Ag_eff = Rz × Ag" if not ru else "Ag_eff = Rz × Ag"
    ws["G7"] = "Ah_eff = Rz × Ah" if not ru else "Ah_eff = Rz × Ah"
    ws["J2"], ws["J7"] = ("Cg_eff", "Ch_eff") if not ru else ("Cg_eff", "Ch_eff")
    for address in ("G2", "G7", "J2", "J7"):
        ws[address].fill = PatternFill("solid", fgColor=BLUE)
        ws[address].font = Font(bold=True, color=DARK)
    for i in range(1, 4):
        for j in range(1, 4):
            ws.cell(2 + i, 6 + j, f"=INDEX(MMULT($B$13:$D$15,$B$3:$D$5),{i},{j})")
            ws.cell(7 + i, 6 + j, f"=INDEX(MMULT($B$13:$D$15,$B$8:$D$10),{i},{j})")
        # Cg/Ch are now horizontal; use scalar dot products instead of MMULT.
        ws.cell(2 + i, 10, f"=$G{2 + i}*$B$6+$H{2 + i}*$C$6+$I{2 + i}*$D$6")
        ws.cell(7 + i, 10, f"=$G{7 + i}*$B$11+$H{7 + i}*$C$11+$I{7 + i}*$D$11")
    for row in range(3, 24):
        for col in range(2, 11):
            ws.cell(row, col).number_format = SCI_FORMAT
    for col, width in {
        "A": 43,
        "B": 34,
        "C": 28,
        "D": 28,
        "E": 34,
        "F": 34,
        "G": 28,
        "H": 28,
        "I": 28,
        "J": 28,
    }.items():
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "B3"


def table_formulas(schema: tcm_schema.WorkbookSchema = _DEFAULT_SCHEMA) -> dict[str, str]:
    """Return relative A1 formulas for the Excel Table calculated columns.

    A1 references are derived from the schema so reordering output columns
    cannot leave stale worksheet letters behind. Excel adjusts row numbers
    when the Table auto-fills a newly appended record. ``Pressure`` exists
    only in pressure variants and reads the raw ``P_counts`` and
    ``TempP``/``Temp`` cells directly.
    """
    theta = "RADIANS(Coefficients!$B$19)"

    def cell(header: str) -> str:
        return _row_ref(header, schema=schema)

    def span(first: str, last: str) -> str:
        return _row_range(first, last, schema=schema)

    def series(angle: str) -> str:
        return (
            "Coefficients!$B$18+Coefficients!$C$18*COS(" + angle + ")"
            "+Coefficients!$D$18*SIN(" + angle + ")"
            "+Coefficients!$E$18*COS(2*" + angle + ")"
            "+Coefficients!$F$18*SIN(2*" + angle + ")"
        )

    def vtrig(angle: str) -> str:
        return "IFERROR(SQRT(MAX(0,SIN(" + angle + ")/(" + series(angle) + "))),0)"

    def sensor_formula(raw: tuple[str, str, str], eff_row: int, offset_row: int, invert: bool = False) -> str:
        terms = [
            f"Coefficients!${coef_col}${eff_row}*VALUE({cell(raw_col)})"
            for coef_col, raw_col in zip(("G", "H", "I"), raw)
        ]
        combined = "+".join(terms)
        if invert:
            combined = f"-({combined})"
        return (
            f'IF(OR({cell(raw[0])}="",{cell(raw[1])}="",{cell(raw[2])}=""),"",'
            f'IFERROR({combined}-Coefficients!$J${offset_row},""))'
        )

    v0 = vtrig(theta)
    vleft = vtrig(f"({theta}-0.01)")
    slope = f"(({v0})-({vleft}))/0.01"
    raw_row = f"${_column_letter(schema.raw[0], schema)}3:${_column_letter(schema.raw[-1], schema)}3"
    # QC checks, innermost first; the pressure-input check exists only when
    # the source actually carries pressure columns.
    pt_u, pt_t = (cell("P_counts"), cell(schema.pt_t_header)) if schema.has_pressure else ("", "")
    qc_checks = [
        (f"AND({cell('Bearing_y')}=0,{cell('Bearing_x')}=0)", '"UNDEFINED_DIRECTION"'),
        (f"{cell('GsumMinus1')}=0", '"ZERO_GRAVITY"'),
        *([(f'OR({pt_u}="",{pt_t}="")', '"INCOMPLETE_PRESSURE_INPUT"')] if schema.has_pressure else []),
        (f"COUNT({span('Gx', 'Hz')})<6", '"SENSOR_CALIBRATION_ERROR"'),
        (f'OR({cell("Mx")}="",{cell("My")}="",{cell("Mz")}="")', '"INCOMPLETE_MAGNETOMETER"'),
        (f'OR({cell("Ax")}="",{cell("Ay")}="",{cell("Az")}="")', '"INCOMPLETE_ACCELEROMETER"'),
        (f'{cell("DateTime")}=""', '"INCOMPLETE_TIME"'),
    ]
    qc_chain = '"OK"'
    for condition, label in reversed(qc_checks):
        qc_chain = f"IF({condition},{label},{qc_chain})"
    # QC_detail fragments, in display order.
    detail_fragments = (
        f'IF({cell("DateTime")}="","Time unavailable: check Year/Month/Day/Hour/Minute/Second; ","")&'
        f'IF(OR({cell("Ax")}="",{cell("Ay")}="",{cell("Az")}=""),"Missing accelerometer: "'
        f'&IF({cell("Ax")}="","Ax ","")&IF({cell("Ay")}="","Ay ","")&IF({cell("Az")}="","Az ","")&"; ","")&'
        f'IF(OR({cell("Mx")}="",{cell("My")}="",{cell("Mz")}=""),"Missing magnetometer: "'
        f'&IF({cell("Mx")}="","Mx ","")&IF({cell("My")}="","My ","")'
        f'&IF({cell("Mz")}="","Mz ","")&"; ","")&'
        f"IF(AND(COUNTA({span('Ax', 'Mz')})=6,COUNT({span('Gx', 'Hz')})<6),"
        '"Sensor transform failed: verify numeric input and Coefficients!G3:J10; ","")&'
    )
    if schema.has_pressure:
        detail_fragments += (
            f'IF(OR({pt_u}="",{pt_t}=""),'
            f'"P_T inputs unavailable: need P_counts and {schema.pt_t_header}; ","")&'
        )
    ok_conditions = [
        f'{cell("DateTime")}<>"",COUNT({span("Gx", "Hz")})=6',
        *(
            f'{pt_u}<>"",{pt_t}<>"",{cell("GsumMinus1")}<>0'
            if schema.has_pressure
            else f"{cell('GsumMinus1')}<>0",
        ),
    ]
    detail_fragments += (
        f'IF({cell("GsumMinus1")}=0,"Calibrated gravity magnitude is zero; ","")&'
        f'IF(AND({cell("Bearing_y")}=0,{cell("Bearing_x")}=0),"Bearing geometry is degenerate; ","")&'
        f"IF(AND({','.join(ok_conditions)},"
        f'NOT(AND({cell("Bearing_y")}=0,{cell("Bearing_x")}=0))),"OK","")'
    )
    pressure_formula = (
        f'IF(OR({pt_u}="",{pt_t}=""),"",IFERROR('
        f"Coefficients!$B$21+Coefficients!$C$21*VALUE({pt_t})+"
        f"Coefficients!$D$21*VALUE({pt_t})^2+Coefficients!$B$22*VALUE({pt_u})+"
        f"Coefficients!$C$22*VALUE({pt_u})*VALUE({pt_t})+"
        f'Coefficients!$B$23*VALUE({pt_u})^2,""))'
    )
    return {
        "Gx": sensor_formula(("Ax", "Ay", "Az"), 3, 3),
        "Gy": sensor_formula(("Ax", "Ay", "Az"), 4, 4),
        "Gz": sensor_formula(("Ax", "Ay", "Az"), 5, 5),
        "Hx": sensor_formula(("Mx", "My", "Mz"), 8, 8, invert=True),
        "Hy": sensor_formula(("Mx", "My", "Mz"), 9, 9, invert=True),
        "Hz": sensor_formula(("Mx", "My", "Mz"), 10, 10, invert=True),
        "G_norm": f'IF(COUNT({span("Gx", "Gz")})<3,"",SQRT({cell("Gx")}^2+{cell("Gy")}^2+{cell("Gz")}^2))',
        "GsumMinus1": f'IF({cell("G_norm")}="","",{cell("G_norm")}-1)',
        "incl_rad": f'IF({cell("G_norm")}="","",ATAN2({cell("Gz")},SQRT({cell("Gx")}^2+{cell("Gy")}^2)))',
        "inclination": f'IF({cell("incl_rad")}="","",DEGREES({cell("incl_rad")}))',
        "Bearing_y": f'IF(COUNT({span("Gx", "Hz")})<6,"",'
        f"({cell('Gx')}*{cell('Hy')}-{cell('Gy')}*{cell('Hx')})*{cell('G_norm')})",
        "Bearing_x": f'IF(COUNT({span("Gx", "Hz")})<6,"",'
        f"{cell('Hz')}*({cell('Gx')}^2+{cell('Gy')}^2)-"
        f"{cell('Gz')}*({cell('Gx')}*{cell('Hx')}+{cell('Gy')}*{cell('Hy')}))",
        "Vdir": f'IF(OR({cell("Bearing_y")}="",{cell("Bearing_x")}=""),"",'
        f"MOD(Coefficients!$B$16-DEGREES(ATAN2({cell('Bearing_x')},{cell('Bearing_y')})),360))",
        "Trig_S": f'IF({cell("incl_rad")}="","",{series(cell("incl_rad"))})',
        "Vtrig": f'IF({cell("incl_rad")}="","",{vtrig(cell("incl_rad"))})',
        "Linear_k": f"IFERROR(IF({slope}=0,10,MIN({slope},10)),10)",
        "Vabs": f'IF({cell("incl_rad")}="","",IF({cell("inclination")}<Coefficients!$B$19,'
        f"{cell('Vtrig')},{v0}+({cell('incl_rad')}-{theta})*{cell('Linear_k')}))",
        "v": f'IF(OR({cell("Vabs")}="",{cell("Vdir")}=""),"",{cell("Vabs")}*COS(RADIANS({cell("Vdir")})))',
        "u": f'IF(OR({cell("Vabs")}="",{cell("Vdir")}=""),"",{cell("Vabs")}*SIN(RADIANS({cell("Vdir")})))',
        **({"Pressure": pressure_formula} if schema.has_pressure else {}),
        "QC": f'IF(COUNTA({raw_row})=0,"",{qc_chain})',
        "QC_detail": f'IF(COUNTA({raw_row})=0,"",{detail_fragments})',
    }


def inspector_formula(table_column: str, schema: tcm_schema.WorkbookSchema = _DEFAULT_SCHEMA) -> str:
    """Return a selected-record lookup; the Table data start on worksheet row 3."""
    letter = _column_letter(table_column, schema)
    return f'=IFERROR(INDEX(Data!${letter}:${letter},$B$2+2),"")'


def build_workbook(
    coefficients: dict[str, Any] | None = None,
    *,
    coefficients_path: Path | str | None = None,
    coeffs: dict[str, Any] | None = None,
    coefficients_yaml: Path | str | None = None,
    coefficients_file: Path | str | None = None,
    yaml_path: Path | str | None = None,
    yaml_file: Path | str | None = None,
    coef_yaml: Path | str | None = None,
    coeff_yaml: Path | str | None = None,
    language: Any = None,
    lang: Any = None,
    locale: Any = None,
    ui_language: Any = None,
    headers_language: Any = None,
    lang_code: Any = None,
    csv_path: Path | str | None = None,
    data_path: Path | str | None = None,
    csv_file: Path | str | None = None,
    schema: tcm_schema.WorkbookSchema | None = None,
    row_start: int | None = None,
    row_end: int | None = None,
    rows: str | None = None,
    time_start: Any = None,
    time_end: Any = None,
    **kwargs: Any,
) -> Workbook:
    """Build the auto-expanding table-based workbook.

    The table schema follows the source columns (14/15/16 raw): a basic
    workbook has no ``P_counts``/``TempP``/``Pressure`` and no ``P_t``
    coefficient block. When *csv_path* is given, its measurement rows are
    embedded before the workbook is saved, so the data is present
    immediately when the file is opened.
    """
    if isinstance(coefficients, (str, Path)):
        coefficients_path = coefficients
        coefficients = None
    if coeffs is not None:
        coefficients = coeffs
    for candidate in (
        coefficients_yaml,
        coefficients_file,
        yaml_path,
        yaml_file,
        coef_yaml,
        coeff_yaml,
        kwargs.get("coefficients_path"),
        kwargs.get("yaml"),
    ):
        if candidate is not None:
            coefficients_path = candidate
    coefficients = coefficients if coefficients is not None else load_coefficients(coefficients_path)
    if coefficients is not None:
        coefficients = normalize_coefficients(coefficients)
    lang_code = normalize_language(
        language,
        lang=lang,
        locale=locale,
        ui_language=ui_language,
        headers_language=headers_language,
        lang_code=lang_code,
        **kwargs,
    )
    ru = lang_code == "ru"
    csv_source = next(
        (
            candidate
            for candidate in (csv_path, data_path, csv_file, kwargs.get("csv"))
            if candidate is not None
        ),
        None,
    )
    if rows and isinstance(rows, str) and ":" in rows:
        left, right = rows.split(":", 1)
        row_start = int(left) if left.strip() else row_start
        row_end = int(right) if right.strip() else row_end
    schema = resolve_schema(
        csv_source, coefficients=coefficients, schema=schema or kwargs.get("workbook_schema")
    )
    lf.debug(
        "Workbook schema: raw={}, pressure={}, pt_t={}",
        len(schema.raw),
        schema.has_pressure,
        schema.pt_t_header if schema.has_pressure else None,
    )
    csv_rows = (
        load_tcm_csv_rows(
            csv_source,
            n_columns=len(schema.raw),
            row_start=row_start,
            row_end=row_end,
            time_start=time_start,
            time_end=time_end,
        )
        if csv_source is not None
        else []
    )
    if csv_source is not None and not csv_rows:
        raise ValueError(f"No measurement rows found in {csv_source}")
    if csv_source is None:
        lf.debug(
            "No CSV embedded: creating one blank template row; Power Query will load data on open if attached"
        )
    else:
        lf.debug(
            "CSV selection: source={}, rows={}, row_start={}, row_end={}, time_start={}, time_end={}",
            csv_source,
            len(csv_rows),
            row_start,
            row_end,
            time_start,
            time_end,
        )
    n_data_rows = max(1, len(csv_rows))

    wb = Workbook()
    data = wb.active
    data.title = "Data"
    coeff = wb.create_sheet("Coefficients")
    calc = wb.create_sheet("Calculations")
    results = wb.create_sheet("Results")
    summary = wb.create_sheet("Summary")
    readme = wb.create_sheet("README")
    for ws in wb.worksheets:
        ws.sheet_view.showGridLines = False
        ws.sheet_view.zoomScale = 85

    # Data table: the source's raw fields + calculated columns in the SAME
    # Excel Table (absent pressure columns are not drawn at all).
    last_raw_letter = get_column_letter(len(schema.raw))
    title(
        data,
        f"ВВОД TCM — вставьте {len(schema.raw)} сырых столбцов в A3:{last_raw_letter}; расчётные поля справа"
        if ru
        else f"TCM INPUT TABLE — paste {len(schema.raw)} raw columns into A3:{last_raw_letter}; calculated fields follow to the right",
        len(schema.table),
    )
    header_row(data, 2, schema.table)
    for col in range(1, len(schema.raw) + 1):
        data.cell(2, col).fill = PatternFill("solid", fgColor=DARK)
    for col in range(len(schema.raw) + 1, len(schema.table) + 1):
        data.cell(2, col).fill = PatternFill("solid", fgColor="1F6B3A")
    data.freeze_panes = "G3"
    data.sheet_view.showOutlineSymbols = True
    for col, width in zip(range(1, len(schema.raw) + 1), (7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 11, 8)):
        data.column_dimensions[get_column_letter(col)].width = width
    # Outputs stay visible after the hidden calculation chain. They remain
    # inside tblTCM, so Excel auto-fills them when the table expands.
    visible_outputs = {schema.table.index(name) + 1 for name in schema.outputs}
    for col in range(len(schema.loaded) + 1, len(schema.table) + 1):
        letter = get_column_letter(col)
        data.column_dimensions[letter].width = 20 if col in visible_outputs else 18
        data.column_dimensions[letter].hidden = col not in visible_outputs
        data.column_dimensions[letter].outlineLevel = 1 if col not in visible_outputs else 0
    data.sheet_properties.outlinePr.summaryRight = True

    # Populate data rows. Without a CSV this is the one blank template row;
    # with a CSV the measurement rows are written and formulas are translated
    # to every row before the table is created.
    formulas = table_formulas(schema)
    letter_of = get_column_letter
    for row_index in range(3, 3 + n_data_rows):
        for col in range(1, len(schema.table) + 1):
            data.cell(row_index, col).fill = PatternFill(
                "solid", fgColor=YELLOW if col <= len(schema.raw) else GREEN
            )
        for offset, name in enumerate(schema.calc, start=len(schema.loaded) + 1):
            letter = letter_of(offset)
            cell = data.cell(row_index, offset)
            cell.value = Translator("=" + formulas[name], origin=f"{letter}3").translate_formula(
                f"{letter}{row_index}"
            )
            cell.number_format = "0.000000"
    if csv_rows:
        for row_index, values in enumerate(csv_rows, start=3):
            for col, value in enumerate(values, 1):
                data.cell(row_index, col, value)
            try:
                data.cell(row_index, len(schema.loaded)).value = datetime(
                    int(float(values[0])),
                    int(float(values[1])),
                    int(float(values[2])),
                    int(float(values[3])),
                    int(float(values[4])),
                    int(float(values[5])),
                )
            except (TypeError, ValueError, OverflowError, IndexError):
                data.cell(row_index, len(schema.loaded)).value = ""
            data.cell(row_index, len(schema.loaded)).number_format = "yyyy-mm-dd hh:mm:ss"

    table = Table(
        displayName="tblTCM",
        ref=f"A2:{get_column_letter(len(schema.table))}{2 + n_data_rows}",
    )
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=True,
        showColumnStripes=False,
    )
    table._initialise_columns()
    for index, name in enumerate(schema.table):
        table.tableColumns[index].name = name
        if name in formulas:
            table.tableColumns[index].calculatedColumnFormula = TableFormula(attr_text=formulas[name])
    data.add_table(table)

    build_coefficient_sheet(coeff, coefficients, language=lang_code, schema=schema)

    # Calculations is a compact inspector for one selected table record.
    title(calc, "ИНСПЕКТОР ПРОМЕЖУТОЧНЫХ РАСЧЁТОВ" if ru else "INTERMEDIATE CALCULATION INSPECTOR", 3)
    calc["A2"], calc["B2"], calc["C2"] = (
        "Номер записи таблицы (с 1)" if ru else "Table record (1-based)",
        1,
        "Измените B2 для просмотра другой точки." if ru else "Change B2 to inspect another measurement.",
    )
    calc["B2"].fill = PatternFill("solid", fgColor=YELLOW)
    calc["B2"].font = Font(bold=True)
    dv = DataValidation(type="whole", operator="greaterThanOrEqual", formula1="1", allow_blank=False)
    calc.add_data_validation(dv)
    dv.add(calc["B2"])
    header_row(
        calc,
        4,
        ("Промежуточная переменная", "Выбранное значение", "Смысл / расчёт")
        if ru
        else ("Intermediate variable", "Selected value", "Meaning / calculation"),
    )
    descriptions = [pair for pair in (DESCRIPTIONS_RU if ru else DESCRIPTIONS_EN) if pair[0] in schema.table]
    for row, (name, meaning) in enumerate(descriptions, 5):
        calc.cell(row, 1, name)
        calc.cell(row, 2, inspector_formula(name, schema))
        calc.cell(row, 3, meaning)
        calc.cell(row, 1).font = Font(bold=True, color=DARK)
        calc.cell(row, 2).fill = PatternFill("solid", fgColor=PALE)
        calc.cell(row, 3).alignment = Alignment(wrap_text=True, vertical="top")
        calc.cell(row, 1).border = BORDER
        calc.cell(row, 2).border = BORDER
        calc.cell(row, 3).border = BORDER
        if name == "DateTime":
            calc.cell(row, 2).number_format = "yyyy-mm-dd hh:mm:ss"
    calc.column_dimensions["A"].width = 24
    calc.column_dimensions["B"].width = 24
    calc.column_dimensions["C"].width = 62
    calc.freeze_panes = "A5"

    # Results explains where the live, auto-expanding outputs are located.
    # A second table on another sheet cannot inherit tblTCM's row count in
    # Excel 2016 without VBA, dynamic arrays, or an explicit refresh/copy step.
    result_headers = (
        ("Выход", "Столбец таблицы Data", "Смысл") if ru else ("Output", "Data table column", "Meaning")
    )
    title(
        results,
        "ИТОГОВЫЕ ВЫХОДЫ — расчётные столбцы в таблице Data"
        if ru
        else "FINAL OUTPUTS — live calculated columns in the Data table",
        3,
    )
    header_row(results, 2, result_headers)
    output_map = output_map_for(schema, ru)
    for row, (name, meaning) in enumerate(output_map, 3):
        for col, value in enumerate((name, _column_letter(name, schema), meaning), 1):
            cell = results.cell(row, col, value)
            cell.border = BORDER
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        results.cell(row, 1).font = Font(bold=True, color=DARK)
    tsv_order = "Time, v, u, inclination, Temp"
    if schema.has_pressure:
        tsv_order += ", Pressure"
    tsv_order += ", Vabs, Vdir"
    temp_letter = _column_letter("Temp", schema)
    note_row = 3 + len(output_map)
    results.cell(
        note_row,
        1,
        (
            f"Порядок TCM TSV: {tsv_order}. "
            "В книге без прямых ссылок вперёд: inclination → Vabs, затем Vabs/Vdir → v/u; "
            f"Temp остаётся входным столбцом {temp_letter}."
            if ru
            else f"TCM TSV order is {tsv_order}. "
            "The workbook avoids forward references: inclination → Vabs, then Vabs/Vdir → v/u; "
            f"Temp remains the raw input column {temp_letter}."
        ),
    )
    results.merge_cells(start_row=note_row, start_column=1, end_row=note_row + 1, end_column=3)
    results.cell(note_row, 1).alignment = Alignment(wrap_text=True, vertical="top")
    results.cell(note_row, 1).font = Font(italic=True, color=DARK)
    results.cell(
        note_row + 2,
        1,
        (
            "Все измерения показаны в Data, в видимых выходных столбцах tblTCM."
            if ru
            else "All measurements are shown in Data, in the visible output columns of tblTCM."
        ),
    )
    results.cell(note_row + 2, 1).font = Font(bold=True, color=DARK)
    results.merge_cells(start_row=note_row + 2, start_column=1, end_row=note_row + 2, end_column=3)
    results.cell(
        note_row + 3,
        1,
        (
            "Вставляйте дополнительные строки ввода сразу под последней строкой таблицы; tblTCM расширяется и рассчитывает все выходы автоматически."
            if ru
            else "Paste additional input rows directly below the last table row; Excel expands tblTCM and calculates every output automatically."
        ),
    )
    results.merge_cells(start_row=note_row + 3, start_column=1, end_row=note_row + 3, end_column=3)
    results.cell(note_row + 3, 1).alignment = Alignment(wrap_text=True, vertical="top")
    results.column_dimensions["A"].width = 22
    results.column_dimensions["B"].width = 20
    results.column_dimensions["C"].width = 72
    results.freeze_panes = "A3"

    # Summary formulas use structured table refs and grow with tblTCM.
    title(
        summary,
        "СВОДНАЯ СТАТИСТИКА — расширяется вместе с таблицей Data"
        if ru
        else "SUMMARY STATISTICS — auto-expands with the Data table",
        3,
    )
    header_row(
        summary, 3, ("Метрика", "Значение", "Определение") if ru else ("Metric", "Value", "Definition")
    )
    metrics = metrics_for(schema, ru)
    for row, (label, formula, definition) in enumerate(metrics, 4):
        summary.cell(row, 1, label).font = Font(bold=True, color=DARK)
        summary.cell(row, 1).border = BORDER
        summary.cell(row, 2, formula).fill = PatternFill("solid", fgColor=PALE)
        summary.cell(row, 2).number_format = "0.000000"
        summary.cell(row, 3, definition).alignment = Alignment(wrap_text=True, vertical="top")
        summary.cell(row, 3).border = BORDER
    summary.column_dimensions["A"].width = 34
    summary.column_dimensions["B"].width = 21
    summary.column_dimensions["C"].width = 64
    summary.freeze_panes = "A4"

    title(
        readme,
        "TCM КАЛИБРОВАННАЯ СКОРОСТЬ — КАЛЬКУЛЯТОР EXCEL"
        if ru
        else "TCM CALIBRATED VELOCITY — EXCEL CALCULATOR",
        2,
    )
    readme.column_dimensions["A"].width = 32
    readme.column_dimensions["B"].width = 92
    readme.column_dimensions["C"].width = 54
    readme.column_dimensions["D"].width = 76
    readme.freeze_panes = "A3"

    def readme_heading(row: int, text: str) -> int:
        """Write a large section heading across A:D."""
        cell = readme.cell(row, 1, text)
        cell.font = Font(name="Aptos", size=12, bold=True, color=WHITE)
        cell.fill = PatternFill("solid", fgColor=DARK)
        cell.alignment = Alignment(vertical="center")
        readme.merge_cells(start_row=row, start_column=1, end_row=row, end_column=4)
        readme.row_dimensions[row].height = 26
        return row + 1

    def readme_pair(row: int, label: str, detail: str, *, hyperlink: bool = False, height: int = 30) -> int:
        """Write a label/detail row and return the next row."""
        readme.cell(row, 1, label).font = Font(bold=True, color=DARK)
        detail_cell = readme.cell(row, 2, detail)
        detail_cell.alignment = Alignment(wrap_text=True, vertical="top")
        detail_cell.border = BORDER
        readme.cell(row, 1).border = BORDER
        if hyperlink and detail.startswith("http"):
            detail_cell.hyperlink = detail
            detail_cell.font = Font(color="0563C1", underline="single")
        readme.row_dimensions[row].height = height
        return row + 1

    first_calc_letter = get_column_letter(len(schema.loaded) + 1)
    last_table_letter = get_column_letter(len(schema.table))
    last_intermediate_letter = get_column_letter(len(schema.loaded) + len(schema.intermediates))
    visible_outputs_text = ", ".join(f"{_column_letter(name, schema)} {name}" for name in schema.outputs)
    pressure_goal = " и давление" if schema.has_pressure else ""
    pressure_goal_en = " and pressure" if schema.has_pressure else ""
    pt_sentence = f"P_T переводит P_counts и {schema.pt_t_header} в давление. " if schema.has_pressure else ""
    pt_sentence_en = (
        f"P_T converts P_counts and {schema.pt_t_header} to pressure. " if schema.has_pressure else ""
    )
    at_a_glance = (
        (
            "Что делает книга",
            f"Считает калиброванную скорость потока{pressure_goal} по записям инклинометра TCM. Вход — сырые данные датчиков; коэффициенты калибровки — на листе Coefficients.",
        )
        if ru
        else (
            "What this workbook does",
            f"Calculates calibrated flow velocity{pressure_goal_en} for TCM inclinometer records. Input is raw sensor data; calibration coefficients are on the Coefficients sheet.",
        ),
        (
            "Куда вставлять данные",
            f"Лист Data, столбцы A:{last_raw_letter}, начиная со строки 3. Вставляйте только строки измерений: {len(schema.raw)} значений в строке, без строки заголовков.",
        )
        if ru
        else (
            "Where to paste data",
            f"Data sheet, columns A:{last_raw_letter}, starting at row 3. Paste only measurement rows: {len(schema.raw)} values per row, no header row.",
        ),
        (
            "Где результаты",
            (
                f"Лист Data, расчётные столбцы {first_calc_letter}:{last_table_letter} справа от входных. "
                f"Видимые итоговые: {visible_outputs_text}. "
                f"Промежуточные {first_calc_letter}:{last_intermediate_letter} сгруппированы и скрыты."
            ),
        )
        if ru
        else (
            "Where results are",
            (
                f"Data sheet, calculated columns {first_calc_letter}:{last_table_letter} to the right of the input columns. "
                f"Visible final outputs: {visible_outputs_text}. "
                f"Intermediate {first_calc_letter}:{last_intermediate_letter} columns are grouped and hidden."
            ),
        ),
        (
            "Что такое tblTCM",
            f"tblTCM — имя таблицы Excel на листе Data. Она занимает Data!A2:{last_table_letter}3: строка 2 — заголовки, строка 3 — первая строка данных. Имя видно в конструкторе таблицы и диспетчере имён; вводить его не нужно. При вставке строк ниже строки 3 таблица расширяется и автоматически копирует формулы.",
        )
        if ru
        else (
            "What is tblTCM",
            f"tblTCM is the name of the Excel Table on the Data sheet. It covers Data!A2:{last_table_letter}3: row 2 is the header row, row 3 is the first data row. The name is shown in Table Design and Name Manager; you never type it. When you paste rows below row 3, this table expands and copies all formulas automatically.",
        ),
        (
            "Как используются коэффициенты",
            f"Ag/Cg калибруют акселерометр; Ah/Ch — магнитометр (сырые Mx/My/Mz сначала инвертируются); Rz поворачивает координаты; kVabs переводит наклон в скорость; {pt_sentence}Все коэффициенты берутся с листа Coefficients.",
        )
        if ru
        else (
            "How coefficients are used",
            f"Ag/Cg calibrate the accelerometer; Ah/Ch calibrate the magnetometer (raw Mx/My/Mz are inverted first); Rz rotates coordinates; kVabs converts inclination to velocity; {pt_sentence_en}All are read from the Coefficients sheet.",
        ),
        (
            "Загрузка данных",
            "При использовании Power Query данные CSV загружаются при открытии книги. Если Excel показывает предупреждение безопасности, нажмите «Разрешить содержимое».",
        )
        if ru
        else (
            "Data loading",
            "When Power Query is used, CSV data is loaded when the workbook opens. If Excel shows a security warning, click Enable Content.",
        ),
    )
    links = (
        ("Пакет", "h5toGrid / TCM — обработка данных инклинометра TCM (АБ ИО РАН).")
        if ru
        else ("Package", "h5toGrid / TCM — TCM inclinometer data processing (AB SIO RAS)."),
        ("GitHub", "https://github.com/And0k/h5toGrid"),
        ("Документация", "https://github.com/And0k/h5toGrid/tree/master/oceano/tcm/docs")
        if ru
        else ("Documentation", "https://github.com/And0k/h5toGrid/tree/master/oceano/tcm/docs"),
        (
            "Методика скорости",
            "https://github.com/And0k/h5toGrid/blob/master/oceano/tcm/docs/methodology/velocity_Ru.md",
        )
        if ru
        else (
            "Velocity method",
            "https://github.com/And0k/h5toGrid/blob/master/oceano/tcm/docs/methodology/velocity.md",
        ),
        *(
            [
                (
                    "Методика давления",
                    "https://github.com/And0k/h5toGrid/blob/master/oceano/tcm/docs/methodology/pressure_Ru.md",
                )
                if ru
                else (
                    "Pressure method",
                    "https://github.com/And0k/h5toGrid/blob/master/oceano/tcm/docs/methodology/pressure.md",
                )
            ]
            if schema.has_pressure
            else []
        ),
        ("README", "https://github.com/And0k/h5toGrid/blob/master/oceano/tcm/readme.md"),
    )
    guide = guide_for(schema, ru)

    row = readme_heading(3, "КРАТКО" if ru else "AT A GLANCE")
    for label, detail in at_a_glance:
        row = readme_pair(row, label, detail, height=42)
    row = readme_heading(
        row + 1,
        "БОЛЕЕ ПОДРОБНОЕ ОПИСАНИЕ И ПОЛНАЯ РЕАЛИЗАЦИЯ" if ru else "MORE DETAIL AND FULL IMPLEMENTATION",
    )
    for label, detail in links:
        row = readme_pair(row, label, detail, hyperlink=True, height=16)
    row = readme_heading(row + 1, "КАК ПОЛЬЗОВАТЬСЯ" if ru else "HOW TO USE")
    for label, detail in guide:
        row = readme_pair(row, label, detail, height=42)

    meaning_by_name = {name: meaning for name, meaning in descriptions}
    row = readme_heading(
        row + 1,
        "РАСЧЁТНЫЕ СТОЛБЦЫ НА ЛИСТЕ DATA (первая строка данных — 3)"
        if ru
        else "CALCULATED COLUMNS IN THE DATA SHEET (first data row is row 3)",
    )
    row = readme_pair(
        row,
        "Как читать таблицу" if ru else "How to read this table",
        "Формулы показаны для первой строки данных (строка 3). При вставке новых строк Excel копирует их автоматически; номер строки в формулах увеличивается."
        if ru
        else "Formulas are shown for the first data row (row 3). When new rows are pasted, Excel copies them automatically and the row number in the formulas increases.",
        height=30,
    )
    header_row_calc = row
    for col, text in enumerate(
        ("№", "Столбец", "Формула Excel (строка 3)", "Смысл / переменные")
        if ru
        else ("#", "Column", "Excel formula (row 3)", "Meaning / variables"),
        1,
    ):
        readme.cell(header_row_calc, col, text)
    for col in range(1, 5):
        readme.cell(header_row_calc, col).fill = PatternFill("solid", fgColor=DARK)
        readme.cell(header_row_calc, col).font = Font(bold=True, color=WHITE)
        readme.cell(header_row_calc, col).border = BORDER
        readme.cell(header_row_calc, col).alignment = Alignment(
            horizontal="center", vertical="center", wrap_text=True
        )
    readme.row_dimensions[header_row_calc].height = 24
    for index, name in enumerate(schema.calc, 1):
        row = header_row_calc + index
        readme.cell(row, 1, index)
        readme.cell(row, 2, name)
        readme.cell(row, 3, "=" + formulas[name])
        readme.cell(row, 4, meaning_by_name.get(name, ""))
        for col in range(1, 5):
            readme.cell(row, col).border = BORDER
            readme.cell(row, col).alignment = Alignment(wrap_text=True, vertical="top")
        readme.cell(row, 2).font = Font(bold=True, color=DARK)
        readme.cell(row, 3).font = Font(name="Consolas", size=9)
        readme.row_dimensions[row].height = 42
    row += 2

    row = readme_heading(row, "ОБОЗНАЧЕНИЯ" if ru else "VARIABLES")
    raw_meanings = RAW_MEANINGS_RU if ru else RAW_MEANINGS_EN
    glossary = (
        (
            f"ИСХОДНЫЕ ДАННЫЕ (лист Data, A:{last_raw_letter})"
            if ru
            else f"SOURCE INPUTS (Data sheet, A:{last_raw_letter})",
            tuple((_column_letter(name, schema), f"{name} — {raw_meanings[name]}") for name in schema.raw),
        ),
        (
            f"ВЫЧИСЛЕННОЕ ВРЕМЯ (столбец {_column_letter('DateTime', schema)})"
            if ru
            else f"COMPUTED TIME (column {_column_letter('DateTime', schema)})",
            (
                (
                    _column_letter("DateTime", schema),
                    f"DateTime — {meaning_by_name['DateTime']}",
                ),
            ),
        ),
        (
            "ПРОМЕЖУТОЧНЫЕ ВЕЛИЧИНЫ (скрытые столбцы)" if ru else "INTERMEDIATE VALUES (hidden columns)",
            tuple(
                (_column_letter(name, schema), f"{name} — {meaning_by_name[name]}")
                for name in schema.intermediates
            ),
        ),
        (
            f"ИТОГОВЫЕ ВЕЛИЧИНЫ (видимые столбцы; Temp — входной столбец {temp_letter})"
            if ru
            else f"FINAL OUTPUTS (visible columns; Temp is raw input {temp_letter})",
            tuple(
                (_column_letter(name, schema), f"{name} — {meaning_by_name[name]}")
                for name in schema.calc_outputs
            ),
        ),
    )
    for section_label, items in glossary:
        row = readme_pair(row, section_label, "", height=18)
        readme.cell(row - 1, 1).font = Font(bold=True, color=WHITE)
        readme.cell(row - 1, 1).fill = PatternFill("solid", fgColor=BLUE)
        for symbol, description in items:
            readme.cell(row, 1, symbol).font = Font(bold=True, color=DARK)
            readme.cell(row, 1).border = BORDER
            detail_cell = readme.cell(row, 2, description)
            detail_cell.border = BORDER
            detail_cell.alignment = Alignment(wrap_text=True, vertical="top")
            readme.row_dimensions[row].height = 26
            row += 1
        row += 1

    for ws in wb.worksheets:
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
    wb.calculation.fullCalcOnLoad = True
    wb.calculation.forceFullCalc = True
    wb.calculation.calcMode = "auto"
    return wb


def _workbook_schema(workbook_path: Path | str) -> tcm_schema.WorkbookSchema:
    """Schema variant of an already-built workbook, read from its tblTCM headers."""
    check = load_workbook(workbook_path, read_only=True)
    try:
        table = check["Data"].tables["tblTCM"]
        return tcm_schema.schema_for_table_headers(tuple(col.name for col in table.tableColumns))
    finally:
        check.close()


def _finalize_power_query_workbook(
    workbook: Any,
    worksheet: Any,
    list_object: Any,
    *,
    schema: tcm_schema.WorkbookSchema = _DEFAULT_SCHEMA,
) -> None:
    """Restore workbook presentation after Power Query replaces the table.

    Power Query can reset column hiding while recreating ``ListColumns``. This
    callback re-asserts header colours, hidden intermediates, and Summary
    formulas that must span the full Data columns after refresh.
    """
    for column_index in range(1, len(schema.raw) + 1):
        worksheet.Cells(2, column_index).Interior.Color = SOURCE_HEADER_COLOR
    for column_index in range(len(schema.raw) + 1, len(schema.table) + 1):
        worksheet.Cells(2, column_index).Interior.Color = CALC_HEADER_COLOR

    for column_index in range(len(schema.loaded) + 1, len(schema.table) + 1):
        column = list_object.ListColumns.Item(column_index)
        is_hidden = str(column.Name) in schema.intermediates
        worksheet.Columns(int(column.Range.Column)).Hidden = is_hidden

    try:
        summary = workbook.Worksheets("Summary")
    except Exception:
        lf.warning("Summary sheet is unavailable; skipping its post-refresh formulas", exc_info=True)
        return
    for offset, (_, formula, _) in enumerate(metrics_for(schema, False), start=4):
        summary.Range(f"B{offset}").Formula = formula
    lf.debug("Finalized Power Query presentation for {} columns", len(schema.table))


def integrate_tcm_power_query(
    workbook_path: Path | str,
    csv_path: Path | str,
    *,
    refresh_on_open: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Attach a CSV Power Query to a generated workbook and refresh it on open.

    ``tcm_power_query`` owns the Excel session: it creates or updates the query,
    restores calculated columns, applies ``refresh_on_open``, and calls
    :func:`_finalize_power_query_workbook` before saving. No second Excel
    session is opened.

    Requires Windows desktop Excel and ``pywin32``.
    """
    import functools

    schema = _workbook_schema(workbook_path)
    return tcm_power_query.integrate_tcm_power_query(
        workbook_path,
        csv_path,
        refresh_on_open=refresh_on_open,
        post_refresh=functools.partial(_finalize_power_query_workbook, schema=schema),
        schema=schema,
        row_start=kwargs.pop("row_start", None),
        row_end=kwargs.pop("row_end", None),
        time_start=kwargs.pop("time_start", None),
        time_end=kwargs.pop("time_end", None),
        **kwargs,
    )


def validate(path: Path, *, power_query: bool = False) -> None:
    """Validate XLSX ZIP, all sheets, table size, and calculated-column metadata."""
    with zipfile.ZipFile(path) as archive:
        if bad := archive.testzip():
            raise RuntimeError(f"Corrupt XLSX archive member: {bad}")
    check = load_workbook(path, data_only=False)
    try:
        expected = ["Data", "Coefficients", "Calculations", "Results", "Summary", "README"]
        assert check.sheetnames == expected, check.sheetnames
        data = check["Data"]
        assert len(data.tables) == 1
        table = data.tables["tblTCM"]
        headers = tuple(column.name for column in table.tableColumns)
        schema = tcm_schema.schema_for_table_headers(headers)
        last_letter = get_column_letter(len(schema.table))
        ref_head, _, ref_tail = table.ref.partition(":")
        assert ref_head == "A2" and ref_tail.startswith(last_letter), table.ref
        assert int(ref_tail[len(last_letter) :]) >= 3, table.ref
        formula_columns = {
            col.name: col.calculatedColumnFormula
            for col in table.tableColumns
            if col.calculatedColumnFormula is not None
        }
        assert set(formula_columns) == set(schema.calc), set(formula_columns)
        assert len(formula_columns) == len(schema.calc)
        assert "MMULT" in check["Coefficients"]["G3"].value
        assert "$B$6" in check["Coefficients"]["J3"].value
        assert "$B$11" in check["Coefficients"]["J8"].value
        metrics = metrics_for(schema, False)
        qc_row = 4 + next(i for i, (label, _, _) in enumerate(metrics) if label.startswith("QC warnings"))
        if not power_query:
            assert "tblTCM[QC]" in check["Summary"].cell(qc_row, 2).value
        else:
            assert "COUNTIFS" in str(check["Summary"].cell(qc_row, 2).value)
        assert check["Summary"]["B4"].data_type == "f"
        if not power_query and schema.has_pressure:
            assert data[f"{_column_letter('Pressure', schema)}3"].data_type == "f"
        assert "TRANSPOSE" not in check["Coefficients"]["J3"].value + check["Coefficients"]["J8"].value
        assert check["Results"]["A3"].value == "DateTime"
        assert check["Results"]["B3"].value == _column_letter("DateTime", schema)
        assert check["Results"].max_row == len(schema.outputs) + 6

        def is_hidden(header: str) -> bool:
            index = schema.table.index(header) + 1
            return any(
                dimension.hidden and (dimension.min or 0) <= index <= (dimension.max or index)
                for dimension in data.column_dimensions.values()
            )

        for name in schema.outputs:
            assert not is_hidden(name), name
        for name in schema.intermediates:
            assert is_hidden(name), name
    finally:
        check.close()


def main() -> int:
    """Create and validate the advanced auto-expanding workbook."""
    args = parse_args()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    coefficients = load_coefficients(args.coefficients)
    language = normalize_language(args.language or default_language())
    # Fast default: a CSV source is attached through Power Query (rows load on
    # open, XLSX stays small). --embed opts into writing every row into the XLSX.
    power_query = args.power_query or (args.csv_path is not None and not args.embed)
    if args.power_query and args.csv_path is None:
        raise SystemExit("--power-query requires --csv-path")
    if args.csv_path is not None and not power_query:
        lf.warning(
            "Embedding all CSV rows with --embed is very slow even for a few-megabyte file; "
            "omit --embed to use Power Query (default) or limit with --rows."
        )
    row_start = args.row_start
    row_end = args.row_end
    if args.rows:
        if ":" in args.rows:
            left, right = args.rows.split(":", 1)
            row_start = int(left) if left.strip() else row_start
            row_end = int(right) if right.strip() else row_end
        else:
            row_start = row_end = int(args.rows)
    mode = "power-query" if power_query else "embedded" if args.csv_path is not None else "blank"
    lf.info(
        "Building workbook: output={}, mode={}, coefficients={}, language={}, csv={}, "
        "rows={}, time_start={}, time_end={}",
        output,
        mode,
        args.coefficients,
        language,
        args.csv_path,
        f"{row_start}:{row_end}" if row_start is not None or row_end is not None else None,
        args.time_start,
        args.time_end,
    )
    schema = resolve_schema(args.csv_path, coefficients=coefficients)
    build_workbook(
        coefficients=coefficients,
        language=language,
        csv_path=None if power_query else args.csv_path,
        schema=schema,
        row_start=row_start,
        row_end=row_end,
        time_start=args.time_start,
        time_end=args.time_end,
    ).save(output)
    if power_query:
        result = integrate_tcm_power_query(
            output,
            args.csv_path,
            row_start=row_start,
            row_end=row_end,
            time_start=args.time_start,
            time_end=args.time_end,
        )
        lf.info("Power Query attached: {} -> {} (loads on open)", result["query"], result["table"])
        print(f"Power Query attached: {result['query']} -> {result['table']} (loads on open)")
    validate(output, power_query=power_query)
    embedded = (
        0
        if power_query or args.csv_path is None
        else len(
            load_tcm_csv_rows(
                args.csv_path,
                n_columns=len(schema.raw),
                row_start=row_start,
                row_end=row_end,
                time_start=args.time_start,
                time_end=args.time_end,
            )
        )
    )
    print(f"Created and validated: {output}")
    print(f"File size: {output.stat().st_size:,} bytes")
    print(
        f"Table: tblTCM, {len(schema.table)} columns, "
        + (f"{embedded} embedded measurement rows" if embedded else "one blank template row")
    )
    print(f"Calculated columns: {len(schema.calc)} formulas (auto-filled by Excel Table)")
    print("Results: final output columns are visible inside tblTCM; no prefilled rows")
    print("Validation: XLSX integrity, table refs, MMULT formulas without TRANSPOSE, Results: PASS")
    return 0


# Backward/alternative names for coefficient loading.
load_coefficients_from_yaml = load_coefficients
load_coefs_from_yaml = load_coefficients


DESCRIPTIONS_EN = (
    ("DateTime", "Timestamp assembled from Year…Second"),
    ("Ax", "Raw accelerometer X input"),
    ("Ay", "Raw accelerometer Y input"),
    ("Az", "Raw accelerometer Z input"),
    ("Mx", "Raw magnetometer X input"),
    ("My", "Raw magnetometer Y input"),
    ("Mz", "Raw magnetometer Z input"),
    ("Gx", "X component of (Rz × Ag) × (A − Cg)"),
    ("Gy", "Y component of (Rz × Ag) × (A − Cg)"),
    ("Gz", "Z component of (Rz × Ag) × (A − Cg)"),
    ("Hx", "X component of (Rz × Ah) × (M − Ch), magnetometer inverted"),
    ("Hy", "Y component of (Rz × Ah) × (M − Ch), magnetometer inverted"),
    ("Hz", "Z component of (Rz × Ah) × (M − Ch), magnetometer inverted"),
    ("G_norm", "Magnitude of the calibrated acceleration vector"),
    ("GsumMinus1", "G_norm − 1"),
    ("incl_rad", "Inclination in radians"),
    ("inclination", "Inclination in degrees"),
    ("Bearing_y", "Numerator of the supplied Vdir expression"),
    ("Bearing_x", "Denominator of the supplied Vdir expression"),
    ("Vdir", "Flow direction in degrees"),
    ("Trig_S", "Five-term trigonometric series"),
    ("Vtrig", "Velocity from trigonometric calibration"),
    ("Linear_k", "One-sided finite-difference slope at the switch threshold"),
    ("Vabs", "Absolute flow velocity"),
    ("v", "Northward velocity component"),
    ("u", "Eastward velocity component"),
    ("Pressure", "P_T polynomial output; not applied to velocity"),
    ("QC", "Input and geometry quality-control status"),
    ("QC_detail", "Specific missing or invalid fields / calculation failure"),
)

DESCRIPTIONS_RU = (
    ("DateTime", "Временная метка, собранная из Year…Second"),
    ("Ax", "Сырой вход акселерометра X"),
    ("Ay", "Сырой вход акселерометра Y"),
    ("Az", "Сырой вход акселерометра Z"),
    ("Mx", "Сырой вход магнитометра X"),
    ("My", "Сырой вход магнитометра Y"),
    ("Mz", "Сырой вход магнитометра Z"),
    ("Gx", "X-компонента (Rz × Ag) × (A − Cg)"),
    ("Gy", "Y-компонента (Rz × Ag) × (A − Cg)"),
    ("Gz", "Z-компонента (Rz × Ag) × (A − Cg)"),
    ("Hx", "X-компонента (Rz × Ah) × (M − Ch), магнитометр инвертирован"),
    ("Hy", "Y-компонента (Rz × Ah) × (M − Ch), магнитометр инвертирован"),
    ("Hz", "Z-компонента (Rz × Ah) × (M − Ch), магнитометр инвертирован"),
    ("G_norm", "Модуль калиброванного вектора ускорения"),
    ("GsumMinus1", "G_norm − 1"),
    ("incl_rad", "Наклон в радианах"),
    ("inclination", "Наклон в градусах"),
    ("Bearing_y", "Числитель выражения Vdir"),
    ("Bearing_x", "Знаменатель выражения Vdir"),
    ("Vdir", "Направление потока в градусах"),
    ("Trig_S", "Пятислагаемый тригонометрический ряд"),
    ("Vtrig", "Скорость по тригонометрической калибровке"),
    ("Linear_k", "Односторонний конечно-разностный наклон у порога переключения"),
    ("Vabs", "Абсолютная скорость потока"),
    ("v", "Северная компонента скорости"),
    ("u", "Восточная компонента скорости"),
    ("Pressure", "Выход полинома P_T; не используется в скорости"),
    ("QC", "Статус контроля качества ввода и геометрии"),
    ("QC_detail", "Конкретные отсутствующие/некорректные поля или сбой расчёта"),
)


def output_map_for(schema: tcm_schema.WorkbookSchema, ru: bool) -> tuple[tuple[str, str], ...]:
    """Visible-output explanations; ``Pressure`` only in pressure variants."""
    pairs = (
        (
            ("DateTime", "Временная метка" if ru else "Timestamp"),
            ("inclination", "Наклон в градусах" if ru else "Inclination in degrees"),
        )
        + (
            (
                (
                    "Pressure",
                    f"Независимый выход полинома P_T(P_counts, {schema.pt_t_header})"
                    if ru
                    else f"Independent P_T(P_counts, {schema.pt_t_header}) polynomial output",
                ),
            )
            if schema.has_pressure
            else ()
        )
        + (
            (
                ("Vabs", "Абсолютная скорость потока" if ru else "Absolute flow velocity"),
                ("Vdir", "Направление в градусах" if ru else "Direction in degrees"),
                ("v", "Северная компонента" if ru else "Northward velocity"),
                ("u", "Восточная компонента" if ru else "Eastward velocity"),
                ("QC", "Статус контроля качества" if ru else "Quality-control status"),
                (
                    "QC_detail",
                    "Конкретные отсутствующие/некорректные поля или сбой расчёта"
                    if ru
                    else "Specific missing or invalid fields / calculation failure",
                ),
            )
        )
    )
    return pairs


def metrics_for(schema: tcm_schema.WorkbookSchema, ru: bool) -> tuple[tuple[str, str, str], ...]:
    """Summary metrics; the pressure mean exists only in pressure variants."""
    pressure_metric = (
        (
            (
                (
                    "Среднее давление",
                    '=IFERROR(AVERAGE(tblTCM[Pressure]),"")',
                    "Среднее Pressure по P_T.",
                )
                if ru
                else (
                    "Mean pressure",
                    '=IFERROR(AVERAGE(tblTCM[Pressure]),"")',
                    "Mean Pressure calculated using P_T.",
                )
            ),
        )
        if schema.has_pressure
        else ()
    )
    return (
        (
            "Количество измерений" if ru else "Number of measurements",
            "=COUNT(tblTCM[Vabs])",
            "Строки с рассчитанным Vabs." if ru else "Rows with calculated Vabs.",
        ),
        (
            "Средняя абсолютная скорость" if ru else "Mean absolute velocity",
            '=IFERROR(AVERAGE(tblTCM[Vabs]),"")',
            "Средний Vabs в единицах калибровки." if ru else "Mean Vabs in calibration units.",
        ),
        (
            "Средняя северная скорость" if ru else "Mean northward velocity",
            '=IFERROR(AVERAGE(tblTCM[v]),"")',
            "Средний v; положительно на север." if ru else "Mean v; positive northward.",
        ),
        (
            "Средняя восточная скорость" if ru else "Mean eastward velocity",
            '=IFERROR(AVERAGE(tblTCM[u]),"")',
            "Средний u; положительно на восток." if ru else "Mean u; positive eastward.",
        ),
        *pressure_metric,
        (
            "Среднее направление (град)" if ru else "Mean direction (deg)",
            '=IFERROR(AVERAGE(tblTCM[Vdir]),"")',
            "Арифметическое среднее; проверьте перенос у 0°/360°."
            if ru
            else "Arithmetic mean; inspect circular wrap near 0°/360°.",
        ),
        (
            "Средний наклон (град)" if ru else "Mean inclination (deg)",
            '=IFERROR(AVERAGE(tblTCM[inclination]),"")',
            "Средний калиброванный наклон." if ru else "Mean calibrated inclination.",
        ),
        (
            "Предупреждения QC" if ru else "QC warnings",
            '=COUNTIFS(tblTCM[QC],"<>OK",tblTCM[QC],"<>")',
            "Непустые строки со статусом QC не OK." if ru else "Non-empty rows whose QC status is not OK.",
        ),
    )


def guide_for(schema: tcm_schema.WorkbookSchema, ru: bool) -> tuple[tuple[str, str], ...]:
    """README how-to rows with this workbook's actual letters and counts."""
    n_raw = len(schema.raw)
    first_calc = get_column_letter(len(schema.loaded) + 1)
    last_calc = get_column_letter(len(schema.loaded) + len(schema.intermediates))
    first_out = get_column_letter(len(schema.loaded) + len(schema.intermediates) + 1)
    last_table = get_column_letter(len(schema.table))
    units = (
        (
            "давление и скорость сохраняют единицы коэффициентов калибровки"
            if schema.has_pressure
            else "скорость сохраняет единицы коэффициентов калибровки"
        )
        if ru
        else (
            "pressure and velocity keep the units of the calibration coefficients"
            if schema.has_pressure
            else "velocity keeps the units of the calibration coefficients"
        )
    )
    if ru:
        return (
            (
                "Вставка данных",
                f"Откройте лист Data. Вставляйте только строки измерений ({n_raw} значений в строке, без заголовков), начиная с A3. Таблица расширяется и расчётные столбцы заполняются автоматически.",
            ),
            (
                "Импорт из CSV",
                f"Данные → Из текста/CSV → Преобразовать данные. Удалите строку описания прошивки, назначьте строку заголовков, переименуйте первые шесть заголовков в Year, Month, Day, Hour, Minute, Second и задайте числовые типы. Загрузите во временный лист, затем скопируйте только {n_raw} столбцов данных (без заголовков) в Data!A3.",
            ),
            (
                "Показать или скрыть расчётные столбцы",
                (
                    f"Промежуточные столбцы {first_calc}:{last_calc} скрыты по умолчанию; итоговые {first_out}:{last_table} остаются видимыми. "
                    f"Используйте контур + над буквами столбцов или выберите {first_calc}:{last_calc} и "
                    "Главная → Формат → Скрыть и отобразить → Отобразить столбцы."
                ),
            ),
            (
                "Просмотр одной записи",
                "Лист Calculations показывает одну строку данных. Введите номер строки данных (с 1) в B2 (1 = первая строка данных, то есть строка 3 на Data); промежуточные значения и диагностика QC обновятся.",
            ),
            (
                "Лист коэффициентов",
                "Все коэффициенты калибровки — на листе Coefficients. Вставьте весь блок коэффициентов из редактора в ячейку A1; расположение совпадает с редактором.",
            ),
            (
                "Лист Results",
                "Лист Results объясняет, какие столбцы являются итоговыми и где они находятся на листе Data.",
            ),
            (
                "Лист Summary",
                "Лист Summary считает количество, средние и предупреждения QC по листу Data и растёт вместе с таблицей.",
            ),
            (
                "Единицы и совместимость",
                f"Преобразование единиц не выполняется: {units}. Книга содержит только формулы, рассчитана на Excel 2016 или новее; без макросов, внешних ссылок и диаграмм.",
            ),
        )
    return (
        (
            "Paste data",
            f"Open the Data sheet. Paste only measurement rows ({n_raw} values per row, no headers) starting at A3. The table expands and calculated columns fill automatically.",
        ),
        (
            "Import from CSV",
            f"Data → From Text/CSV → Transform Data. Remove the firmware-description row, promote the header row, rename the first six headers to Year, Month, Day, Hour, Minute, Second and set numeric types. Load to a temporary sheet, then copy only the {n_raw} data columns (without headers) into Data!A3.",
        ),
        (
            "Show or hide calculated columns",
            (
                f"Intermediate columns {first_calc}:{last_calc} are hidden by default; final outputs {first_out}:{last_table} stay visible. "
                f"Use the outline + above the column letters, or select {first_calc}:{last_calc} and choose "
                "Home → Format → Hide & Unhide → Unhide Columns."
            ),
        ),
        (
            "Inspect one record",
            "The Calculations sheet shows one data row at a time. Enter the 1-based data-row number in B2 (1 = the first data row, which is row 3 on Data); all intermediate values and QC details update.",
        ),
        (
            "Coefficients sheet",
            "All calibration coefficients are on the Coefficients sheet. Paste the whole coefficient block from the coefficient editor into cell A1; the layout matches the editor exactly.",
        ),
        (
            "Results sheet",
            "Results explains which columns are final outputs and where they are located on the Data sheet.",
        ),
        (
            "Summary sheet",
            "Summary calculates counts, means and QC warnings from the Data sheet and grows with the table.",
        ),
        (
            "Units and compatibility",
            f"No unit conversion is applied: {units}. The workbook is formula-only, for Excel 2016 or later; no macros, external links or charts.",
        ),
    )


RAW_MEANINGS_EN: dict[str, str] = {
    "Year": "year component of the record timestamp",
    "Month": "month component of the record timestamp",
    "Day": "day component of the record timestamp",
    "Hour": "hour component of the record timestamp",
    "Minute": "minute component of the record timestamp",
    "Second": "second component of the record timestamp",
    "Ax": "raw acceleration X component",
    "Ay": "raw acceleration Y component",
    "Az": "raw acceleration Z component",
    "Mx": "raw magnetic-field X component; inverted before calibration",
    "My": "raw magnetic-field Y component; inverted before calibration",
    "Mz": "raw magnetic-field Z component; inverted before calibration",
    "P_counts": "pressure-counter reading, first polynomial input (u)",
    "Temp": "raw instrument temperature (second polynomial input when TempP is absent)",
    "TempP": "pressure-sensor temperature, second polynomial input (t)",
    "Battery": "battery voltage",
}

RAW_MEANINGS_RU: dict[str, str] = {
    "Year": "годовая компонента метки записи",
    "Month": "месячная компонента метки записи",
    "Day": "дневная компонента метки записи",
    "Hour": "часовая компонента метки записи",
    "Minute": "минутная компонента метки записи",
    "Second": "секундная компонента метки записи",
    "Ax": "сырая компонента ускорения X",
    "Ay": "сырая компонента ускорения Y",
    "Az": "сырая компонента ускорения Z",
    "Mx": "сырая компонента магнитного поля X; инвертируется перед калибровкой",
    "My": "сырая компонента магнитного поля Y; инвертируется перед калибровкой",
    "Mz": "сырая компонента магнитного поля Z; инвертируется перед калибровкой",
    "P_counts": "отсчёт АЦП, первый вход полинома давления (u)",
    "Temp": "сырая температура прибора (второй вход полинома при отсутствии TempP)",
    "TempP": "температура датчика давления, второй вход полинома (t)",
    "Battery": "напряжение батареи",
}


if __name__ == "__main__":
    sys.exit(main())
