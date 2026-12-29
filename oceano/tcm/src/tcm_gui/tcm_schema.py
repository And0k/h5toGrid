"""Canonical column schemas for the TCM Excel workbook and its Power Query load.

The schema lives here so the workbook builder and the Power Query integration
share one definition of raw headers, loaded columns, and calculated columns.

A workbook carries exactly the raw columns its source file has — absent
pressure columns are never drawn as placeholders:

* basic (14): date/time + Ax..Mz + Battery, Temp — inclinometer probes
  without a pressure sensor (no ``P_t``, no ``Pressure``);
* pressure (15): basic pressure set without ``TempP`` — the ``P_t``
  polynomial then runs at ``t = Temp``;
* full (16): date/time + Ax..Mz + P_counts, Temp, TempP, Battery.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

# Unique table headings avoid the duplicated M field names in the firmware CSV.
_DATE_SENSOR_HEADERS: tuple[str, ...] = (
    "Year",
    "Month",
    "Day",
    "Hour",
    "Minute",
    "Second",
    "Ax",
    "Ay",
    "Az",
    "Mx",
    "My",
    "Mz",
)
RAW_BASIC_HEADERS: tuple[str, ...] = _DATE_SENSOR_HEADERS + ("Battery", "Temp")
RAW_PRESSURE_HEADERS: tuple[str, ...] = _DATE_SENSOR_HEADERS + ("P_counts", "Temp", "Battery")
RAW_FULL_HEADERS: tuple[str, ...] = _DATE_SENSOR_HEADERS + ("P_counts", "Temp", "TempP", "Battery")

_INT_HEADERS = frozenset(_DATE_SENSOR_HEADERS + ("P_counts",))
_NUMBER_HEADERS = frozenset(("Temp", "TempP", "Battery"))

DATETIME_HEADER = "DateTime"

# Hidden intermediates stay in calculation order; visible outputs follow them.
# Vabs needs inclination, so inclination precedes Vabs. Vabs/Vdir precede v/u,
# therefore every formula only references earlier columns. The pressure
# polynomial reads the raw P_counts/TempP cells directly — no PT_u/PT_t
# selector intermediates exist.
INTERMEDIATE_HEADERS: tuple[str, ...] = (
    "Gx",
    "Gy",
    "Gz",
    "Hx",
    "Hy",
    "Hz",
    "G_norm",
    "GsumMinus1",
    "incl_rad",
    "Bearing_y",
    "Bearing_x",
    "Trig_S",
    "Vtrig",
    "Linear_k",
)
_CALC_OUTPUT_HEADERS: tuple[str, ...] = ("Vabs", "Vdir", "v", "u", "QC", "QC_detail")


@dataclass(frozen=True)
class WorkbookSchema:
    """One raw-column variant plus every column list derived from it."""

    raw: tuple[str, ...]

    @property
    def int_headers(self) -> tuple[str, ...]:
        return tuple(header for header in self.raw if header in _INT_HEADERS)

    @property
    def number_headers(self) -> tuple[str, ...]:
        return tuple(header for header in self.raw if header in _NUMBER_HEADERS)

    @property
    def loaded(self) -> tuple[str, ...]:
        # Power Query (and the embedded fallback) provide the raw columns plus a
        # DateTime computed from Year..Second. Excel therefore no longer calculates it.
        return self.raw + (DATETIME_HEADER,)

    @property
    def has_pressure(self) -> bool:
        return "P_counts" in self.raw

    @property
    def pt_t_header(self) -> str:
        """Second ``P_t`` polynomial input: TempP when present, else Temp."""
        return "TempP" if "TempP" in self.raw else "Temp"

    @property
    def intermediates(self) -> tuple[str, ...]:
        return INTERMEDIATE_HEADERS

    @property
    def outputs(self) -> tuple[str, ...]:
        pressure = ("Pressure",) if self.has_pressure else ()
        return (DATETIME_HEADER, "inclination", *pressure, *_CALC_OUTPUT_HEADERS)

    @property
    def calc_outputs(self) -> tuple[str, ...]:
        return self.outputs[1:]

    @property
    def calc(self) -> tuple[str, ...]:
        return INTERMEDIATE_HEADERS + self.calc_outputs

    @property
    def table(self) -> tuple[str, ...]:
        return self.loaded + self.calc


SCHEMA_BASIC = WorkbookSchema(RAW_BASIC_HEADERS)
SCHEMA_PRESSURE = WorkbookSchema(RAW_PRESSURE_HEADERS)
SCHEMA_FULL = WorkbookSchema(RAW_FULL_HEADERS)
ALL_SCHEMAS: tuple[WorkbookSchema, ...] = (SCHEMA_BASIC, SCHEMA_PRESSURE, SCHEMA_FULL)
SCHEMAS_BY_WIDTH = {len(schema.raw): schema for schema in ALL_SCHEMAS}

# Default (full) variant spellings kept for existing imports.
RAW_HEADERS = RAW_FULL_HEADERS
RAW_INT_HEADERS = SCHEMA_FULL.int_headers
RAW_NUMBER_HEADERS = SCHEMA_FULL.number_headers
LOADED_HEADERS = SCHEMA_FULL.loaded
OUTPUT_HEADERS = SCHEMA_FULL.outputs
CALC_OUTPUT_HEADERS = SCHEMA_FULL.calc_outputs
CALC_HEADERS = SCHEMA_FULL.calc
TABLE_HEADERS = SCHEMA_FULL.table


def schema_for_sensor_columns(columns: tuple[str, ...]) -> WorkbookSchema | None:
    """Workbook variant for canonical sensor column names (no date parts)."""
    if not columns:
        return None
    if "P_counts" not in columns:
        return SCHEMA_BASIC
    return SCHEMA_FULL if "TempP" in columns else SCHEMA_PRESSURE


def _schema_for_width(path: Path) -> WorkbookSchema | None:
    """Fallback variant by first header-row width when canonical scan fails."""
    try:
        lines = path.read_bytes().decode("cp1251", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines[:6]:
        cells = [cell.strip() for cell in line.split(",")]
        if "Ax" in cells and (schema := SCHEMAS_BY_WIDTH.get(len(cells))):
            return schema
    return None


def schema_for_csv(csv_path: str | Path) -> WorkbookSchema | None:
    """Workbook variant matching a TCM CSV/TXT file's actual columns.

    Detection reuses the pipeline's canonical column scan
    (:func:`tcm.csv_load.scan_columns_for_path`); the header width is only a
    fallback for files the scan cannot classify.
    """
    path = Path(csv_path).expanduser().resolve()
    if not path.is_file():
        return None
    from tcm import csv_load

    if schema := schema_for_sensor_columns(csv_load.scan_columns_for_path(path)):
        return schema
    if schema := _schema_for_width(path):
        lf.debug("schema_for_csv: canonical scan empty for {}; using header width", path)
        return schema
    return None


def schema_for_table_headers(headers: tuple[str, ...]) -> WorkbookSchema:
    """Workbook variant whose table tuple matches *headers* exactly."""
    for schema in ALL_SCHEMAS:
        if schema.table == headers:
            return schema
    raise ValueError(f"No workbook schema matches table headers {headers!r}")
