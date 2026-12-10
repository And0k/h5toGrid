"""Canonical column schema for the TCM Excel workbook and its Power Query load.

The schema lives here so the workbook builder and the Power Query integration
share one definition of raw headers, loaded columns, and calculated columns.
"""

from __future__ import annotations

# Unique table headings avoid the duplicated M field names in the firmware CSV.
RAW_HEADERS: tuple[str, ...] = (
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
    "P_counts",
    "Temp",
    "TempP",
    "Battery",
)

# Counters, date/time parts, and sensor samples are integers; the last three
# environmental readings are floating-point numbers.
RAW_INT_HEADERS = RAW_HEADERS[:13]
RAW_NUMBER_HEADERS = RAW_HEADERS[13:]

# Power Query (and the embedded fallback) provide the raw columns plus a
# DateTime computed from Year..Second. Excel therefore no longer calculates it.
DATETIME_HEADER = "DateTime"
LOADED_HEADERS = RAW_HEADERS + (DATETIME_HEADER,)

# Hidden intermediates stay in calculation order; visible outputs follow them.
# Vabs needs inclination, so inclination precedes Vabs. Vabs/Vdir precede v/u,
# therefore every formula only references earlier columns.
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
    "PT_u",
    "PT_t",
)
CALC_OUTPUT_HEADERS: tuple[str, ...] = (
    "inclination",
    "Pressure",
    "Vabs",
    "Vdir",
    "v",
    "u",
    "QC",
    "QC_detail",
)
OUTPUT_HEADERS = (DATETIME_HEADER,) + CALC_OUTPUT_HEADERS
CALC_HEADERS = INTERMEDIATE_HEADERS + CALC_OUTPUT_HEADERS
TABLE_HEADERS = LOADED_HEADERS + CALC_HEADERS
