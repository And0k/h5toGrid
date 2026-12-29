"""Attach a CSV Power Query source to the TCM workbook's existing table.

The module deliberately owns only the Power Query/Excel-automation layer. The
workbook schema comes from :mod:`tcm_gui.tcm_schema`, so headers, loaded-column
count, calculated-column count, and table size never drift between the workbook
builder and the query integration.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from utils import log_init

from tcm_gui import tcm_schema

lf = log_init.LoggingStyleAdapter(__name__)

M_NUMBER_CULTURE = "en-US"

XL_SRC_EXTERNAL = 0
XL_YES = 1
XL_CMD_SQL = 2
XL_INSERT_DELETE_CELLS = 1


PostRefresh = Callable[[Any, Any, Any], None]
"""Callback receiving ``(workbook, worksheet, list_object)`` after query refresh."""


@dataclass(frozen=True)
class FormulaColumn:
    """Formula and display settings captured from one calculated table column."""

    name: str
    formula_r1c1: str
    number_format: Any
    column_width: float
    hidden: bool


def _m_datetime(value: Any) -> str | None:
    """Convert a Python time boundary into an M ``#datetime`` literal."""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    return f"#datetime({dt.year}, {dt.month}, {dt.day}, {dt.hour}, {dt.minute}, {dt.second})"


def build_tcm_m_query(
    csv_path: str | Path,
    *,
    skip_rows: int = 3,
    row_start: int | None = None,
    row_end: int | None = None,
    time_start: Any = None,
    time_end: Any = None,
    preview: bool = False,
    schema: tcm_schema.WorkbookSchema | None = None,
) -> str:
    """Build the Power Query M expression for the TCM CSV format.

    Power Query skips the firmware header, renames the raw columns, and applies
    a single culture-aware type conversion. Rows with numeric conversion errors
    are dropped before ``DateTime`` is built; rows with invalid date/time values
    are dropped before the optional sorted time window is applied.

    ``row_start`` / ``row_end`` are 1-based indices into the measurement rows
    (after ``skip_rows``) and are applied before error rows are removed, so they
    keep addressing the original measurement sequence. ``time_start`` /
    ``time_end`` filter the sorted measurement rows by ``DateTime``;
    ``time_end`` is exclusive. ``None`` means "from the beginning" / "to the end".
    ``preview=True`` ignores row/time bounds and returns at most one valid row;
    it initializes Excel formulas before the full query is refreshed.

    ``schema`` selects the raw-column variant (14/15/16); ``None`` detects it
    from the CSV's own columns.
    """
    path = Path(csv_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    if preview:
        row_start = row_end = time_start = time_end = None
    schema = schema or tcm_schema.schema_for_csv(path) or tcm_schema.SCHEMA_FULL

    # M string literals escape a quotation mark by doubling it; backslashes stay literal.
    m_path = str(path).replace('"', '""')
    numeric_types = ",\n        ".join(
        [f'{{"{header}", Int64.Type}}' for header in schema.int_headers]
        + [f'{{"{header}", type number}}' for header in schema.number_headers]
    )
    renames = ",\n        ".join(
        f'{{"Column{i}", "{header}"}}' for i, header in enumerate(schema.raw, start=1)
    )

    start = 0 if row_start is None else max(0, int(row_start) - 1)
    count_expr = None if row_end is None else max(0, int(row_end) - start)

    row_current = '#"Changed Type"'
    row_steps = ""
    if start:
        row_steps += f'    #"Skipped Measurement Rows" = Table.Skip({row_current}, {start}),\n'
        row_current = '#"Skipped Measurement Rows"'
    if count_expr is not None:
        row_steps += f'    #"Selected Measurement Rows" = Table.FirstN({row_current}, {count_expr}),\n'
        row_current = '#"Selected Measurement Rows"'

    time_start_literal = _m_datetime(time_start)
    time_end_literal = _m_datetime(time_end)
    datetime_column = tcm_schema.DATETIME_HEADER
    time_steps = ""
    time_current = '#"Valid DateTime"'
    if time_start_literal is not None:
        time_steps += (
            f',\n    #"After Time Start" = Table.Skip('
            f"{time_current}, each [{datetime_column}] < {time_start_literal})"
        )
        time_current = '#"After Time Start"'
    if time_end_literal is not None:
        time_steps += (
            f',\n    #"Before Time End" = Table.FirstN('
            f"{time_current}, each [{datetime_column}] < {time_end_literal})"
        )
        time_current = '#"Before Time End"'

    preview_steps = ""
    if preview:
        preview_steps = ',\n    #"Preview Row" = Table.FirstN(#"Valid DateTime", 1)'
        time_current = '#"Preview Row"'

    return f"""let
    Source = Csv.Document(
        File.Contents("{m_path}"),
        [Delimiter=",", Columns={len(schema.raw)}, Encoding=1251, QuoteStyle=QuoteStyle.None]
    ),
    #"Removed Top Rows" = Table.Skip(Source, {skip_rows}),
    #"Renamed Columns" = Table.RenameColumns(#"Removed Top Rows", {{
        {renames}
    }}),
    #"Changed Type" = Table.TransformColumnTypes(#"Renamed Columns", {{
        {numeric_types}
    }}, "{M_NUMBER_CULTURE}"),
{row_steps}    #"Without Errors" = Table.RemoveRowsWithErrors({row_current}),
    #"Added DateTime" = Table.AddColumn(#"Without Errors", "{tcm_schema.DATETIME_HEADER}", each
        #datetime([Year], [Month], [Day], [Hour], [Minute], [Second]),
        type datetime
    ),
    #"Valid DateTime" = Table.RemoveRowsWithErrors(
        #"Added DateTime", {{"{tcm_schema.DATETIME_HEADER}"}}
    ){time_steps}{preview_steps}
in
    {time_current}
"""


def _try_get_table(worksheet: Any, table_name: str) -> Any | None:
    """Return a ListObject by name, or None when it does not exist."""
    with suppress(Exception):
        return worksheet.ListObjects.Item(table_name)
    lf.debug("Table {!r} not found on worksheet {!r}", table_name, worksheet.Name)
    return None


def _try_get_query_table(list_object: Any) -> Any | None:
    """Return the QueryTable behind a ListObject, or None for a plain table."""
    with suppress(Exception):
        return list_object.QueryTable
    return None


def _set_query_formula(workbook: Any, query_name: str, formula: str) -> Any:
    """Update an existing Power Query, or add it when the workbook has none."""
    with suppress(Exception):
        query = workbook.Queries.Item(query_name)
        query.Formula = formula
        return query
    lf.debug("Creating Power Query {!r}", query_name)
    return workbook.Queries.Add(query_name, formula)


def _capture_formula_columns(list_object: Any, schema: tcm_schema.WorkbookSchema) -> list[FormulaColumn]:
    """Capture formulas and display settings from the calculated table columns."""
    expected_columns = len(schema.table)
    actual_columns = int(list_object.ListColumns.Count)
    if actual_columns != expected_columns:
        raise ValueError(f"Expected tblTCM to have {expected_columns} columns; found {actual_columns}.")

    actual_headers = tuple(
        str(list_object.ListColumns.Item(i).Name) for i in range(1, len(schema.loaded) + 1)
    )
    if actual_headers != schema.loaded:
        raise ValueError(
            "The first loaded tblTCM headers do not match the Power Query output. "
            f"Expected {schema.loaded!r}; found {actual_headers!r}."
        )

    if list_object.DataBodyRange is None:
        raise ValueError("tblTCM has no template data row from which to read formulas.")

    worksheet = list_object.Parent
    result: list[FormulaColumn] = []
    for column_index in range(len(schema.loaded) + 1, expected_columns + 1):
        column = list_object.ListColumns.Item(column_index)
        first_cell = column.DataBodyRange.Cells(1, 1)
        if not bool(first_cell.HasFormula):
            raise ValueError(f"Calculated column {column.Name!r} has no formula in its first data row.")

        sheet_column = int(column.Range.Column)
        result.append(
            FormulaColumn(
                name=str(column.Name),
                formula_r1c1=str(first_cell.FormulaR1C1),
                number_format=first_cell.NumberFormat,
                column_width=float(worksheet.Columns(sheet_column).ColumnWidth),
                hidden=bool(worksheet.Columns(sheet_column).Hidden),
            )
        )

    return result


def _configure_query_table(query_table: Any, *, refresh_on_open: bool) -> None:
    """Set refresh options so the query table retains its calculated columns."""
    query_table.CommandType = XL_CMD_SQL
    query_table.PreserveFormatting = True
    query_table.PreserveColumnInfo = True
    query_table.RefreshOnFileOpen = refresh_on_open
    with suppress(Exception):
        query_table.EnableRefresh = True
    query_table.BackgroundQuery = False
    query_table.RefreshStyle = XL_INSERT_DELETE_CELLS
    query_table.RowNumbers = False
    query_table.AdjustColumnWidth = False
    query_table.RefreshPeriod = 0
    query_table.SaveData = False
    query_table.SavePassword = False


def _apply_formula_columns(
    list_object: Any, formula_columns: list[FormulaColumn], schema: tcm_schema.WorkbookSchema
) -> None:
    """Recreate calculated columns and fill formulas entirely inside Excel."""
    loaded_count = len(schema.loaded)
    expected_count = loaded_count + len(formula_columns)

    while int(list_object.ListColumns.Count) > loaded_count:
        # Remove stale formula columns; they are recreated from the captured definitions.
        list_object.ListColumns.Item(list_object.ListColumns.Count).Delete()

    for formula_column in formula_columns:
        column = list_object.ListColumns.Add()
        column.Name = formula_column.name
        body = column.DataBodyRange
        if body is None:
            raise ValueError(
                "The CSV query returned zero data rows; calculated formulas cannot be initialized."
            )

        # A single range-level COM assignment fills the whole column inside Excel.
        body.FormulaR1C1 = formula_column.formula_r1c1
        body.NumberFormat = formula_column.number_format
        if not bool(body.Cells(1, 1).HasFormula):
            raise RuntimeError(f"Formula was not restored in column {formula_column.name!r}.")

        sheet_column = int(column.Range.Column)
        worksheet = list_object.Parent
        worksheet.Columns(sheet_column).ColumnWidth = formula_column.column_width
        worksheet.Columns(sheet_column).Hidden = formula_column.hidden

    if int(list_object.ListColumns.Count) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} table columns after reconstruction; "
            f"found {list_object.ListColumns.Count}."
        )


def _integrate_into_open_workbook(
    workbook: Any,
    csv_path: str | Path,
    *,
    sheet_name: str,
    table_name: str,
    query_name: str,
    refresh_on_open: bool,
    post_refresh: PostRefresh | None = None,
    row_start: int | None = None,
    row_end: int | None = None,
    time_start: Any = None,
    time_end: Any = None,
    schema: tcm_schema.WorkbookSchema | None = None,
) -> dict[str, Any]:
    """Create or update the Power Query load in an already-open Excel workbook."""
    csv_file = Path(csv_path).expanduser().resolve()
    if not csv_file.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")
    # The workbook variant and the CSV variant must agree; otherwise the
    # positional renames would silently shift values into wrong columns.
    csv_schema = tcm_schema.schema_for_csv(csv_file)
    if schema is not None and csv_schema is not None and schema != csv_schema:
        raise ValueError(
            f"Workbook schema has {len(schema.raw)} raw columns {schema.raw!r} but CSV "
            f"{csv_file} has {len(csv_schema.raw)} {csv_schema.raw!r}; rebuild the workbook "
            "for this CSV (its P_t/columns must match)."
        )
    schema = schema or csv_schema or tcm_schema.SCHEMA_FULL

    import pythoncom

    worksheet = workbook.Worksheets.Item(sheet_name)
    list_object = _try_get_table(worksheet, table_name)
    if list_object is None:
        raise ValueError(
            f"Table {table_name!r} was not found on worksheet {sheet_name!r}. "
            "The function expects the existing TCM workbook with its calculated columns."
        )

    # Preserve the calculated formulas and their display settings before replacing
    # the ordinary table with a query-backed table.
    formula_columns = _capture_formula_columns(list_object, schema)
    table_style = list_object.TableStyle
    old_query_table = _try_get_query_table(list_object)

    if old_query_table is not None:
        connection = str(old_query_table.Connection)
        expected_location = f"Location={query_name}".casefold()
        if expected_location not in connection.casefold():
            raise ValueError(
                f"{table_name!r} is already connected to another query. "
                "Refusing to replace that connection implicitly."
            )

    m_formula = build_tcm_m_query(
        csv_file,
        row_start=row_start,
        row_end=row_end,
        time_start=time_start,
        time_end=time_end,
        schema=schema,
    )
    m_preview = build_tcm_m_query(csv_file, preview=True, schema=schema)
    _set_query_formula(workbook, query_name, m_preview)

    if old_query_table is None:
        old_range = list_object.Range
        list_object.Unlist()
        old_range.Clear()

        # A Power Query result is loaded directly into Excel as a QueryTable/ListObject;
        # CSV rows are never materialized in Python or copied through COM.
        connection_string = (
            "OLEDB;Provider=Microsoft.Mashup.OleDb.1;Data Source=$Workbook$;"
            f'Location={query_name};Extended Properties=""'
        )
        list_object = worksheet.ListObjects.Add(
            SourceType=XL_SRC_EXTERNAL,
            Source=connection_string,
            LinkSource=True,
            XlListObjectHasHeaders=XL_YES,
            Destination=worksheet.Range("A2"),
            TableStyleName=pythoncom.Missing,
        )
        list_object.DisplayName = table_name

    query_table = list_object.QueryTable
    _configure_query_table(query_table, refresh_on_open=refresh_on_open)
    query_table.CommandText = (f"SELECT * FROM [{query_name}]",)
    query_table.Refresh(False)

    # Refresh may change the number of rows. Reapply the calculated formulas to the
    # current DataBodyRange; Excel performs the fill locally without row transfers.
    list_object = query_table.ListObject
    list_object.DisplayName = table_name
    list_object.TableStyle = table_style
    _apply_formula_columns(list_object, formula_columns, schema)

    # Restore the full query definition (without refreshing) so the workbook loads
    # all requested rows when it is opened.
    _set_query_formula(workbook, query_name, m_formula)

    # Keep the workbook small: remove cached query rows. They are rebuilt from
    # the CSV the next time the workbook is opened.
    while int(list_object.ListRows.Count):
        list_object.ListRows(list_object.ListRows.Count).Delete()

    # Presentation must be restored after row deletion: Excel may adjust formulas
    # and column state while the query table shrinks.
    if post_refresh is not None:
        post_refresh(workbook, worksheet, list_object)

    result = {
        "workbook": str(workbook.FullName),
        "csv": str(csv_file),
        "query": query_name,
        "table": table_name,
        "rows": 0,
        "raw_columns": len(schema.raw),
        "loaded_columns": len(schema.loaded),
        "formula_columns": len(formula_columns),
        "refresh_on_open": refresh_on_open,
    }
    lf.debug(
        "Power Query {} -> {}.{}: {} raw + {} loaded + {} formula columns, refresh_on_open={}",
        query_name,
        sheet_name,
        table_name,
        result["raw_columns"],
        result["loaded_columns"],
        result["formula_columns"],
        refresh_on_open,
    )
    return result


def integrate_tcm_power_query(
    workbook_path: str | Path,
    csv_path: str | Path,
    *,
    sheet_name: str = "Data",
    table_name: str = "tblTCM",
    query_name: str = "qTCM",
    visible: bool = False,
    refresh_on_open: bool = True,
    post_refresh: PostRefresh | None = None,
    row_start: int | None = None,
    row_end: int | None = None,
    time_start: Any = None,
    time_end: Any = None,
    schema: tcm_schema.WorkbookSchema | None = None,
) -> dict[str, Any]:
    """Integrate a CSV Power Query directly into the existing TCM Excel Table.

    Excel opens the workbook, creates or updates the Power Query, refreshes it directly
    into the worksheet table, restores the calculated columns, and saves the workbook.
    The CSV data is processed by Excel/Power Query and is never copied into Python.

    Requires Windows, desktop Excel 2016 or later, and ``pywin32``.

    :param workbook_path: Path to the existing TCM XLSX workbook.
    :param csv_path: Path to the source TXT/CSV file.
    :param sheet_name: Worksheet containing ``tblTCM``.
    :param table_name: Name of the TCM Excel Table.
    :param query_name: Name assigned to the Power Query.
    :param visible: Show Excel while the integration runs.
    :param refresh_on_open: Reload the CSV whenever the workbook is opened.
    :param post_refresh: Optional workbook-specific presentation callback.
    :returns: Workbook, query, table, and column-count details.
    """
    workbook_file = Path(workbook_path).expanduser().resolve()
    csv_file = Path(csv_path).expanduser().resolve()
    if not workbook_file.is_file():
        raise FileNotFoundError(f"Workbook not found: {workbook_file}")
    if not csv_file.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")

    try:
        import pythoncom
        import win32com.client
    except ImportError as exc:
        raise RuntimeError(
            "Excel automation requires pywin32. Install it with: python -m pip install pywin32"
        ) from exc

    lf.debug(
        "Integrating Power Query into {} from {} (rows={}:{}, time={}:{}, refresh_on_open={})",
        workbook_file,
        csv_file,
        row_start,
        row_end,
        time_start,
        time_end,
        refresh_on_open,
    )
    pythoncom.CoInitialize()
    excel = None
    workbook = None
    saved = False
    try:
        excel = win32com.client.DispatchEx("Excel.Application")
        excel.Visible = visible
        excel.DisplayAlerts = False
        excel.ScreenUpdating = False
        excel.AskToUpdateLinks = False

        workbook = excel.Workbooks.Open(
            Filename=str(workbook_file),
            UpdateLinks=0,
            ReadOnly=False,
            AddToMru=False,
        )
        if bool(workbook.ReadOnly):
            raise PermissionError(
                f"Excel opened the workbook read-only: {workbook_file}. "
                "Close other instances using the file and retry."
            )

        result = _integrate_into_open_workbook(
            workbook,
            csv_file,
            sheet_name=sheet_name,
            table_name=table_name,
            query_name=query_name,
            refresh_on_open=refresh_on_open,
            post_refresh=post_refresh,
            row_start=row_start,
            row_end=row_end,
            time_start=time_start,
            time_end=time_end,
            schema=schema,
        )
        workbook.Save()
        saved = True
        return result
    finally:
        try:
            if workbook is not None:
                workbook.Close(SaveChanges=saved)
        finally:
            try:
                if excel is not None:
                    excel.ScreenUpdating = True
                    excel.DisplayAlerts = True
                    excel.Quit()
            finally:
                pythoncom.CoUninitialize()
