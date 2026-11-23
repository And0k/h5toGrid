# Excel Calculator Workbook

`tcm_gui.make_xsls_calculator` builds an XLSX workbook that repeats the TCM
velocity and pressure calculations with Excel formulas. The workbook has the
same input columns as the raw TCM text file, all intermediate formulas, and a
README sheet with the calculation sequence and variable glossary.

## Fast path: Power Query loads data on open

When `--csv` is given, the default is a Power Query connection. The CSV is not
copied into the XLSX; Excel reads it when the workbook opens, so the file stays
small and the command returns quickly.

```powershell
pixi run -e default python -m tcm_gui.make_xsls_calculator `
  -o "$HOME\Downloads\ip05.xlsx" `
  --csv "B:\WorkData\experiment\inclinometer\260624@ip05-Press\_raw\@i_p5-zeroing(tube).TXT" `
  --russian
```

- `--power-query` is accepted explicitly but is already the default with `--csv`.
- `--rows 100:500` limits the loaded measurement rows; use it for samples.
- Power Query drops rows whose numeric fields or calendar components cannot be
  parsed, so repeated firmware header blocks and corrupt lines do not abort the
  refresh.
- The workbook needs desktop Excel and `pywin32` on the build machine.
- Excel may ask to enable data connections on first open.

## Slow path: embedding rows

`--embed` writes every CSV row into the XLSX. This is intended only for small
samples or for environments without Excel automation. It is very slow and
memory-hungry even for a few-megabyte file because every row and every
calculated-cell formula is written by `openpyxl`.

```powershell
pixi run -e default python -m tcm_gui.make_xsls_calculator `
  -o sample.xlsx --csv data.TXT --rows 1:200 --embed
```

Without `--csv`, the command creates an empty template with one formula row;
paste measurement rows into `Data!A3:P`.

## Output column order

`Data!A:P` keeps the 16 raw input columns. Power Query (or the embedded
fallback) adds `DateTime` computed from `Year..Second`; calculated
intermediates occupy `Data!R:AG` and stay hidden in calculation order. Visible
outputs follow in `Data!AH:AO`:

```text
inclination, Pressure, Vabs, Vdir, v, u, QC, QC_detail
```

`DateTime` is the loaded column `Q`. This keeps every formula dependent only
on earlier columns. The TCM TSV order is `Time, v, u, inclination, Temp,
Pressure, Vabs, Vdir`; `Temp` remains the raw input column `N` in the
workbook. See the authoritative
[Column order contract](../reference/config_tuning.md#column-order).

## Loading a time range

Power Query can load a contiguous time window from a chronologically sorted
CSV/TXT file:

```powershell
pixi run -e default python -m tcm_gui.make_xsls_calculator `
  -o "$HOME\Downloads\ip05.xlsx" `
  --csv "B:\WorkData\...\@i_p5.TXT" `
  --time-start "2026-06-24T12:00:00" --time-end "2026-06-24T14:00:00" `
  --russian
```

`--time-start` is inclusive and `--time-end` is exclusive. `--rows` /
`--row-start` / `--row-end` still select by measurement-row number. The GUI
export uses `input.time_ranges[[0], [-1]]` for the same window.

## Coefficients and language

`-c/--coefficients` selects the coefficient YAML (default:
`src/tcm/cfg/coef/yaml_export/incl_p01.yaml`). `--russian` and `--english`
switch sheet headings and descriptions; without either, the language follows
the system locale.

Coefficient loading matches the run-config `input.coefs` structure; see
[Configuration Reference](../reference/config_reference.md). Velocity and
pressure formulas follow the
[velocity computation](../methodology/velocity.md) and
[pressure computation](../methodology/pressure.md) pages.

Source: [`make_xsls_calculator.py`](../../src/tcm_gui/make_xsls_calculator.py).
