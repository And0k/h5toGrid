# Input and Output Parameter Reference

Brief definitions of every channel the time plot legend can show: the raw input
columns of the instrument data and the values computed from them (live
calculation) or read back from the persisted processed output.  Hovering a
channel checkbox in the legend prints its definition in the status bar, with the
legend hint below it.  Full descriptions: [velocity computation](../methodology/velocity.md),
[pressure computation](../methodology/pressure.md), [I/O formats](io_formats.md),
[configuration reference](config_reference.md).

## `channels` — Plot channels and input columns

One row per legend name; the source selector decides whether the raw input
column or its computed counterpart is shown.  Exported column names that differ
from the legend label are given in parentheses.

| Parameter | Definition |
|-----------|------------|
| `Ax` | Accelerometer X-axis reading: raw ADC counts from the input file. |
| `Ay` | Accelerometer Y-axis reading: raw ADC counts. |
| `Az` | Accelerometer Z-axis reading: raw ADC counts. |
| `Mx` | Magnetometer X-axis reading: raw ADC counts. |
| `My` | Magnetometer Y-axis reading: raw ADC counts. |
| `Mz` | Magnetometer Z-axis reading: raw ADC counts. |
| `P_counts` | Raw pressure-sensor counts (pressure probes): input `u` of the `P_t` polynomial. |
| `Temp` | Instrument temperature, °C (optional column): input `t` of `P_t` when `TempP` is absent. |
| `TempP` | Pressure-sensor temperature (legacy `TP`/`TemprPress`): input `t` of `P_t`; raw archive only, not in processed outputs. |
| `Battery` | Battery voltage (optional column); raw archive only, not in processed outputs. |
| `Gx` | Calibrated gravity X component `Gx`, g: row of `Rz·Ag·(Axyz − Cg)`. |
| `Gy` | Calibrated gravity Y component `Gy`, g. |
| `Gz - 1` | Calibrated gravity Z minus 1 g (`Gz − 1`): deviation from the vertical reference. |
| `Hx` | Calibrated magnetic-field X component `Hx`: row of `Rz·Ah·(Mxyz − Ch)`. |
| `Hy` | Calibrated magnetic-field Y component `Hy`. |
| `Hz` | Calibrated magnetic-field Z component `Hz`. |
| `G - 1` | Gravity deviation `∥G∥ − 1`, g; beyond `processing.nan_out.max.g_minus_1` → NaN. |
| `θ` | Tilt angle from vertical, ° ([Marsh formula](../methodology/velocity.md#tilt-and-azimuth)). |
| `V` | Speed magnitude from `kVabs` ([load function](../methodology/velocity.md#speed-magnitude)); equals `hypot(v, u)`. |
| `Ψ` | Flow direction ψ, ° clockwise from north (where the flow goes) with `azimuth_shift_deg`; exported as `Vdir`. |
| `v` | North velocity component, m/s (exported as `v`). |
| `u` | East velocity component, m/s (exported as `u`). |
| `P` | Pressure computed from the input columns `P_counts` and `TempP` (or `Temp` when `TempP` is absent) with the 2-D `P_t` polynomial (exported as `Pressure`). |
| `T` | Temperature computed from the input `Temp` column by the `PTemp` linear correction (with `[0, 1]` it coincides with `Temp`). |
| `Tp` | Pressure-sensor temperature for its compensation, computed from the input `TempP` column by the same `PTemp` correction (with `[0, 1]` it coincides with `TempP`). |
