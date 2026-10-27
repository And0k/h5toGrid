# Veusz plugins: pattern loader

Authoritative integration contract: [`docs/vsz_contract.md`](../../../docs/vsz_contract.md)
(name syntax, builtin bridge, exec policy, drawer chain, module map).

This tool selects data files, determines which data parts to load, and defines how to display them in Veusz based on file path/name and data files. When a user opens a .vsz file containing only commands that call `vsz_loader.py`, the loader takes control of the execution logic.

## Usage

1. Copy the 449-byte file `scripts\231229_2201@i91.vsz` to a directory containing your data (or in a subdirectory with special name - see Directory Navigation Keywords) that allows data discovery. Rename this file like `{yymmdd_HHMM}@{device_ids}.vsz` to enable the system to find data in known formats named according to known devices.
2. Open (run) your correctly named 449-byte .vsz file with Veusz (or for debugging: run `vsz_loader.py` with the full path as an argument).

## How It Works

The system operates by parsing the .vsz filename to extract time range and device information. The `vsz_loader.py` module uses this information to locate and load appropriate data files (HDF5, CSV, NetCDF) with the correct time range and parameters. The data is then visualized using Veusz with the help of supporting modules like `vsz_drawer.py`, which creates graphs and plots.

## Configuration

Users can overwrite `vsz_loader.py`, or the modules it uses (like `vsz_drawer_cfg.py` for configuration and `vsz_drawer.py` for visualization) to achieve specific program behavior in different directories.

## Directory Structure and Special Keywords

The system uses special directory names and structure patterns to determine data processing behavior:

### Special Directory Names and Their Effects

- **`_raw`**: When present in the path hierarchy, the system prioritizes raw data loading and changes search behavior to locate raw data files in `_raw` subdirectories
- **`inclinometer`**: Directories with this name trigger specific TCM (inclinometer) data processing logic
- **`txt`**: Directories with `txt` in their name modify the data source search logic to try load text-based data
- **`vsz`**: Directories with `vsz` in their name affect search parent logic for locating data files
- **`meteo/ECMWF`**: Directories with these names are specifically searched for meteorological data files
- **`processed` and `raw`**: These directory names may be used to distinguish between different processing states of data files

### Directory Navigation Keywords "{..}vsz({parameters})"
- **`vsz` prefix**: Indicates that data files for *.vsz files inside are on same level as the `vsz*` dir itself
- **`..vsz` prefix**: Indicates the number of parent directory levels to navigate up when searching for data files (e.g., `..vsz` means to look one level up)
- **`vsz({dir})` pattern**: Points to a sibling directory named `{dir}` where data files are located
- **`vsz(dir={dir})` pattern**: Alternative syntax for specifying the data directory location

### Recommended Directory Structure

The system works best with a structured directory layout. Example:

```
project_root/
└── 230825_Kulikovo@ADCP,ADV,i,tr/          # Date and location data
    ├── raw/                                  # Raw data files directory (special keyword)
    ├── processed.h5                         # data file/database
    ├── inclinometer/                        # Inclinometer data (special keyword)
    │   ├── info_devices.json               # Device configuration
    │   └── vsz/                            # .vsz files per time range
    │       ├── 230830_0000-10_1200@windECMWF.vsz    # Load 10 days of wind searching its data in meteo/ECMWF
    │       └── 230830_0000@i91.vsz         # Load single day for inclinometer i91 from processed.h5
    ├── meteo/                               # Meteorological data (special keyword)
    │   └── ECMWF/                          # ECMWF NetCDF files
    │       └── area(54.75-55.0N,20.25-20.5E)/
```

## .vsz File Naming Patterns & Device Parsing

### File Naming Structure
The .vsz filename structure `{yymmdd_HHMM}@{device_ids}.vsz` enables automated data discovery:

- **Date and time**: `{yymmdd_HHMM}` specifies when the data collection started (YYMMDD for year-month-day, HHMM for hour-minute)
- **Device identifiers**: `{device_ids}` specifies which devices to load data for
- **Time ranges**: Use `{start_time}-{end_time}` for ranges (e.g., `230830_0000-10_1200` for a 10-day period)
- **Duration**: Use `dt=duration` to specify duration from a start time (e.g., `230830_0000dt=1h` for 1 hour)

### Device Name Parsing Rules
- Underscores after "i" or zeros before first other number are not considered significant:
  - `i_b27` → `ib27`
  - `i_p06` → `ip06`
  - `i_03` → `i03`
  - `i_p06` → `ip6`
- Complex patterns:
  - Semicolon-separated groups: `i3,4,15,19,37,38;ib27-30,ip6.vsz` - separates different device groups
  - Range (numeric only) expansion: `27-30` → `["27", "28", "29", "30"]`
  - Parentheses support: `i(38,37,59,60,58)` → `i38,i37,i59,i60,i58`
  `i(38,37);ip(5,6);ib(27,28)` - supports mixed prefixes with parentheses

## Key `vsz_loader` Functions

- get_info_from_filename - extracts time range and device information from the basename of the .vsz file
- veusz_load_hdf5 - loads HDF5 data to Veusz based on specified time range and device IDs
- veusz_load_hdf5_tcm_raw - loads raw TCM (inclinometer) data from HDF5 files
- veusz_load_hdf5_ctd_profile - loads CTD profile data from HDF5 files
- veusz_load_hdf5_ecmwf - loads ECMWF meteorological data from NetCDF files
- veusz_load_hdf5_cmems - loads CMEMS oceanographic data from NetCDF files
- veusz_load_csv_gmx500 - loads GMX 500 data from CSV files
- veusz_load_csv_ecmwf - loads ECMWF data from CSV files
- vsz_draw_init_tcm (`prepare_draw_tcm`) - prepares processed TCM data for visualization; drawer-facing `DISPdevices_info` stores the already-extracted `cus.DISPdevice_info` dicts natively (`p, b, d, s, c, r, t, T`) via `build_disp_devices_info` (no raw-meta re-extraction, no array round-trip); `metadata.device_height_above_bottom` recovers `bd` where drawers need it
- metadata.load_file_meta - loads device arrays from `info_devices.yaml`/`.json` (flat lists or nested station dicts collapsed to one list per device)
- metadata.extract_devices_info - maps requested probe ids to labelled dicts via `_meta_array_to_dict`
- metadata._meta_array_to_dict - converts a flat device array (up to 11 elements: `p, b, bd, s, lat, lon, time_st, time_en, burst_dt, bursts_t, comment`) to `p,b,d,s,c,r,t,T`; trailing comment and further extras are ignored, `?, -, "", ~` map to None
- metadata.get_path_in_parents - searches for specified file in parent directories
- vsz_loader.get_fun_load_end_ext - determines the appropriate loading function based on device type and file extension
- vsz_loader.exec_document - executes a Veusz-native ``~drawer@*.vsz`` document in loader globals
- vsz_names.get_info_from_filename - parses stub name into time range, devices, decimation
- vsz_names.parse_parent - parses defaults from the `vsz*` parent folder name
- vsz_names.add_months - adds months to a numpy datetime64 object
- vsz_names.re_dt - name-syntax duration expression (shared with `tcm/vsz_gen` stub generation)
- vsz_load.search_time_range_indexes - finds time range indexes for data slicing
- vsz_func.filt.bool2ranges - converts boolean array to ranges ignoring short intervals between (single source; `vsz_load` copy removed)
- vsz_loader.zone_to_seconds_offset - converts time zone string to seconds offset
- vsz_draw_init_tcm.bins_from_proc_nc - `{prefix: bin_s}` from `{type}_bin{N}s` groups found in the processed file (default `cfg.bins` follows the file)
- vsz_ctx.veusz_bridge - captures Veusz builtins once (`vsz_ctx.Custom` writes Custom Definitions through it)

## `vsz_loader` Dependent Modules

- vsz_drawer - visualization module for creating plots and graphs in Veusz (document layer — see contract §4; settings guide: contract §7)
- vsz_drawer_cfg - configuration module for drawer parameters and settings (document layer — see contract §7: run order, `cfg.bins` pipeline, width scale, vector bins, tunables)
- vsz_func - support **package** (`misc`, `dt`, `colors`, `num`, `filt`, `save`, `sea`); Veusz expressions keep `vf.*` names
- vsz_load - loader **package** (`core`, `tcm`, `meteo`, `other`; was `vsz_add_data.py`)
- vsz_ctx - the only injection point: `veusz_bridge()` + `Custom` + shared `NaT`
- vsz_names - stub/folder name syntax (`get_info_from_filename`, `parse_parent`)

## Data Format Support

The system supports various data formats and loading mechanisms:

- **HDF5 files**: For various instruments (TCM, CTD, navigation), includes some **NetCDF files**: For meteorological data (ECMWF, CMEMS)
- **CSV files**: For specific instruments (GMX500)
- **Configurable Visualization**: Uses vsz_drawer and vsz_drawer_cfg to create customizable plots and graphs

## Potential Issues and Areas for Improvement

1. **Missing Error Handling**: Some functions may fail unexpectedly when data is missing or in unexpected formats. Better error handling and fallback mechanisms are needed. `vsz_names.parse_parent` already ignores unparseable folder defaults instead of crashing.

2. **Hardcoded Values**: `cfg.bins` default now follows the `{type}_bin{N}s` groups found in the processed file (`vsz_draw_init_tcm.bins_from_proc_nc`); drawer stylesheet repetitions remain a candidate for data-driven `Set` loops.

3. **Type Handling**: The system handles different device types (i, w, tr, ECMWF, CMEMS) with complex string manipulations that could be simplified with proper data structures.

4. **Data Validation**: Limited validation of input data which could lead to processing failures with unexpected data formats.

5. **Numpy Array Handling**: There are instances where numpy arrays are used where scalars are expected, causing deprecation warnings. These need to be fixed.

6. **Path Handling**: The system assumes specific directory structures which might not be present in all environments.

7. **Custom Definitions Integration**: Custom Definitions are now written exclusively through `vsz_ctx.Custom` after `veusz_bridge()`; GUI documents still need the Veusz execution context (see contract §3).

8. **Incomplete File Loading**: `load_adv_sontek` is not implemented — `vsz_loader` raises `NotImplementedError` for ADV probes instead of an `AttributeError`.

9. **Coordinate Logic**: The logic for finding the nearest meteorological data based on coordinates could be more robust.

10. **Decimation Logic**: Slicing stride `d{N}` comes from the stub name (`get_info_from_filename`) and is threaded through `ImportFile*` calls; `vsz_load` loaders call them as `ctx.ImportFile*`.

11. **Drawer conversion** (`vsz_drawer.py` / `vsz_drawer_2d.py` / `vsz_drawer_cfg.py` → normal imports with `run(ctx)`, ~1500 bare builtin call sites) is the remaining exec-path work; regression guard is `tests/test_vsz_ctx.py::TestNoBareBuiltinsInPyModules`.

# Format to load metadata (from files named `info_devices.json`)

(mostly used for inclinometers)

```json
{
№ прибора: [
  точка,
  глубина моря,
  глубина прибора от дна,
  символ модификации-конструкции,
  координаты (широта, долгота),

  ],
...
}
```
символ модификации-конструкции инклинометра:
o	⯯ – отрицательной плавучести (с наиболее широким диапазоном)
o	⯭ – положительной плавучести, с широким диапазоном (с большим поплавком)
o	⭡ – положительной плавучести, с узким диапазоном измеряемой скорости течения
