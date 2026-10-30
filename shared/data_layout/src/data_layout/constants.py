"""Canonical directory names and roles.

Directory values keep their original case. Matching is case-insensitive, so
role sets are stored in lowercase and helpers lowercase names before lookup.
"""

from __future__ import annotations

from dataclasses import dataclass

# TCM / meta_finder / veusz_helpers markers
raw_dir = "_raw"
text_output_dir = "text_output"
cfg_proc_dir = "cfg_proc"

# CTD current-standard markers
ctd_type_dir = "CTD"
ctd_binary_raw_dir = "RAW"
ctd_exported_dir = "Exported"
ctd_clear_dir = "Clear"
ctd_separate_stations_dir = "separate_stations"
incoming_dir = "_incoming"

# meta_finder info-device files
info_devices_yaml = "info_devices.yaml"
info_devices_json = "info_devices.json"
info_devices_meta = "info_devices@meta_finder.yaml"
info_devices_search_names = (info_devices_yaml, info_devices_json)
info_devices_all_names = (info_devices_meta, *info_devices_search_names)

# Cruise discovery glob (fnmatch)
dated_dir_glob = "[0-9][0-9][0-9][0-9][0-9][0-9]*"

# Canonical extension sets (single source of truth for binary discovery)
text_exts = frozenset({".txt", ".tsv", ".csv"})
hdf5_exts = frozenset({".h5", ".hdf5", ".mat"})
nc_exts = frozenset({".nc"})
binary_exts = hdf5_exts | nc_exts
archive_exts = frozenset({".zip", ".7z"})

# TCM DB suffix names
TCM_DB_SUFFIX_RAW = "raw"
TCM_DB_SUFFIX_PROC_NOAVG = "proc_noAvg"
TCM_DB_SUFFIX_PROC_AVG = "proc_Avg"
TCM_DB_SUFFIX_PROC = "proc"

# Case-insensitive role sets (names are lowercased by helpers before lookup)
raw_dir_names = frozenset({raw_dir.lower()})
binary_raw_dir_names = frozenset({ctd_binary_raw_dir.lower()})
exported_dir_names = frozenset({ctd_exported_dir.lower()})
processed_dir_names = frozenset({text_output_dir.lower(), ctd_clear_dir.lower()})
device_wrapper_dir_names = frozenset(
    {
        raw_dir.lower(),
        ctd_binary_raw_dir.lower(),
        ctd_exported_dir.lower(),
        text_output_dir.lower(),
        ctd_clear_dir.lower(),
        ctd_separate_stations_dir.lower(),
    }
)
wrapper_fragments = ("vsz", "txt")
ctd_probe_type_dir = ctd_type_dir  # alias for readability in CTD consumers


@dataclass(frozen=True)
class DirectoryRole:
    """Small role descriptor for documentation and tests."""

    name: str
    kind: str
