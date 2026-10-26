"""Device metadata helpers.

Re-exports :func:`get_path_in_parents`, :func:`load_file_meta`, and
:func:`extract_devices_info` from :mod:`veusz_helpers.common.metadata`.
"""

from data_layout import ancestors as dla

from veusz_helpers.common.metadata import (
    extract_devices_info,
    load_file_meta,
)

get_path_in_parents = dla.get_path_in_parents

__all__ = [
    "extract_devices_info",
    "get_path_in_parents",
    "load_file_meta",
]
