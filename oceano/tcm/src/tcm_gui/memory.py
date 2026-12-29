"""RAM checks for the bounded persisted-output plot source.

Loading the processed noAvg output must never turn an otherwise successful Run
or a normal pan into an out-of-memory event.  This module only reports available
physical memory and compares a conservative window estimate with the configured
reserve; it does not allocate buffers.
"""

from __future__ import annotations

import ctypes
import sys

_BYTES_PER_FLOAT = 8
_OUTPUT_SAFETY = 3  # pandas/xarray temporaries around each materialised chunk
_MB = 1024**2


def mb_to_bytes(value: float) -> int:
    """Convert megabytes to bytes for config-driven RAM reserves."""
    return int(value) * _MB


def available_ram_bytes() -> int | None:
    """Return available physical RAM in bytes, or ``None`` when unknown."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001, S110 - optional package / restricted process
        pass
    if sys.platform == "win32":
        try:
            return _windows_available_ram()
        except Exception:  # noqa: BLE001 - API unavailable
            return None
    return None


def _windows_available_ram() -> int:
    """Windows fallback through ``GlobalMemoryStatusEx``."""

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return int(status.ullAvailPhys)


def estimate_output_bytes(page_rows: int, n_channels: int) -> int:
    """Conservative bytes needed for one output window plus temporaries."""
    return max(0, int(page_rows)) * max(1, int(n_channels)) * _BYTES_PER_FLOAT * _OUTPUT_SAFETY


def check_budget(
    required_bytes: int,
    min_free_bytes: int,
    *,
    force: bool = False,
) -> tuple[bool, str]:
    """Return ``(allowed, reason)`` for one output-source request.

    ``force`` is the explicit ``control.plot.run_overlay: on`` choice: it
    bypasses the guard but still lets the caller log a warning.
    """
    if force:
        return True, "forced by control.plot.run_overlay=on"
    available = available_ram_bytes()
    if available is None:
        return False, "available RAM is unknown"
    need = max(0, int(required_bytes)) + max(0, int(min_free_bytes))
    if available < need:
        return False, (
            f"needs {need / _MB:.0f} MB (window {required_bytes / _MB:.0f} MB + "
            f"reserve {min_free_bytes / _MB:.0f} MB), available {available / _MB:.0f} MB"
        )
    return True, ""
