"""Base instrument specification protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from csv_io.formats import ColumnFormats


class InstrumentSpec(Protocol):
    """Contract shared by discovery, metadata extraction and CSV loading."""

    column_formats: ColumnFormats

    def parse_name(self, name: str) -> dict[str, str] | None: ...

    def probe_from_name(self, name: str) -> tuple[str, int] | None: ...

    def mod_name(self, file_in: str | Path, add_prefix: str = "", parse: bool = True): ...

    def format_parts_select(self, text_type: str) -> list[str]: ...

    def loaded_row(self, frame: Any, cfg_in: Any) -> Any: ...
