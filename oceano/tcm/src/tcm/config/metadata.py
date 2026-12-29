"""Device deployment metadata document (``info_devices.yaml`` editor model).

A separate sidecar document with its own lifecycle, not a run parameter: one
interval per deployment, rendered as the flat paired rows of
:data:`tcm._meta_pairs.PAIRS`, with optional ``setup`` nesting for multi-interval
device entries.  Storage stays the 11-array of
:mod:`meta_finder.io_info_files`; this model only names its slots.

Reference: ``docs/reference/config_reference.md`` (``metadata`` section).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: Slots of one ``info_devices.yaml`` record, in storage order (``time_range`` spans two).
_META_SLOTS = (
    "point",
    "sea_depth",
    "h_above",
    "symbol",
    "lat",
    "lon",
    "time_range",
    "burst_dt",
    "bursts_t",
    "comment",
)
_N_META = 11  # through comment


@dataclass
class MetadataInterval:
    """One deployment interval: the 11-array slots, paired for display."""

    #: ``setup`` node number / ``info_devices.yaml`` station key.
    station: int = 0
    #: Raw 11-array (storage unchanged; shorter tails are legal).
    values: list[Any] = field(default_factory=list)

    @property
    def time_range(self) -> list[Any]:
        """``[start, end]`` deployment edges (indices 6, 7)."""
        padded = [*self.values, *([None] * (_N_META - len(self.values)))]
        return padded[6:8]

    def to_display(self) -> dict[str, list[str]]:
        """Paired label → cell texts via :func:`tcm._meta_pairs.to_display`."""
        from tcm import _meta_pairs

        return _meta_pairs.to_display(self.values)

    def to_storage(self, paired: dict[str, list[str]]) -> list[Any]:
        """Paired cell texts → 11-array via :func:`tcm._meta_pairs.to_storage`."""
        from tcm import _meta_pairs

        return _meta_pairs.to_storage(paired, base=list(self.values))


@dataclass
class MetadataDocument:
    """``info_devices.yaml`` editor model: device-file path plus ordered intervals."""

    #: Save target of the metadata on Run (defaults to the loaded file).
    path: str | None = None
    intervals: list[MetadataInterval] = field(default_factory=list)

    @classmethod
    def from_groups(cls, groups: list[list[Any]] | list[Any] | None) -> MetadataDocument:
        """Build from the GUI/scan shapes: single 11-array or ``[[num, arr], …]`` groups."""
        if not groups:
            return cls()
        if (
            isinstance(groups[0], (list, tuple))
            and len(groups[0]) == 2
            and isinstance(groups[0][1], (list, tuple))
        ):
            intervals = [MetadataInterval(int(num), list(arr)) for num, arr in groups]
        else:
            intervals = [MetadataInterval(0, list(groups))]
        return cls(intervals=intervals)

    def to_groups(self) -> list[list[Any]]:
        """``[[station, 11-array], …]`` for the existing GUI write-back contract."""
        return [[it.station, list(it.values)] for it in self.intervals]
