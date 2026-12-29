"""Combine-disabled warning fg on the config sheet's output rows.

Regresses full mode showing thin YAMLs auto-saved in simplified mode without
any signal that combined output (``.proc.nc`` / combined TSV) is disabled —
``write.nc.db_path`` / ``write.nc.avg_db_path`` / ``processing.binning.dt_bins``
rows must tint with the shared ``sheet_warning`` fg while the live values mirror
one of the :func:`tcm.processing._combine_probes` skip guards.
"""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import tcm_gui.sheet as sheet_mod
from tcm import _constants
from tcm_gui import theme
from tcm_gui._i18n import STRINGS as _S
from tcm_gui._i18n import fmt_status
from tcm_gui.sheet import ConfigSheet


class _EmitLog(logging.Handler):
    """Rendered-record capture at emit time.

    ``LoggingStyleAdapter`` logs a SHARED ``Message`` singleton — every later
    call on the same adapter rewrites ``fmt``/``args`` of already-emitted
    records, so deferred readers (pytest caplog) see only the last message.
    Rendering in ``emit`` freezes the record's own content.
    """

    def __init__(self) -> None:
        super().__init__(level=0)
        self.texts: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        # Message holds loguru-{} fmt/args; plain records render %-style
        self.texts.append(
            record.msg.fmt.format(*record.msg.args) if hasattr(record.msg, "fmt") else record.getMessage()
        )


@pytest.fixture
def tint_log() -> list[str]:
    """Rendered ``tcm_gui.sheet.tint`` log texts for the current test."""
    lg = logging.getLogger("tcm_gui.sheet.tint")
    handler = _EmitLog()
    old = lg.level
    lg.addHandler(handler)
    lg.setLevel(logging.DEBUG)
    yield handler.texts
    lg.removeHandler(handler)
    lg.setLevel(old)


_DB, _AVG, _BINS = "write.nc.db_path", "write.nc.avg_db_path", "processing.binning.dt_bins"
_META = {
    "db": {"path": _DB, "type": "scalar"},
    "avg": {"path": _AVG, "type": "scalar"},
    "bins": {"path": _BINS, "max_col": 2},
}
_ROWS = {"db": 3, "avg": 4, "bins": 5}


def _sheet(values: dict[str, tuple[Any, ...]], cfg: dict | None = None) -> ConfigSheet:
    """Headless ConfigSheet stub with the three ``out`` rows and their cell strings."""
    with patch.object(sheet_mod, "Sheet"):
        cs = ConfigSheet.__new__(ConfigSheet)
    cs.sh = MagicMock()
    cs._meta = dict(_META)
    cs._int_row_of = dict(_ROWS)  # cached row map — _row_map() returns it verbatim
    cs.sh.item.side_effect = lambda iid: {"values": values[iid]}
    cs._nv = 6
    cs._fg_default = "#000000"
    cs._cfg = cfg or {}
    return cs


def _reason(key: str) -> str:
    """Localized ``unset`` reason for a specific ``out`` row."""
    return fmt_status(_S["sheet.combine.unset"], key=key)


def _fg_calls(cs) -> dict[tuple[int, int], str]:
    """row,col → fg of every highlight_cells call made by the tint application."""
    return {
        (kw["row"], kw["column"]): kw["fg"] for kw in (c.kwargs for c in cs.sh.highlight_cells.call_args_list)
    }


class TestApplyCombineTint:
    """Warning on combine-disabling values; back to default/gray when enabled."""

    def test_all_disabled_warns_and_logs(self, tint_log):
        """Simplified-mode carry-over (db unset, dt_bins [0]) tints only the bins row.

        With no positive bins the run cannot need the NC paths, so their
        ``None``-by-context carries no warning — the bins row speaks alone.
        """
        cs = _sheet({"db": ("",), "avg": ("",), "bins": ("0", "")})
        cs._apply_combine_tint()

        calls = _fg_calls(cs)
        warned = {k for k, v in calls.items() if v == theme.TAG_COLORS["warning"]}
        assert warned == {(5, 0), (5, 1)}, f"only the bins row must warn, got {calls!r}"
        logged = [t for t in tint_log if "Combine disabled" in t]
        assert any(_S["sheet.combine.no_bins"] in t for t in logged), (
            f"bins reason must reach the log once per tint, got {logged!r}"
        )
        assert not any(_reason(_DB) in t or _reason(_AVG) in t for t in logged), (
            f"context-None paths must not warn, got {logged!r}"
        )

    def test_pre_scan_empty_paths_are_default_not_warning(self, tint_log):
        """Before Scan no generated path is resolvable — empty is the expected default."""
        cfg = {"raw": {}, "processing": {"binning": {"dt_bins": [0, 600]}}}
        cs = _sheet({"db": ("",), "avg": ("",), "bins": ("0", "600")}, cfg=cfg)

        assert cs._combine_detail() == "", "pre-Scan empty paths must carry no warning reason"
        cs._apply_combine_tint()

        calls = _fg_calls(cs)
        assert all(fg != theme.TAG_COLORS["warning"] for fg in calls.values()), (
            f"pre-Scan defaults must stay normal, got {calls!r}"
        )
        assert not any("Combine disabled" in t for t in tint_log), (
            f"pre-Scan defaults must not log a combine warning, got {tint_log!r}"
        )

    @pytest.mark.skipif(not _constants.H5_AVAILABLE, reason="h5-only needed-path warning semantics")
    def test_needed_but_unset_warns(self, tint_log, tmp_path):
        """Positive bins with a known data path warn on cleared path rows."""
        cfg = {
            "raw": {"path": str(tmp_path / "_raw" / "dummy.txt")},
            "processing": {"binning": {"dt_bins": [0, 600]}},
        }
        cs = _sheet({"db": ("",), "avg": ("",), "bins": ("0", "600")}, cfg=cfg)
        cs._apply_combine_tint()

        calls = _fg_calls(cs)
        assert calls[(3, 0)] == theme.TAG_COLORS["warning"], f"db row must warn, got {calls!r}"
        assert calls[(4, 0)] == theme.TAG_COLORS["warning"], f"avg row must warn, got {calls!r}"
        logged = [t for t in tint_log if "Combine disabled" in t]
        assert any(_reason(_DB) in t and _reason(_AVG) in t for t in logged), (
            f"needed-but-unset paths must reach the log, got {logged!r}"
        )

    @pytest.mark.skipif(not _constants.H5_AVAILABLE, reason="h5-only needed-path warning semantics")
    def test_enabled_rows_repainted_defaults(self):
        """Enabled values never warn; at-default cells keep (or regain) gray."""
        cs = _sheet({"db": ("D:/x.proc.nc",), "avg": ("D:/x.proc_Avg.nc",), "bins": ("0", "600")})
        cs._apply_combine_tint()

        calls = _fg_calls(cs)
        assert all(fg != theme.TAG_COLORS["warning"] for fg in calls.values()), (
            f"enabled rows must carry no warning fg, got {calls!r}"
        )
        # db/avg have empty-string dataclass defaults but non-empty values → normal fg
        assert calls[(3, 0)] == cs._fg_default and calls[(4, 0)] == cs._fg_default, (
            f"enabled non-default cells restore normal fg, got {calls!r}"
        )
        # dt_bins col 0 ("0") equals the dataclass default list head → gray
        assert calls[(5, 0)] == theme.CELL_DEFAULT_VAL_FG, (
            f"enabled at-default dt_bins cell returns to gray, got {calls!r}"
        )

    def test_noh5_empty_ok_filled_unused_warns(self, monkeypatch, tint_log):
        """noh5: empty hdf5 paths are fine; a filled leftover path warns as unused."""
        monkeypatch.setattr(_constants, "H5_AVAILABLE", False)
        cs = _sheet({"db": ("D:/x.proc.nc",), "avg": ("",), "bins": ("0", "600")})
        cs._apply_combine_tint()

        calls = _fg_calls(cs)
        assert calls[(3, 0)] == theme.TAG_COLORS["warning"], f"filled hdf5 path must warn, got {calls!r}"
        assert calls[(4, 0)] == cs._fg_default, f"empty hdf5 path must stay normal, got {calls!r}"
        logged = [t for t in tint_log if "Combine disabled" in t]
        assert any(fmt_status(_S["sheet.combine.unused"], key=_DB) in t for t in logged), logged
        assert not any(_AVG in t for t in logged), logged

    def test_rows_absent_noop(self):
        """Sheet without the ``out`` section (simplified mode) does nothing."""
        cs = _sheet({})
        cs._meta = {}
        cs._int_row_of = {}
        cs._apply_combine_tint()

        assert not cs.sh.highlight_cells.called, "absent rows must not produce highlight calls"
