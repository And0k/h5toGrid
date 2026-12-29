"""INFO log records for every ``_combine_probes`` outcome — skip reason, start target, completion.

Regresses a GUI-visible silence: after the ``Combining N probes`` stage record
an unconfigured ``write.nc.db_path``, no positive ``processing.binning.dt_bins``
(noAvg-only from a simplified-mode auto-saved YAML) or a missing
``.proc_Avg.nc`` made combining exit without any completion / failure /
target-file record.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from tcm.processing import _combine_probes, _merge_groups_to_combined

from .test_combine_probes import _BIN_S, _PCIDS_2, _init_policy, _write_per_probes  # noqa: F401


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
def combine_log() -> list[str]:
    """Rendered ``tcm`` (processing + combine modules) log texts for the current test."""
    lg = logging.getLogger("tcm")  # captures tcm.processing and tcm.combine children
    handler = _EmitLog()
    old = lg.level
    lg.addHandler(handler)
    lg.setLevel(logging.DEBUG)
    yield handler.texts
    lg.removeHandler(handler)
    lg.setLevel(old)


def _cfg(
    nc: dict[str, Any] | None = None,
    *,
    binning: dict[str, Any] | None = None,
    tsv: dict[str, Any] | None = None,
) -> dict[str, dict]:
    """Run-cfg stub reduced to the sections _combine_probes reads."""
    return {
        "processing": {"binning": {"dt_bins": [0, _BIN_S], "dt_bins_min_save_text": 1, **(binning or {})}},
        "write": {
            "nc": {"db_path": None, "avg_db_path": None, **(nc or {})},
            "tsv": {"text_path": "", **(tsv or {})},
        },
    }


@pytest.mark.parametrize(
    ("nc", "binning", "reason"),
    [
        pytest.param({"db_path": ""}, {}, "write.nc.db_path not configured", id="no_db_path"),
        pytest.param(
            {"db_path": "t.proc.nc"}, {"dt_bins": [0]}, "no positive processing.binning.dt_bins", id="noavg_only"
        ),
        pytest.param(
            {"db_path": "t.proc.nc", "avg_db_path": "t.proc_Avg.nc"},
            {},
            "avg file t.proc_Avg.nc not found",
            id="avg_file_missing",
        ),
    ],
)
def test_combine_probes_skip_reason_logged(combine_log, tmp_path, nc, binning, reason):
    """Silent combine exits must log their skip reason at INFO."""
    _combine_probes(
        list(_PCIDS_2),
        _cfg(
            {k: str(tmp_path / v) if isinstance(v, str) and v else v for k, v in nc.items()}, binning=binning
        ),
    )
    assert any("Combine skipped" in t and reason in t for t in combine_log), (
        f"{reason}: combine skip reason must be logged, got {combine_log!r}"
    )


def test_combine_probes_complete_logged(combine_log, tmp_path):
    """Merged groups + written TSVs end with a completion record naming the file."""
    avg, comb = tmp_path / "t.proc_Avg.nc", tmp_path / "t.proc.nc"
    _write_per_probes(avg, list(_PCIDS_2), _BIN_S)
    _combine_probes(
        list(_PCIDS_2),
        _cfg({"db_path": str(comb), "avg_db_path": str(avg)}, tsv={"text_path": str(tmp_path)}),
    )

    assert f"Combine 2 probes → {comb.name}" in combine_log, (
        f"combine start with target file must be logged, got {combine_log!r}"
    )
    assert any("Saved combined TSV i90,i67 to" in t for t in combine_log), (
        f"combined TSV record must name its file, got {combine_log!r}"
    )
    assert f"Combine complete: 1 bin group(s) merged, 1 combined TSV → {comb.name}" in combine_log, (
        f"combine completion with counts must be logged, got {combine_log!r}"
    )


def test_combine_probes_complete_counts_current_no_merge(combine_log, tmp_path):
    """Idempotent re-run: 0 merged + TSV-only completion record still names the file."""
    avg, comb = tmp_path / "t.proc_Avg.nc", tmp_path / "t.proc.nc"
    _write_per_probes(avg, list(_PCIDS_2), _BIN_S)
    cfg = _cfg({"db_path": str(comb), "avg_db_path": str(avg)}, tsv={"text_path": str(tmp_path)})
    _combine_probes(list(_PCIDS_2), cfg)
    combine_log.clear()  # second call is what's under test
    _combine_probes(list(_PCIDS_2), cfg)

    assert f"Combine complete: 0 bin group(s) merged, 1 combined TSV → {comb.name}" in combine_log, (
        f"current-skip re-run must still log completion counts, got {combine_log!r}"
    )


def test_merge_groups_to_combined_returns_written(tmp_path):
    """True on (re)write, False when already current or <2 groups found."""
    avg, comb = tmp_path / "t.proc_Avg.nc", tmp_path / "t.proc.nc"
    _write_per_probes(avg, list(_PCIDS_2), _BIN_S)
    kwargs = {
        "combined_group": f"i_bin{_BIN_S}s",
        "label": f"bin{_BIN_S}s",
        "bin_s": _BIN_S,
        "combined_nc_path": comb,
    }
    assert _merge_groups_to_combined(avg, list(_PCIDS_2), **kwargs) is True, "first merge must rewrite"
    assert _merge_groups_to_combined(avg, list(_PCIDS_2), **kwargs) is False, (
        "second merge must report current-skip"
    )
