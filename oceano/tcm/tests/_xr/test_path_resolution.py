"""Tests for path resolution — find_dir_raw, find_dir_raw_absolute.

Expected project layout::

    data_dir/            ← find_dir_raw_absolute returns THIS
        _raw/            ← find_dir_raw returns THIS
            i_01.txt
        cfg_proc/

TDD: these define expected behavior; code must satisfy them.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from tcm import _constants
from tcm._constants import RAW_DIR_NAME
from tcm.paths import find_dir_raw, find_dir_raw_absolute


def _cfg_stub(path: Path, write: dict | None = None):
    """Minimal OmegaConf stub for :meth:`PathLayout.from_cfg` (one unified cfg).

    ``write`` defaults to the schema default ``text_path="text_output"`` so the
    layout matches the real pipeline (auto-``text`` w/o it is ``proc_dir``).
    """
    return OmegaConf.create(
        {
            "raw": {"path": str(path)},
            "write": write or {"tsv": {"text_path": "text_output"}},
        }
    )


def _touch_inside(tmp_path: Path, rel: str) -> Path:
    """Create a file at tmp_path / rel, making parents as needed."""
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.touch()
    return p


class TestFindDirRaw:
    """find_dir_raw returns the _raw/ directory itself."""

    @pytest.mark.parametrize(
        ("rel_path", "expected_raw_offset"),
        [
            pytest.param(f"{RAW_DIR_NAME}/i_01.txt", RAW_DIR_NAME, id="file-inside-raw"),
            pytest.param(f"{RAW_DIR_NAME}/sub/i_01.txt", RAW_DIR_NAME, id="nested-inside-raw"),
        ],
    )
    def test_returns_raw_dir(self, tmp_path, rel_path, expected_raw_offset):
        f = _touch_inside(tmp_path, rel_path)
        assert find_dir_raw(f) == tmp_path / expected_raw_offset

    def test_returns_none_when_no_raw_ancestor(self, tmp_path):
        f = _touch_inside(tmp_path, "other/i_01.txt")
        assert find_dir_raw(f) is None


class TestFindDirRawAbsolute:
    """find_dir_raw_absolute returns the _raw/ directory.

    The ``_raw`` directory is the anchor for all relative paths:
    ``cfg_proc/run/`` (configs), ``cfg_proc/log/`` (Hydra logs).
    """

    @pytest.mark.parametrize(
        "rel_path",
        [
            pytest.param(f"{RAW_DIR_NAME}/i_01.txt", id="file-inside-raw"),
            pytest.param(f"{RAW_DIR_NAME}/*i*.txt", id="glob-inside-raw"),
            pytest.param(f"{RAW_DIR_NAME}/sub/i_01.txt", id="nested-file"),
        ],
    )
    def test_returns_raw_dir(self, tmp_path, rel_path):
        """All paths under _raw/ resolve to _raw/ itself."""
        p = tmp_path / rel_path
        if "*" not in rel_path:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch() if not p.exists() else None
        assert find_dir_raw_absolute(p) == tmp_path / RAW_DIR_NAME

    def test_handles_relative_path_with_raw(self):
        """Relative paths containing _raw/ are resolved via parent walk."""
        result = find_dir_raw_absolute(Path(f"{RAW_DIR_NAME}/i_01.txt"))
        assert result == Path(RAW_DIR_NAME), (
            f"Expected {RAW_DIR_NAME} dir for relative raw path, got {result}"
        )

    def test_fallback_when_no_raw_ancestor(self, tmp_path):
        f = _touch_inside(tmp_path, "experiment/i_01.txt")
        assert find_dir_raw_absolute(f) == tmp_path / "experiment"

    def test_resolver_is_silent_for_nonstandard_dir(self, tmp_path, caplog):
        """The resolver is pure — the pipeline entry owns the single user notice."""
        f1 = _touch_inside(tmp_path, "incoming/i_01.txt")
        f2 = _touch_inside(tmp_path, "incoming/i_02.txt")
        with caplog.at_level("WARNING"):
            assert find_dir_raw_absolute(f1) == tmp_path / "incoming"
            assert find_dir_raw_absolute(f2) == tmp_path / "incoming"
        assert "Not standard input path" not in caplog.text, caplog.text

    @pytest.mark.parametrize(
        ("rel_path", "is_dir"),
        [
            pytest.param("incoming/cfg_proc/run/(050622_0000@i_p01).yaml", False, id="yaml-trigger-file"),
            pytest.param("incoming/cfg_proc/run", True, id="run-dir"),
            pytest.param("incoming/cfg_proc", True, id="cfg-proc-dir"),
        ],
    )
    def test_fallback_inside_cfg_proc_anchors_above_it(self, tmp_path, rel_path, is_dir):
        """Run trigger under ``cfg_proc/`` (yaml stem path) anchors to ``cfg_proc``'s parent.

        Regression: without a ``_raw`` ancestor the fallback returned
        ``cfg_proc/run`` itself for a yaml trigger — the anchor became the
        config dir and run() found 0 configs (scan had written them one level
        up). Anchor must sit above ``cfg_proc``, mirroring the ``_raw`` layout.
        """
        p = tmp_path / rel_path
        if is_dir:
            p.mkdir(parents=True)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        assert find_dir_raw_absolute(p) == tmp_path / "incoming"


class TestPathLayoutFallback:
    """PathLayout shares the no-``_raw`` fallback anchor — outputs sibling, raw_db inside.

    Regression: the layout used its own digit/inclinometer heuristic and set
    ``proc_dir = anchor`` for a non-``_raw`` data dir — ``text_output`` (and proc
    DBs) were generated INSIDE the anchor, alongside GUI metadata written to
    ``anchor.parent`` — two writers, two conventions, duplicate ``info_devices.yaml``.
    """

    def test_fallback_anchor_outputs_sibling(self, tmp_path):
        """Anchor = data dir itself; text_output + proc DB in anchor.parent."""
        from tcm.paths import PathLayout

        f = _touch_inside(tmp_path, "data/i_p01.TXT")
        layout = PathLayout.from_cfg(_cfg_stub(f))
        assert layout.raw_dir == tmp_path / "data"  # anchor holds raw files
        assert layout.proc_dir == tmp_path  # sibling: deployment dir
        # Generated outputs: text_output + proc DBs SIBLING; raw_db INSIDE anchor.
        assert layout.text == tmp_path / "text_output"
        assert layout.db.parent == tmp_path  # proc DBs sibling of the anchor
        assert layout.raw_db.parent == tmp_path / "data"  # raw DB inside the anchor

    def test_raw_anchor_layout_unchanged(self, tmp_path):
        """Standard ``_raw`` layout: raw_dir = _raw, proc_dir = its parent."""
        from tcm.paths import PathLayout

        f = _touch_inside(tmp_path, f"{RAW_DIR_NAME}/i_p01.TXT")
        layout = PathLayout.from_cfg(_cfg_stub(f))
        assert layout.raw_dir == tmp_path / RAW_DIR_NAME
        assert layout.proc_dir == tmp_path


class TestFromCfgPlainDict:
    """``from_cfg`` accepts plain-dict cfgs — the GUI passes converted dicts.

    Regression: ``from_cfg`` read the source path as an OmegaConf attribute, so a
    plain dict raised ``AttributeError`` and ``default_out_db_path`` fell back
    to ``""`` — full-mode pages never pre-filled ``write.nc.db_path`` and wrongly
    reported ``Combine disabled`` for configs that were merely incomplete.
    """

    def test_plain_dict_resolves_db_and_avg(self, tmp_path):
        """Dict cfgs resolve generated ``*.proc.nc`` / ``*.proc_Avg.nc`` paths."""
        from tcm.paths import PathLayout

        f = _touch_inside(tmp_path, f"{RAW_DIR_NAME}/i_01.txt")
        layout = PathLayout.from_cfg(
            {"raw": {"path": str(f)}, "write": {"tsv": {"text_path": "text_output"}}}
        )
        assert layout.db is not None and str(layout.db).endswith(".proc.nc"), (
            f"dict cfg must resolve db, got {layout.db!r}"
        )
        assert layout.resolve("avg_db") is not None and str(layout.resolve("avg_db")).endswith(
            ".proc_Avg.nc"
        ), f"dict cfg must resolve avg_db, got {layout.resolve('avg_db')!r}"
        assert layout.db.parent == tmp_path, f"db must sit in proc_dir, got {layout.db!r}"

    def test_plain_dict_matches_omegaconf(self, tmp_path):
        """Dict and OmegaConf inputs resolve identically for the same files."""
        from tcm.paths import PathLayout

        f = _touch_inside(tmp_path, f"{RAW_DIR_NAME}/i_01.txt")
        via_dict = PathLayout.from_cfg(
            {"raw": {"path": str(f)}, "write": {"tsv": {"text_path": "text_output"}}}
        )
        via_omegaconf = PathLayout.from_cfg(_cfg_stub(f))
        assert via_dict.db == via_omegaconf.db, (
            f"dict/omegaconf db mismatch: {via_dict.db!r} != {via_omegaconf.db!r}"
        )
        assert via_dict.resolve("avg_db") == via_omegaconf.resolve("avg_db"), (
            "dict/omegaconf avg_db mismatch: "
            f"{via_dict.resolve('avg_db')!r} != {via_omegaconf.resolve('avg_db')!r}"
        )


def _out_cfg(src: Path, bins: list, nc: dict | None = None) -> dict:
    """Minimal plain-dict cfg for :func:`resolve_out_default`."""
    return {
        "raw": {"path": str(src)},
        "processing": {"binning": {"dt_bins": bins}},
        "write": {"nc": nc or {}},
    }


class TestResolveOutDefault:
    """Conditional generated defaults — only files the run can need resolve.

    Mirrors the :func:`tcm.processing._combine_probes` skip guards: ``db`` /
    ``avg_db`` need a positive ``dt_bins`` entry, ``not_joined_db`` needs bin
    0, every entity needs binary output enabled; explicit values (including an
    explicit ``None`` disable) always win.
    """

    @pytest.mark.parametrize(
        ("entity", "suffix", "test_description"),
        [
            pytest.param("db", ".proc.nc", "combined target", id="db"),
            pytest.param("avg_db", ".proc_Avg.nc", "binned per-probe file", id="avg-db"),
            pytest.param("not_joined_db", ".proc_noAvg.nc", "bin-0 per-probe file", id="not-joined-db"),
            pytest.param("raw_db", ".raw.nc", "raw cache", id="raw-db"),
        ],
    )
    @pytest.mark.skipif(not _constants.NC4_AVAILABLE, reason="h5netcdf unavailable")
    def test_all_entities_resolve_with_positive_bins(self, tmp_path, entity, suffix, test_description):
        """Every NC entity resolves with positive bins — {test_description}."""
        from tcm.paths import resolve_out_default

        f = _touch_inside(tmp_path, f"{RAW_DIR_NAME}/i_01.txt")
        resolved = resolve_out_default(_out_cfg(f, [0, 600]), entity)
        assert resolved is not None and resolved.endswith(suffix), (
            f"{test_description}: expected *{suffix}, got {resolved!r}"
        )

    @pytest.mark.parametrize(
        ("bins", "entity", "test_description"),
        [
            pytest.param([0], "db", "no positive bins → no combined file", id="db-no-bins"),
            pytest.param([0], "avg_db", "no positive bins → no avg file", id="avg-no-bins"),
            pytest.param([600], "not_joined_db", "no bin 0 → no noAvg file", id="noavg-no-bin0"),
        ],
    )
    def test_none_when_bins_missing(self, tmp_path, bins, entity, test_description):
        """Unneeded files resolve to ``None`` — {test_description}."""
        from tcm.paths import resolve_out_default

        f = _touch_inside(tmp_path, f"{RAW_DIR_NAME}/i_01.txt")
        assert resolve_out_default(_out_cfg(f, bins), entity) is None, f"{test_description}: expected None"

    def test_none_when_use_h5_off(self, tmp_path):
        """``control.execution.use_h5=off`` resolves every NC entity to ``None``."""
        from tcm.paths import resolve_out_default

        f = _touch_inside(tmp_path, f"{RAW_DIR_NAME}/i_01.txt")
        cfg = _out_cfg(f, {"dt_bins": [0, 600]})
        cfg["control"] = {"execution": {"use_h5": "off"}}
        assert resolve_out_default(cfg, "db") is None, "use_h5=off: db must be None"
        assert resolve_out_default(cfg, "avg_db") is None, "use_h5=off: avg_db must be None"

    def test_explicit_value_wins(self, tmp_path):
        """A configured value (even a custom one) is returned as-is."""
        from tcm.paths import resolve_out_default

        f = _touch_inside(tmp_path, f"{RAW_DIR_NAME}/i_01.txt")
        assert resolve_out_default(_out_cfg(f, [0, 600], {"db_path": "custom.nc"}), "db") == ("custom.nc"), (
            "explicit db_path must win over generation"
        )

    def test_none_when_input_path_missing(self, tmp_path):
        """No ``raw.path`` — nothing to anchor on, resolve to ``None``."""
        from tcm.paths import resolve_out_default

        assert (
            resolve_out_default(
                {"raw": {}, "processing": {"binning": {"dt_bins": [0, 600]}}}, "db"
            )
            is None
        ), "missing raw.path must resolve to None, not raise"
