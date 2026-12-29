"""Tests for tcm.cli, tcm.config ConfigStore registration, and bundled config accessibility."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest

from tcm import _constants
from tcm.cli import parse_data_path
from tcm.config_yaml import has_run_yamls


class TestParseDataPath:
    """parse_data_path extracts positional arg and returns remaining argv."""

    @pytest.mark.parametrize(
        ("argv", "expected_posix", "expected_remaining_len"),
        [
            pytest.param(
                ["prog", "_raw/*i*.txt", "--multirun", "run=glob(*)"],
                "_raw/*i*.txt",
                3,
                id="positional-first",
            ),
            pytest.param(
                ["prog", "some/path", "control.execution.return_=end"], "some/path", 2, id="with-override"
            ),
        ],
    )
    def test_parse_data_path(self, argv, expected_posix, expected_remaining_len):
        path_in, remaining = parse_data_path(argv)
        assert path_in is not None
        assert PurePosixPath(expected_posix) == PurePosixPath(path_in.as_posix())
        assert remaining[0] == argv[0]
        assert len(remaining) == expected_remaining_len

    def test_no_positional_returns_none(self):
        """No positional arg → path_in is None (caller applies DEFAULT_GLOB if needed)."""
        path_in, remaining = parse_data_path(["prog", "--multirun", "run=glob(*)"])
        assert path_in is None
        assert len(remaining) == 3

    def test_no_positional_with_key_value_returns_none(self):
        path_in, remaining = parse_data_path(["prog", "key=val", "--flag"])
        assert path_in is None
        assert len(remaining) == 3

    @pytest.mark.parametrize(
        ("argv", "expected_last_segment", "expected_remaining_len"),
        [
            pytest.param(
                ["prog", "B:/Cruises/BalticSea/251201_ABP64@i", "t-chain/inclinometer/_raw/file.txt"],
                "t-chain/inclinometer/_raw/file.txt",
                1,
                id="comma-split-@i,t-chain",
            ),
            pytest.param(
                ["prog", "B:/data/250101@w", "t-chain@i_p5/inclinometer/file.txt"],
                "t-chain@i_p5/inclinometer/file.txt",
                1,
                id="multiple-commas",
            ),
        ],
    )
    def test_comma_split_path_rejoined(self, argv, expected_last_segment, expected_remaining_len):
        """Path fragments split by comma are rejoined with commas."""
        path_in, remaining = parse_data_path(argv)
        assert "," in str(path_in), f"Comma not present in reconstructed path: {path_in}"
        assert path_in.as_posix().endswith(expected_last_segment), (
            f"Expected path ending with {expected_last_segment}, got {path_in.as_posix()}"
        )
        assert len(remaining) == expected_remaining_len, (
            f"Expected {expected_remaining_len} remaining args, got {len(remaining)}: {remaining}"
        )

    def test_comma_split_with_trailing_flags(self):
        """Flags after comma-split path are preserved in remaining."""
        argv = [
            "prog",
            "B:/data/251201_ABP64@i",
            "t-chain/inclinometer/_raw/file.txt",
            "raw.time_correction.mode=mask",
        ]
        path_in, remaining = parse_data_path(argv)
        assert "," in str(path_in), f"Comma missing in reconstructed path: {path_in}"
        assert "raw.time_correction.mode=mask" in remaining, f"Flag lost from remaining: {remaining}"


class TestHydraArgvQuoting:
    """raw.path is injected directly into DictConfig, bypassing Hydra's override parser."""

    def test_input_path_not_in_hydra_argv(self, tmp_path):
        """raw.path must NOT appear in Hydra argv — injected via OmegaConf instead."""
        from tcm.cli import _build_hydra_argv

        data_dir = tmp_path / "data"
        data_dir.mkdir()

        argv = _build_hydra_argv(data_dir)

        input_path_arg = next((a for a in argv if "raw.path" in a), None)
        assert input_path_arg is None, (
            f"raw.path must not appear in Hydra argv (bypasses ANTLR parser), got: {input_path_arg}"
        )

    def test_searchpath_in_hydra_argv(self, tmp_path):
        """cfg_proc exists → --config-dir added to argv (argparse layer, not ANTLR)."""
        from tcm.cli import _build_hydra_argv

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "cfg_proc").mkdir()

        argv = _build_hydra_argv(data_dir)

        assert "--config-dir" in argv, f"--config-dir missing from argv: {argv}"
        idx = argv.index("--config-dir")
        assert argv[idx + 1] == str(data_dir / "cfg_proc"), f"--config-dir value wrong: {argv[idx + 1]}"

    def test_searchpath_absent_without_cfg_proc(self, tmp_path):
        """No --config-dir when cfg_proc dir doesn't exist."""
        from tcm.cli import _build_hydra_argv

        data_dir = tmp_path / "data"
        data_dir.mkdir()

        argv = _build_hydra_argv(data_dir)

        assert "--config-dir" not in argv, f"--config-dir should be absent: {argv}"

    @pytest.mark.parametrize(
        "data_dir_name",
        [
            pytest.param("251201_ABP64@i,t-chain", id="comma"),
            pytest.param("path(with)parens", id="parens"),
            pytest.param("path[with]brackets", id="brackets"),
            pytest.param("path{with}braces", id="braces"),
            pytest.param("path=with=equals", id="equals"),
        ],
    )
    def test_searchpath_no_escape_needed(self, tmp_path, data_dir_name):
        """--config-dir passes raw native path — argparse handles ALL special chars."""
        from tcm.cli import _build_hydra_argv

        data_dir = tmp_path / data_dir_name / "_raw"
        (data_dir / "cfg_proc").mkdir(parents=True)

        argv = _build_hydra_argv(data_dir)

        assert "--config-dir" in argv, f"--config-dir missing from argv: {argv}"
        idx = argv.index("--config-dir")
        # No escaping — argparse passes the path through as-is
        assert argv[idx + 1] == str(data_dir / "cfg_proc"), (
            f"--config-dir value should be raw native path, got: {argv[idx + 1]}"
        )
        # No backslash-escaping, no quoting
        assert "\\" not in argv[idx + 1] or "\\" in str(data_dir / "cfg_proc"), (
            f"Unexpected escaping in --config-dir value: {argv[idx + 1]}"
        )

    @pytest.mark.parametrize(
        "path_str",
        [
            pytest.param("251201_ABP64@i,t-chain/file.txt", id="comma"),
            pytest.param("251201_ABP64@i,t-chain/O'Brien/file.txt", id="comma+single-quote"),
            pytest.param('251201_ABP64@i,t-chain/O"Brien/file.txt', id="comma+double-quote"),
            pytest.param("_raw/file.txt", id="no-special-chars"),
        ],
    )
    def test_input_path_injected_via_overrides(self, tmp_path, path_str):
        """raw.path injected into overrides dict for any path — OmegaConf merge bypasses ANTLR."""
        from tcm.cli import _prepare_overrides

        path_in = Path(path_str)
        overrides: dict = {}

        result = _prepare_overrides(path_in, overrides)

        assert result["raw"]["path"] == Path(path_str).as_posix(), (
            f"raw.path not in overrides: {result}"
        )

    def test_input_path_merges_with_existing_overrides(self, tmp_path):
        """Existing overrides are preserved when raw.path is injected."""
        from tcm.cli import _prepare_overrides

        path_in = tmp_path / "data" / "file.txt"
        overrides = {"processing": {"nan_out": {"min": {"M": 0.1}}}}

        result = _prepare_overrides(path_in, overrides)

        assert result["raw"]["path"] == path_in.as_posix(), (
            f"raw.path not in overrides: {result}"
        )
        assert result["processing"]["nan_out"]["min"]["M"] == 0.1, f"Existing override lost: {result}"


class TestBundledConfigAccessible:
    """tcm.cfg.cfg_proc must be a valid Python package with __init__.py."""

    _CFG_PROC = _constants.CFG_PATH / "cfg_proc"

    @pytest.mark.parametrize(
        "path",
        [
            pytest.param(_constants.CFG_PATH / "__init__.py", id="cfg/__init__.py"),
            pytest.param(_CFG_PROC / "__init__.py", id="cfg_proc/__init__.py"),
            pytest.param(_CFG_PROC / "config.yaml", id="config.yaml"),
        ],
    )
    def test_required_file_exists(self, path):
        assert path.is_file(), (
            f"Missing {path} — Hydra module resolution requires __init__.py in every package directory"
        )


class TestConfigStoreRegistration:
    """tcm.config must register structured config groups with Hydra ConfigStore."""

    @staticmethod
    def _cs_repo():
        import tcm.config  # noqa: F401 — registration side effect
        from hydra.core.config_store import ConfigStore

        return ConfigStore.instance().repo

    @pytest.mark.parametrize(
        "group",
        [
            pytest.param("raw", id="raw/base"),
            pytest.param("coefficients", id="coefficients/base"),
            pytest.param("processing", id="processing/base"),
            pytest.param("write", id="write/base"),
            pytest.param("control", id="control/base"),
        ],
    )
    def test_group_registered(self, group):
        repo = self._cs_repo()
        assert group in repo and "base.yaml" in repo[group], f"ConfigStore missing '{group}/base'"


class TestFlagBypass:
    """A '-' arg delegates straight to Hydra (parse_data_path skipped)."""

    def test_help_flag_never_calls_fun(self, monkeypatch, mocker, capsys):
        """--help prints Hydra help and exits; the task function never runs."""
        from tcm import cli

        fun = mocker.Mock()
        monkeypatch.setattr("sys.argv", ["prog", "--help"])
        with pytest.raises(SystemExit) as ei:
            cli.call_in_raw_dir(fun, exit_on_error=False)
        assert ei.value.code == 0
        fun.assert_not_called()
        assert "configuration groups" in capsys.readouterr().out.lower()

    def test_flag_value_not_consumed_as_path(self, monkeypatch, mocker, capsys):
        """--cfg job: 'job' is the flag value, not a data path (config printed, fun skipped)."""
        from tcm import cli

        fun = mocker.Mock()
        monkeypatch.setattr("sys.argv", ["prog", "--cfg", "job"])
        assert cli.call_in_raw_dir(fun, exit_on_error=False) is None
        fun.assert_not_called()
        assert "raw:" in capsys.readouterr().out

    def test_no_path_no_flag_usage_error(self, monkeypatch, capsys):
        """Bare prog with no path → friendly usage error, not FileNotFoundError."""
        from tcm import cli

        monkeypatch.setattr("sys.argv", ["prog"])
        with pytest.raises(SystemExit) as ei:
            cli.call_in_raw_dir(lambda cfg: None, exit_on_error=False)
        assert ei.value.code == 1
        assert "No data path" in capsys.readouterr().err  # usage errors go to stderr


class TestPrintUsageError:
    """_print_usage_error prints the actionable message and exits 1."""

    def test_no_path_message(self, capsys):
        from tcm import cli

        with pytest.raises(SystemExit) as ei:
            cli._print_usage_error(None, None)
        assert ei.value.code == 1
        err = capsys.readouterr().err
        assert "No data path" in err and "--help" in err

    def test_missing_anchor_message(self, tmp_path, capsys):
        from tcm import cli

        missing = tmp_path / "nodata" / "_raw"
        with pytest.raises(SystemExit) as ei:
            cli._print_usage_error(missing, tmp_path / "nodata")
        assert ei.value.code == 1
        err = capsys.readouterr().err
        assert "Data directory not found" in err and "_raw" in err


class TestAnsiStrippedFormatter:
    """File log never inherits colorlog's cached ANSI traceback escapes."""

    @staticmethod
    def _fmt():
        from tcm import cli

        return cli.AnsiStrippedFormatter(fmt=cli._FILE_LOG_FMT, datefmt=cli._FILE_LOG_DATEFMT)

    @staticmethod
    def _record_with_coloured_exc():
        import logging

        fmt = TestAnsiStrippedFormatter._fmt()
        try:
            raise ValueError("boom")
        except ValueError:
            exc_info = __import__("sys").exc_info()
        rec = logging.LogRecord("t", logging.ERROR, __file__, 1, "msg", (), exc_info)
        rec.exc_text = fmt.formatException(exc_info)  # console pass populates cache
        rec.exc_text = "\x1b[35m" + rec.exc_text + "\x1b[0m"  # 3.13 colorize=True tint
        return fmt, rec

    def test_format_strips_cached_escapes(self):
        fmt, rec = self._record_with_coloured_exc()
        assert "\x1b[" not in fmt.format(rec)

    def test_format_exception_strips(self):
        import sys

        try:
            raise ValueError("boom")
        except ValueError:
            exc_info = sys.exc_info()
        out = self._fmt().formatException(exc_info)
        assert "\x1b[" not in out and "ValueError: boom" in out


class TestHasRunYamls:
    """has_run_yamls correctly detects YAML files in cfg_proc/run/."""

    def test_empty_dir_returns_false(self, tmp_path):
        assert has_run_yamls(tmp_path / "nonexistent") is False

    @pytest.mark.parametrize(
        ("filename", "expected"),
        [
            pytest.param("@i_01.yaml", True, id="yaml-present"),
            pytest.param("readme.txt", False, id="no-yaml"),
        ],
    )
    def test_dir_with_files(self, tmp_path, filename, expected):
        run_dir = tmp_path / "cfg_proc" / "run"
        run_dir.mkdir(parents=True)
        (run_dir / filename).write_text("content\n")
        assert has_run_yamls(run_dir) is expected
