"""Config surface: flat dotted rows, defaults, validation, help.

Tk source: ``tcm_gui/sheet/tint.py:_default_for_cell`` (gray = at default),
``sheet/style.py:_apply_validations/_validate_dates`` (red = failing check),
``sheet/hover.py`` + ``tcm_gui/_help.help_for_path`` (row help).

:class:`TestFieldTable` is the field contract as data: one row per GUI field, with the
value cell and state mark a user must actually see for a representative value. It is
read back from the **built Tabulator**, so formatting, defaults and checks are all
exercised together rather than one helper at a time.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml
from omegaconf import OmegaConf

from mult import config_tree as ct
from mult import views
from mult.config_tree import NO_DEFAULT


@pytest.fixture
def cfg(tmp_path):
    """A config whose ``input.path`` exists — so its state is *modified*, not invalid."""
    src = tmp_path / "a.txt"
    src.write_text("", encoding="utf-8")
    return OmegaConf.create({"input": {"path": str(src), "time_ranges": ["2000-01-01T00:00:00", None]}})


#: One config, two forms: ``tcm_gui`` passes a ``DictConfig``, and the workbench's own caller
#: passes the plain ``dict`` that ``shell.scan`` stores in ``Candidate.cfg``. The sheet has to read
#: whichever it is handed — see :class:`TestConfigForm`.
CONFIG_FORMS = pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(OmegaConf.create({"input": {"path": "x"}}), id="DictConfig"),
        pytest.param({"input": {"path": "x"}}, id="dict"),
    ],
)


@CONFIG_FORMS
class TestConfigForm:
    """The *form* of the config is not the sheet's business, and a test that builds only one of
    them cannot prove it.

    ``ConfigHistory`` demanded an OmegaConf object, so on the workbench's own path — the dict a
    ``Candidate`` carries — the sheet raised ``ValueError: Input cfg is not an OmegaConf config
    object`` **inside the rail's ``active`` watcher**, which Panel logs and swallows. Nothing
    crashed, the rail switched, and the page kept its "select a configuration" placeholder: the
    reported "configurations are empty".
    """

    def test_the_undo_history_takes_both_forms(self, cfg) -> None:
        history = ct.ConfigHistory(cfg)
        assert (history.depth, history.can_undo) == (1, False), "a fresh history holds one state"
        assert history.record({"input": {"path": "y"}}) is True, "an edit must be recordable"
        assert history.can_undo and str(history.current().input.path) == "y"

    def test_the_rows_do_not_depend_on_the_form(self, cfg) -> None:
        """The flat rows are what the user reads; they cannot differ because of the container type."""
        assert ct.flatten(cfg) == ct.flatten(OmegaConf.create(ct.plain(cfg)))


def test_a_path_leaf_survives_the_yaml_round_trip(tmp_path) -> None:
    """A ``Path`` leaf is the other half of the same defect, and it fails *later*.

    ``processing.run`` composes ``input.coefs.path`` / ``out.text_path`` / ``_yaml_path`` as
    :class:`~pathlib.Path` (measured on a real cruise: three per row). ``OmegaConf.to_yaml`` emits
    ``!!python/object/apply:pathlib.WindowsPath`` for one, and ``yaml.safe_load`` — which
    :meth:`ConfigHistory.current` uses to re-read every snapshot — refuses it. So fixing the
    container form alone left the sheet unable to open; only a leaf that has been through YAML is
    a leaf the round trip can restore.
    """
    src = tmp_path / "coefs.yaml"
    src.write_text("", encoding="utf-8")
    cfg = {"input": {"coefs": {"path": src}}, "out": {"text_path": Path("text_output")}}
    restored = OmegaConf.create(yaml.safe_load(ct.snapshot(cfg)))
    assert restored.input.coefs.path == str(src)
    assert restored.out.text_path == "text_output"


class TestFlatten:
    def test_leaves_only_with_dotted_paths(self, cfg) -> None:
        paths = [r["path"] for r in ct.flatten(cfg)]
        assert "input.path" in paths and "input" not in paths  # containers are not rows
        assert [p for p in paths if p.startswith("input.time_ranges")] == [
            "input.time_ranges[0]",
            "input.time_ranges[1]",
        ]

    def test_nested_list_stays_one_row(self) -> None:
        """One list level expands: a matrix row is a value, not further indices."""
        rows = ct.flatten(OmegaConf.create({"input": {"coefs": {"Ag": [[1.0, 0.0], [0.0, 2.0]]}}}))
        assert [r["path"] for r in rows] == ["input.coefs.Ag[0]", "input.coefs.Ag[1]"]
        assert rows[0]["value"] == [1.0, 0.0]

    def test_empty_list_is_not_a_row(self) -> None:
        assert [r["path"] for r in ct.flatten(OmegaConf.create({"input": {"time_ranges": []}}))] == []


class TestDefaults:
    def test_none_default_reads_as_empty_so_cleared_row_is_at_default(self, cfg) -> None:
        assert ct.cell_default("input.time_ranges[0]") == ""
        assert ct.cell_default("input.time_ranges[1]") == ""

    def test_container_has_no_own_default(self) -> None:
        """``NO_DEFAULT`` = state is delegated to children (Tk container rule)."""
        assert ct.cell_default("input") is NO_DEFAULT

    def test_matrix_row_default_is_the_row(self) -> None:
        assert ct.cell_default("input.coefs.Ag[0]") == [0.00173, 0, 0]


class TestFieldState:
    def test_at_default_vs_modified(self, cfg) -> None:
        assert ct.field_state(cfg, "input.time_ranges[1]") == "at_default"  # None == "" default
        assert ct.field_state(cfg, "input.path") == "modified"  # differs from the "" default

    def test_invalid_wins_over_modified(self, tmp_path) -> None:
        """A failing check is reported as invalid even though the value differs."""
        bad = OmegaConf.create({"input": {"path": str(tmp_path / "ghost.txt")}})
        assert ct.field_state(bad, "input.path") == "invalid"

    def test_state_marks_are_stable(self) -> None:
        assert [ct.STATE_MARKS[k] for k in ("invalid", "modified", "at_default")] == ["✗", "·", "="]


class TestViolations:
    def test_missing_input_path_is_one_violation(self, tmp_path) -> None:
        missing = tmp_path / "ghost.txt"
        assert ct.violations(OmegaConf.create({"input": {"path": str(missing)}})) == ["input.path"]

    def test_sentinel_and_empty_are_never_violations(self, tmp_path) -> None:
        """``<…>`` sentinels and empty cells are skipped, not validated (Tk rule)."""
        for value in ("<default>", "", None):
            assert ct.violations(OmegaConf.create({"input": {"path": value}})) == []

    def test_glob_violates_only_at_zero_matches(self, tmp_path) -> None:
        (tmp_path / "i_01.txt").write_text("", encoding="utf-8")
        hit = OmegaConf.create({"input": {"path": str(tmp_path / "i_*.txt")}})
        miss = OmegaConf.create({"input": {"path": str(tmp_path / "zz_*.txt")}})
        assert ct.violations(hit) == [] and ct.violations(miss) == ["input.path"]

    def test_existing_path_passes(self, tmp_path) -> None:
        assert ct.violations(OmegaConf.create({"input": {"path": str(tmp_path)}})) == []

    def test_descending_time_ranges_violate(self) -> None:
        cfg = OmegaConf.create({"input": {"time_ranges": ["2000-01-02T00:00:00", "2000-01-01T00:00:00"]}})
        assert ct.violations(cfg) == ["input.time_ranges"]

    def test_unparseable_date_violates(self) -> None:
        assert ct.violations(OmegaConf.create({"input": {"time_ranges": ["zzz", None]}})) == [
            "input.time_ranges"
        ]

    def test_ascending_and_open_bounds_pass(self) -> None:
        cfg = OmegaConf.create({"input": {"time_ranges": ["2000-01-01T00:00:00", None]}})
        assert ct.violations(cfg) == []

    def test_calib_windows_are_validated_too(self) -> None:
        cfg = OmegaConf.create(
            {"input": {"calib": {"time_ranges_zeroing": ["2000-01-02T00:00:00", "2000-01-01T00:00:00"]}}}
        )
        assert ct.violations(cfg) == ["input.calib.time_ranges_zeroing"]


class TestHelp:
    def test_known_field_has_help_short(self) -> None:
        """Help is parsed from ``config_reference.md`` — the same source as the Tk sheet.

        The lookup lives in :mod:`mult.help_view` now, so it can honour the *selected*
        language rather than the Tk app's; the sheet calls the same function.
        """
        from mult import help_view

        short, _body = help_view.entry_in("input.path")
        assert short

    def test_unknown_field_is_empty_not_raising(self) -> None:
        from mult import help_view

        assert help_view.entry_in("nope.missing") == ("", "")

    def test_an_indexed_row_resolves_to_its_field(self) -> None:
        """The sheet shows ``input.coefs.Ag[0]``; the reference documents ``input.coefs.Ag``."""
        from mult import help_view

        assert help_view.entry_in("input.coefs.Ag[0]") == help_view.entry_in("input.coefs.Ag")

    def test_apply_column_marks_the_trigger_rows(self) -> None:
        pytest.importorskip("panel", reason="panel is not in this environment")
        """The apply checkbox *is* a cell in the sheet — one per trigger that exists.

        A trigger absent from the config has no row at all (the sheet's rule is
        "leaves only"), and an absent trigger is ``empty`` anyway.
        """
        seen: list = []
        table, _hist, _pane = ct.build_config_sheet(
            OmegaConf.create({"input": {"calib": {"g0xyz": [0.0, 0.0, 1.0], "azimuth_add": 0.0}}}),
            on_apply=seen.append,
        )
        assert "apply" in table.value.columns
        notes = {r["trigger"]: r["note"] for _, r in table.value.iterrows() if r["trigger"]}
        assert notes == {"g0xyz": "ready", "azimuth_add": "empty"}  # zero is not a trigger
        assert bool(table.value.loc[list(table.value["trigger"]).index("g0xyz"), "apply"]) is False

    def test_ticking_a_ready_apply_calls_back(self) -> None:
        pytest.importorskip("panel", reason="panel is not in this environment")
        seen: list = []
        table, _hist, _pane = ct.build_config_sheet(
            OmegaConf.create({"input": {"calib": {"g0xyz": [0.0, 0.0, 1.0]}}}), on_apply=seen.append
        )
        frame = table.value
        frame.loc[list(frame["trigger"]).index("g0xyz"), "apply"] = True
        table.value = frame
        assert seen == ["g0xyz"]

    def test_an_incomplete_trigger_has_no_usable_apply(self) -> None:
        pytest.importorskip("panel", reason="panel is not in this environment")
        seen: list = []
        table, _hist, _pane = ct.build_config_sheet(
            OmegaConf.create({"input": {"calib": {"g0xyz": [0.0, None]}}}), on_apply=seen.append
        )
        frame = table.value
        frame.loc[list(frame["trigger"]).index("g0xyz"), "apply"] = True
        table.value = frame
        assert seen == []  # a locked cell cannot mean "apply something"

    def test_a_sheet_without_apply_keeps_its_columns(self, cfg) -> None:
        pytest.importorskip("panel", reason="panel is not in this environment")
        table, _hist, _pane = ct.build_config_sheet(cfg)
        assert "apply" not in table.value.columns


class TestFieldTable:
    """Every GUI field, with the value cell and state mark a user must see.

    Expectations are literals, not re-derived from the code under test: a formatting
    change (``0.0`` → ``"0"``, a float → ``:g``) has to fail here rather than silently
    repaint the sheet.
    """

    @pytest.fixture
    def files(self, tmp_path):
        """The two filesystem-valued fields, written so ``exists`` passes for both."""
        src = tmp_path / "i_p01 - (tube).txt"
        src.write_text("", encoding="utf-8")
        coefs = tmp_path / "calibration.h5"
        coefs.write_bytes(b"")
        return {"input.path": src, "input.coefs.path": coefs}

    @pytest.fixture
    def sheet(self, files):
        """A realistic run config, built into the real sheet once per case."""
        pytest.importorskip("panel", reason="panel is not in this environment")
        config = OmegaConf.create(
            {
                "input": {
                    "path": str(files["input.path"]),
                    "raw": True,
                    "time_ranges": ["2000-01-01T00:00:10", None],
                    "calib": {
                        "g0xyz": [100.5, 50.2, 980.1],
                        "coordinates": [54.7, None],
                        "azimuth_add": 0.0,
                    },
                    "coefs": {"Ag": [[0.00173, 0.0, 0.0]], "path": str(files["input.coefs.path"])},
                },
                "out": {"dt_beg": "2000-01-01T00:00:00", "nc": True},
                "proc": {"averaging_s": 5},
            }
        )
        table, _hist, _pane = ct.build_config_sheet(config)
        return table.value.set_index("path")

    @pytest.mark.parametrize(
        ("path", "expected_value", "expected_state"),
        [
            # a float cell: any2str's ``:g``, so 100.5 and not 100.500000
            pytest.param("input.calib.g0xyz[0]", "100.5", "·", id="g0xyz-float"),
            # 0.0 must read as the schema default ``0`` — at-default, not "modified"
            pytest.param("input.calib.azimuth_add", "0", "=", id="azimuth-add-zero"),
            # an unfilled date cell is empty *and* at-default (None == "" default rule)
            pytest.param("input.time_ranges[1]", "", "=", id="empty-date-cell"),
            # a filled date cell: the ISO text the user typed, verbatim
            pytest.param("input.time_ranges[0]", "2000-01-01T00:00:10", "·", id="date-cell"),
            # a half-filled pair: the second coordinate is still empty
            pytest.param("input.calib.coordinates[1]", "", "=", id="half-filled-pair"),
            # a matrix row is one cell, stringified; equal to its default → at-default
            pytest.param("input.coefs.Ag[0]", "[0.00173, 0.0, 0.0]", "=", id="matrix-row"),
            # a bool from the schema renders as "True"; NO_DEFAULT fields are *never* gray
            # (there is no default to equal), which is the Tk rule — gray means "at default"
            pytest.param("input.raw", "True", "·", id="bool"),
            pytest.param("out.dt_beg", "2000-01-01T00:00:00", "·", id="out-date"),
            pytest.param("out.nc", "True", "·", id="out-nc-modified"),
            pytest.param("proc.averaging_s", "5", "·", id="int"),
        ],
    )
    def test_field_renders_the_expected_cell(self, sheet, path, expected_value, expected_state) -> None:
        assert sheet.loc[path, "value"] == expected_value
        assert sheet.loc[path, "state"] == expected_state

    @pytest.mark.parametrize(
        ("path", "state"),
        [
            pytest.param("input.calib.azimuth_add", "=", id="zero-is-the-default"),
            pytest.param("input.calib.g0xyz[0]", "·", id="float-differs-from-empty-default"),
            pytest.param("input.raw", "·", id="no-default-field-is-never-gray"),
            pytest.param("input.coefs.Ag[0]", "=", id="matrix-equals-its-default"),
        ],
    )
    def test_gray_means_exactly_at_the_default(self, sheet, path, state) -> None:
        """``=`` says "identical to the schema default" and nothing else.

        ``NO_DEFAULT`` fields can never be gray — there is no value to be equal to — so
        a user reading ``·`` on ``input.raw`` is being told "differs", not "unknown".
        """
        assert ct.cell_default(path) is not ct.NO_DEFAULT or state == "·"
        assert sheet.loc[path, "state"] == state

    @pytest.mark.parametrize("path", ["input.path", "input.coefs.path"])
    def test_path_fields_render_the_configured_file(self, sheet, files, path) -> None:
        """The two fields whose cell is a filesystem path — value echoed, check passed."""
        assert sheet.loc[path, "value"] == str(files[path])
        assert sheet.loc[path, "state"] == ct.STATE_MARKS["modified"]

    @pytest.mark.parametrize(
        ("path", "cell"),
        [
            pytest.param("input.path", "i_p01 - (tube).txt", id="data-file"),
            pytest.param("input.calib.g0xyz[1]", "50.2", id="second-float"),
            pytest.param("input.calib.coordinates[0]", "54.7", id="first-coordinate"),
        ],
    )
    def test_field_keeps_the_filename_intact(self, sheet, path, cell) -> None:
        """A probe name with spaces and parentheses must survive the sheet verbatim."""
        assert cell in sheet.loc[path, "value"]

    @pytest.mark.parametrize(
        ("value", "expected_valid"),
        [
            pytest.param(["2000-01-01T00:00:10", "2000-01-01T00:01:10"], True, id="iso-pair"),
            # ``as_date`` (the Tk cell spec) accepts a bare European date, but *not* one
            # with a time suffix — the same rule the desktop GUI has, pinned not "fixed"
            pytest.param(["01.01.2000", "02.01.2000"], True, id="european-dates"),
            pytest.param(["01.01.2000 00:00:10", "01.01.2000 00:01:10"], False, id="european-with-time"),
            pytest.param(["2000-01-01T00:01:10", "2000-01-01T00:00:10"], False, id="descending"),
            pytest.param(["2000-01-01T00:00:10", "not-a-date"], False, id="unparseable"),
            pytest.param(["2000-01-01T00:00:10", None], True, id="open-end"),
            pytest.param(
                ["2000-01-01T00:00:10", "2000-01-01T00:01:10", "2000-01-02T00:00:10"], True, id="two-windows"
            ),
            pytest.param([], True, id="empty"),
        ],
    )
    def test_time_ranges_window_validation(self, value, expected_valid) -> None:
        """The ``sorted`` check on ``input.time_ranges`` — Run's second gate."""
        config = OmegaConf.create({"input": {"time_ranges": value}})
        assert (ct.violations(config) == []) is expected_valid


class TestRunGate:
    def test_gate_blocks_when_violations_exist(self) -> None:
        """Run gate = explicit choice AND no violations — the Tk `_update_run_btn_state` line."""
        from mult.tabs import TabState

        frame = pd.DataFrame([{"select": True, "stem": "a", "tab": "a"}])
        assert views.run_ready(frame, [TabState(stem="a")], []) is True
        assert views.run_ready(frame, [TabState(stem="a")], ["input.path"]) is False
        assert views.run_ready(frame, [TabState(stem="a", muted=True)], []) is False
        assert views.run_ready(frame.assign(select=[False]), [TabState(stem="a")], []) is False


class TestConfigSheetWidget:
    @pytest.fixture(autouse=True)
    def _panel(self):
        pytest.importorskip("panel", reason="panel is not in this environment")

    def test_the_sheet_builds_from_a_plain_dict(self) -> None:
        """The form the workbench actually hands over: ``Candidate.cfg`` is ``to_container`` output.

        Every other config in this file — and ``tcm_gui`` itself — is a ``DictConfig``, so this is
        the one shape nothing here built: :class:`ConfigHistory` demanded an OmegaConf object, the
        sheet raised inside the rail's ``active`` watcher, Panel logged and swallowed it, and the
        rail switched configurations while the page kept its placeholder.
        """
        table, history, _pane = ct.build_config_sheet({"input": {"path": "x"}})
        assert "input.path" in list(table.value["path"]), "the dict form produced no rows"
        assert history.depth == 1

    def test_build_config_sheet_constructs_table_and_history(self, cfg) -> None:
        pytest.importorskip("panel", reason="panel is not in this environment")
        table, history, _pane = ct.build_config_sheet(cfg)
        assert table is not None
        assert isinstance(history, ct.ConfigHistory)
        assert len(table.value) > 0
        assert "path" in table.value.columns
        assert "value" in table.value.columns
        assert "state" in table.value.columns
        assert "default" in table.value.columns

    def test_click_row_drives_help(self, cfg) -> None:
        """Tabulator selection drives help_pane without hover gesture."""
        table, _history, pane = ct.build_config_sheet(cfg)
        help_pane = pane[2]
        # Select row corresponding to input.path
        path_idx = list(table.value["path"]).index("input.path")
        table.selection = [path_idx + 1]  # 1-based index in Panel
        assert len(help_pane.object) > 0

    def test_edit_cell_records_history_and_recomputes_state(self, cfg, tmp_path) -> None:
        seen: list = []
        table, history, _pane = ct.build_config_sheet(cfg, on_edit=seen.append)
        new_file = tmp_path / "new_file.txt"
        new_file.write_text("dummy", encoding="utf-8")

        # Simulate cell edit on input.path
        path_idx = list(table.value["path"]).index("input.path")
        df = table.value.copy()
        df.loc[path_idx, "value"] = str(new_file)
        table.value = df

        assert history.can_undo
        assert history.current().input.path == str(new_file)
        assert seen and seen[0].input.path == str(new_file)  # host was told
        # The row state should reflect non-default value
        assert table.value.loc[path_idx, "state"] in (
            ct.STATE_MARKS["modified"],
            ct.STATE_MARKS["at_default"],
        )

    def test_undo_redo_buttons_replay_history(self, cfg, tmp_path) -> None:
        """Undo/redo buttons drive the same history the edits record into."""
        seen: list = []
        table, history, pane = ct.build_config_sheet(cfg, on_undo=seen.append, on_redo=seen.append)
        undo_btn, redo_btn = pane[1][0], pane[1][1]
        assert undo_btn.disabled and redo_btn.disabled  # no history yet

        new_file = tmp_path / "new_file.txt"
        new_file.write_text("dummy", encoding="utf-8")
        df = table.value.copy()
        df.loc[list(table.value["path"]).index("input.path"), "value"] = str(new_file)
        table.value = df
        assert not undo_btn.disabled  # an edit enables undo

        undo_btn.clicks += 1
        assert not history.can_undo
        assert str(history.current().input.path).endswith("a.txt")  # back to the fixture
        assert seen and seen[-1].input.path == history.current().input.path  # undo told the host
        redo_btn.clicks += 1
        assert history.current().input.path == str(new_file)
