"""Run follow: each new config remaps the tree; tab follows unless editing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tcm import format as tcm_format
from tcm_gui.app import App
from tcm_gui.app.engine import AppEngineMixin
from tcm_gui.app.pages import AppPagesMixin


def _app(active: bool = True, editing: bool = False) -> SimpleNamespace:
    ns = SimpleNamespace()
    ns._run_active = active
    ns._run_followed_cfg = None
    ns._user_editing = editing
    ns._pages = {"i90": object(), "i67": object()}
    ns.select_calls: list[tuple] = []
    ns.point_calls: list[tuple] = []

    def _select_tab(stem, lazy=True, point=True):
        ns.select_calls.append((stem, lazy, point))

    def _point_stage_tree(stem, pcid, *, plan=None, write_subs=None, fresh=False, restore=True):
        ns.point_calls.append((stem, pcid, tuple(plan or ()), tuple(write_subs or ()), fresh))

    ns._select_tab = _select_tab
    ns._point_stage_tree = _point_stage_tree
    ns._stage_plan_for = lambda stem: (
        (["load", "coefs", "proc", "write"], ["NC"])
        if stem == "i90"
        else (
            ["load"],
            [],
        )
    )
    ns._pcid_of = lambda stem: "i90" if stem == "i90" else "i67"
    ns._follow_run_record = AppEngineMixin._follow_run_record.__get__(ns)
    return ns


def test_new_cfg_switches_tab_and_tree():
    """A config change with no open editor switches both the tab and the tree."""
    ns = _app()

    ns._follow_run_record(SimpleNamespace(cfg="i90"))

    assert ns.select_calls == [("i90", False, False)], (
        f"follow must switch the tab without lazy fill or tree replay - {ns.select_calls!r}"
    )
    assert ns.point_calls == [("i90", "i90", ("load", "coefs", "proc", "write"), ("NC",), True)], (
        f"tree must be pointed at a fresh current plan - {ns.point_calls!r}"
    )


def test_editing_remaps_tree_but_not_tab():
    """An open cell editor suppresses the retroactive tab switch only."""
    ns = _app(editing=True)

    ns._follow_run_record(SimpleNamespace(cfg="i90"))

    assert ns.select_calls == [], f"editing must not switch the tab - {ns.select_calls!r}"
    assert len(ns.point_calls) == 1, f"editing must still remap the tree - {ns.point_calls!r}"


def test_no_catch_up_after_edit_end():
    """Closing the editor catches up only at the next config transition."""
    ns = _app(editing=True)
    ns._follow_run_record(SimpleNamespace(cfg="i90"))
    ns._user_editing = False
    assert ns.select_calls == [], "closing the editor alone must not switch the tab"

    ns._follow_run_record(SimpleNamespace(cfg="i67"))

    assert ns.select_calls == [("i67", False, False)], (
        f"the next transition must switch the tab - {ns.select_calls!r}"
    )


def test_inactive_run_ignores_records():
    """Outside an active Run the tree is not remapped."""
    ns = _app(active=False)

    ns._follow_run_record(SimpleNamespace(cfg="i90"))

    assert not ns.select_calls and not ns.point_calls, "inactive Run must ignore config records"


def test_unknown_cfg_is_ignored():
    """A stem with no page cannot be followed."""
    ns = _app()

    ns._follow_run_record(SimpleNamespace(cfg="missing"))

    assert not ns.select_calls and not ns.point_calls, "unknown configs must be ignored"


def test_same_cfg_followed_once():
    """One remap per config transition, even if records repeat the tag."""
    ns = _app()

    ns._follow_run_record(SimpleNamespace(cfg="i90"))
    ns._follow_run_record(SimpleNamespace(cfg="i90"))

    assert len(ns.point_calls) == 1, f"same config must be followed once - {ns.point_calls!r}"
    assert ns._run_followed_cfg == "i90", "follow state must remember the last config"


def test_stage_plan_backfills_thin_out_paths(tmp_path):
    """A thin simple-mode YAML still plans TSV (schema text_path default)."""
    cfg = {
        "raw": {"path": str(tmp_path / "probe.TXT")},
        "control": {"execution": {"use_h5": "on"}},
        "processing": {"binning": {"dt_bins": [0, 600], "dt_bins_min_save_text": 1}},
    }
    ns = SimpleNamespace(_pages={"s": SimpleNamespace(_cfg=cfg)}, _yaml_paths={})
    ns._pcid_of = lambda stem: str(stem)
    ns._run_pcids = lambda: {"s"}
    ns._resolved_output_plan = App._resolved_output_plan.__get__(ns)

    plan, subs = App._stage_plan_for.__get__(ns)("s")

    assert plan is not None and "write" in plan, f"write stage missing from plan {plan!r}"
    assert "TSV" in subs, f"thin out config must still plan TSV: {subs!r}"
    assert "combine" not in subs, f"a single-probe Run never combines: {subs!r}"


def test_planned_files_use_time_range_and_bin_suffix(tmp_path):
    """Planned TSV names follow the first time_range edge and configured bins."""
    probe = tmp_path / "probe.TXT"
    probe.write_text("x", encoding="utf-8")
    text = tmp_path / "text_output"
    cfg = {
        "raw": {
            "path": str(probe),
            "time_ranges": ["2023-08-11T16:22:33", "2023-08-11T17:00:00"],
            "save": {"raw_db_path": str(tmp_path / "240730.raw.nc")},
        },
        "control": {"execution": {"use_h5": "on"}},
        "processing": {"binning": {"dt_bins": [0, 600], "dt_bins_min_save_text": 0}},
        "write": {"tsv": {"text_path": str(text)}},
    }
    ns = SimpleNamespace(_pages={"s": SimpleNamespace(_cfg=cfg)}, _yaml_paths={})
    ns._planned_files_for = App._planned_files_for.__get__(ns)

    actual = ns._planned_files_for("s", "i_p05")

    assert any(path.endswith("230811_1622@i_p05.tsv") for path in actual), (
        f"the zero-bin TSV must use the first range edge - {actual!r}"
    )
    assert any(path.endswith("230811_1622bin600s@i_p05.tsv") for path in actual), (
        f"the 600 s TSV must append its bin suffix - {actual!r}"
    )
    assert actual.raw_nc == (str(tmp_path / "240730.raw.nc"),), (
        f"the raw archive must be its own planned category - {actual!r}"
    )
    assert not any(path.endswith(".raw.nc") for path in actual.nc), (
        f"the raw archive must not be grouped with Write NC outputs - {actual!r}"
    )
    assert actual.by_stage == {
        "input": actual.input,
        "nc": actual.nc,
        "tsv": actual.tsv,
        "vsz": actual.vsz,
    }, "stage rows must receive the typed planned groups"


def test_planned_raw_nc_requires_current_probe(tmp_path):
    h5py = pytest.importorskip("h5py")
    probe = tmp_path / "probe.TXT"
    probe.write_text("x", encoding="utf-8")
    raw = tmp_path / "240730.raw.nc"
    with h5py.File(raw, "w") as file:
        file.create_group("other").create_dataset("time", data=[0])
    cfg = {
        "raw": {"path": str(probe), "save": {"raw_db_path": str(raw)}},
        "control": {"execution": {"use_h5": "on"}},
        "processing": {"binning": {"dt_bins": [0]}},
    }
    ns = SimpleNamespace(_pages={"s": SimpleNamespace(_cfg=cfg)}, _yaml_paths={})
    ns._planned_files_for = App._planned_files_for.__get__(ns)

    actual = ns._planned_files_for("s", "i_p05")
    assert actual.raw_nc == (), f"an existing raw NC without this probe must stay hidden: {actual!r}"

    with h5py.File(raw, "a") as file:
        file.create_group(tcm_format.pcid_to_raw_name("i_p05")).create_dataset("time", data=[0])
    actual = ns._planned_files_for("s", "i_p05")
    assert actual.raw_nc == (str(raw),), f"the current probe must reveal the shared raw NC: {actual!r}"


def _show_app(*, matches: bool = True) -> SimpleNamespace:
    """Minimal App surface for ``_show_stage_tree`` during an active Run."""
    ns = SimpleNamespace()
    ns._stage_tree_shown = False
    ns._stage_tree_shown_state = False
    ns._yaml_paths = {"i90": object()}
    ns._run_active = True
    ns._run_followed_cfg = "i90"
    ns._current = "i90"
    ns._stage_tree_pcid = "i90"
    ns._stage_tree_source = "live"
    ns.point_calls: list[tuple] = []
    ns.tree = SimpleNamespace(
        pcid="i90",
        heading=lambda *_, **__: None,
        plan_matches=lambda _plan, _subs, _totals=None, **_: matches,
        set_planned_files=lambda *_args, **_kwargs: None,
    )
    ns._cancel_stage_tree_job = lambda *_: None
    ns._pcid_of = lambda stem: str(stem)
    ns._planned_files_for = lambda _stem, _pcid: ()
    ns._stage_plan_for = lambda _stem: (["load", "coefs", "proc", "write"], ["NC"])
    ns._stage_totals_for = lambda _stem: {"binning_raw": 5, "NC": 5}
    ns._proc_plan_for = lambda _stem: (["filter_nan_out", "binning_raw", "velocity", "pressure"], None)
    ns._ensure_stage_tree = lambda _pcid: ns.tree
    ns._place_stage_tree = lambda **_: None
    ns._point_stage_tree = lambda stem, pcid, *, plan=None, write_subs=None, fresh=False, **_: (
        ns.point_calls.append((stem, pcid, tuple(plan or ()), tuple(write_subs or ()), fresh))
    )
    ns._show_stage_tree = App._show_stage_tree.__get__(ns)
    return ns


def test_show_stage_tree_keeps_live_state_when_plan_matches():
    """A hover during Run must not reset the tree that is already live."""
    ns = _show_app(matches=True)

    ns._show_stage_tree()

    assert ns.point_calls == [], f"matching plan needs no remap - {ns.point_calls!r}"


def test_show_stage_tree_after_finish_keeps_live_state():
    """Hide/show after Run keeps the finished green tree and its counters."""
    ns = _show_app(matches=True)
    ns._run_active = False
    ns._run_followed_cfg = None

    ns._show_stage_tree()

    assert ns.point_calls == [], "the finished live tree must not be reloaded from the journal"


def test_show_stage_tree_after_finish_restores_unknown_source():
    """A tree with no known source is restored once from the journal."""
    ns = _show_app(matches=True)
    ns._run_active = False
    ns._run_followed_cfg = None
    ns._stage_tree_source = None

    ns._show_stage_tree()

    assert len(ns.point_calls) == 1 and ns.point_calls[0][4] is False, (
        f"unknown-source hover must restore, not reset live - {ns.point_calls!r}"
    )


def test_show_stage_tree_during_run_installs_fresh_plan():
    """A plan change during Run is installed fresh — history is never replayed."""
    ns = _show_app(matches=False)

    ns._show_stage_tree()

    assert ns.point_calls == [("i90", "i90", ("load", "coefs", "proc", "write"), ("NC",), True)], (
        f"Run hover must use a fresh current plan - {ns.point_calls!r}"
    )


def test_clicking_the_shown_tab_keeps_the_page_untouched():
    """Clicking the current tab must not destroy and reload the same plot page."""
    calls: list[str] = []
    page = SimpleNamespace(
        _plot_adopt=lambda *_: calls.append("adopt"),
        _refresh_time_plot=lambda *_: calls.append("refresh"),
    )
    ns = SimpleNamespace(
        _tab_of={"i90": SimpleNamespace(tkraise=lambda: calls.append("raise"))},
        _current="i90",
        _pages={"i90": page},
    )
    ns._select_tab = AppPagesMixin._select_tab.__get__(ns)

    ns._select_tab("i90")

    assert calls == ["raise"], f"only the raise may happen, no plot reload: {calls!r}"


def test_select_tab_during_run_leaves_tree_to_run_follow():
    """Manual tab picks during Run must not inject old journal colours."""
    ns = SimpleNamespace(
        _tab_of={"i90": SimpleNamespace(tkraise=lambda: None)},
        _current=None,
        _rail=SimpleNamespace(set_selected=lambda *_: None),
        _run_active=True,
        _pcid_of=lambda stem: str(stem),
        _stage_plan_for=lambda _stem: (["load"], []),
    )
    ns.point_calls: list[tuple] = []
    ns._point_stage_tree = lambda *a, **k: ns.point_calls.append((a, k))
    ns._select_tab = AppPagesMixin._select_tab.__get__(ns)

    ns._select_tab("i90", lazy=False)

    assert ns._current == "i90", "rail selection still updates the visible page"
    assert ns.point_calls == [], f"Run follow owns the tree - {ns.point_calls!r}"


def test_show_stage_tree_progress_target_overrides_run_target():
    """A progress-column hover shows that config's tree even while Run follows another."""
    ns = _show_app(matches=True)
    ns._stage_tree_hover_stem = "i67"
    ns._tab_of = {"i90": object(), "i67": object()}

    ns._show_stage_tree()

    assert ns.point_calls == [("i67", "i67", ("load", "coefs", "proc", "write"), ("NC",), False)], (
        f"progress hover must restore the hovered config instead of the Run target - {ns.point_calls!r}"
    )


def test_select_tab_with_visible_tree_switches_tree_and_restarts_hide_timer():
    """A tab click while the tree is visible remaps it and re-arms the hide timer."""
    ns = SimpleNamespace(
        _tab_of={"i90": SimpleNamespace(tkraise=lambda: None)},
        _current=None,
        _rail=SimpleNamespace(set_selected=lambda *_: None),
        _run_active=False,
        _scan_active=False,
        _stage_tree=None,
        _stage_tree_shown=True,
        _pcid_of=lambda stem: str(stem),
        _stage_plan_for=lambda _stem: (["load"], []),
        _stage_totals_for=lambda _stem: {},
        _proc_plan_for=lambda _stem: (None, None),
    )
    ns.point_calls: list[tuple] = []
    ns.arm_calls: list[bool] = []
    ns._point_stage_tree = lambda *a, **k: ns.point_calls.append((a, k))
    ns._arm_stage_tree_hide = lambda: ns.arm_calls.append(True)
    ns._select_tab = AppPagesMixin._select_tab.__get__(ns)

    ns._select_tab("i90", lazy=False)

    assert ns.point_calls, "a visible tree must be remapped to the clicked tab"
    assert ns.arm_calls == [True], "the visible tree must get a fresh hide timer"


def test_select_tab_with_hidden_tree_leaves_tree_widget_alone():
    """A tab click only remaps a tree that is already visible."""
    ns = SimpleNamespace(
        _tab_of={"i90": SimpleNamespace(tkraise=lambda: None)},
        _current=None,
        _rail=SimpleNamespace(set_selected=lambda *_: None),
        _run_active=False,
        _scan_active=False,
        _stage_tree=None,
        _stage_tree_shown=False,
        _pcid_of=lambda stem: str(stem),
    )
    ns.point_calls: list[tuple] = []
    ns.arm_calls: list[bool] = []
    ns._point_stage_tree = lambda *a, **k: ns.point_calls.append((a, k))
    ns._arm_stage_tree_hide = lambda: ns.arm_calls.append(True)
    ns._select_tab = AppPagesMixin._select_tab.__get__(ns)

    ns._select_tab("i90", lazy=False)

    assert ns.point_calls == [], f"a hidden tree must not be remapped on tab click - {ns.point_calls!r}"
    assert ns.arm_calls == [], "a hidden tree needs no hide timer"


def test_select_tab_with_visible_tree_restarts_hide_timer():
    """Selecting a tab while the tree is visible re-arms its auto-hide timer."""
    ns = SimpleNamespace(
        _tab_of={"i90": SimpleNamespace(tkraise=lambda: None)},
        _current=None,
        _rail=SimpleNamespace(set_selected=lambda *_: None),
        _run_active=True,
        _pcid_of=lambda stem: str(stem),
        _stage_plan_for=lambda _stem: (["load"], []),
        _stage_tree_shown=True,
    )
    ns.arm_calls: list[bool] = []
    ns._arm_stage_tree_hide = lambda: ns.arm_calls.append(True)
    ns._select_tab = AppPagesMixin._select_tab.__get__(ns)

    ns._select_tab("i90", lazy=False)

    assert ns.arm_calls == [True], "a visible tree must get a fresh hide timer on tab selection"


def test_restore_stage_tree_keeps_scan_load_work():
    """Scan restore must seed Load.Read 0/N, not reset it to an empty plan."""
    reset_calls: list[dict] = []

    class _Tree:
        pcid = "i90"
        file_roots = None

        def reset(self, *args, **kwargs):
            reset_calls.append(kwargs)

        def fail(self):
            pass

    ns = SimpleNamespace(
        _stage_tree=_Tree(),
        _stage_tree_pcid="i90",
        _current="i90",
        _stage_tree_error_pcid=None,
        _journal_file_roots=lambda _stem: None,
        _stage_plan_for=lambda _stem: (["load", "coefs", "proc", "write"], ["NC"]),
        _proc_plan_for=lambda _stem: (["filter_nan_out"], None),
        _stage_totals_for=lambda _stem: {"NC": 1},
        _reader_for_pick=lambda: None,
        _journal_error="",
        _planned_load_work=lambda _stem: 13,
        wk=SimpleNamespace(busy=False),
    )
    ns._restore_stage_tree = App._restore_stage_tree.__get__(ns)

    ns._restore_stage_tree()

    assert reset_calls and reset_calls[0]["load_work"] == 13, (
        f"journal-less scan restore must preserve the scan chunk plan - {reset_calls!r}"
    )
