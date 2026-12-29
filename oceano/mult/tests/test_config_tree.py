"""Config tree: an OmegaConf snapshot history behind a JSON editor.

The history is pure Python over YAML strings — no framework undo machinery — so every
transition is testable without a browser. The editor is a thin writer into it.
"""

from __future__ import annotations

import pytest
from omegaconf import OmegaConf

from mult.config_tree import ConfigHistory, build_config_tree, select_path


@pytest.fixture
def cfg():
    return OmegaConf.create(
        {"raw": {"path": "a.txt", "time_ranges": None}, "processing": {"nan_out": {"max": {}}}}
    )


def test_history_starts_at_the_given_state(cfg) -> None:
    hist = ConfigHistory(cfg)
    assert hist.depth == 1
    assert not hist.can_undo
    assert not hist.can_redo


def test_record_then_undo_returns_the_previous_state(cfg) -> None:
    hist = ConfigHistory(cfg)
    edited = OmegaConf.create(
        {**OmegaConf.to_container(cfg, resolve=True), "processing": {"nan_out": {"max": {"g": 1.0}}}}
    )
    assert hist.record(edited) is True
    assert hist.current()["processing"]["nan_out"]["max"]["g"] == 1.0  # the edit is now current
    assert hist.undo()["processing"]["nan_out"]["max"] == {}  # undo → the original
    assert hist.undo()["processing"]["nan_out"]["max"] == {}  # …and again → still the original


def test_redo_replays_a_undone_edit(cfg) -> None:
    hist = ConfigHistory(cfg)
    hist.record(OmegaConf.create({**OmegaConf.to_container(cfg, resolve=True), "marker": "x"}))
    hist.undo()
    assert hist.can_redo
    assert hist.redo()["marker"] == "x"
    assert not hist.can_redo


def test_undo_past_the_beginning_is_a_noop(cfg) -> None:
    hist = ConfigHistory(cfg)
    assert hist.undo() == OmegaConf.to_container(cfg, resolve=True)
    assert hist.depth == 1


def test_redo_past_the_end_is_a_noop(cfg) -> None:
    hist = ConfigHistory(cfg)
    hist.record(OmegaConf.create({**OmegaConf.to_container(cfg, resolve=True), "marker": "x"}))
    assert hist.redo()["marker"] == "x"
    assert hist.depth == 2


def test_recording_after_undo_discards_the_redo_tail(cfg) -> None:
    """A new edit after undo is a new branch — the abandoned future must not come back."""
    hist = ConfigHistory(cfg)
    hist.record(OmegaConf.create({**OmegaConf.to_container(cfg, resolve=True), "marker": "a"}))
    hist.record(OmegaConf.create({**OmegaConf.to_container(cfg, resolve=True), "marker": "b"}))
    hist.undo()
    hist.record(OmegaConf.create({**OmegaConf.to_container(cfg, resolve=True), "marker": "c"}))
    assert not hist.can_redo
    assert hist.current()["marker"] == "c"
    assert hist.depth == 3


def test_recording_an_identical_state_does_not_grow_the_history(cfg) -> None:
    """A keystroke that changes nothing must not cost an undo step."""
    hist = ConfigHistory(cfg)
    hist.record(cfg)
    assert hist.depth == 1


def test_unreachable_history_is_bounded() -> None:
    """A long session must not grow the stack without limit."""
    hist = ConfigHistory(OmegaConf.create({"n": 0}), limit=3)
    for n in range(1, 8):
        hist.record(OmegaConf.create({"n": n}))
    assert hist.depth == 3
    assert hist.current()["n"] == 7  # the newest state is never dropped


def test_select_path_reads_a_dotted_path(cfg) -> None:
    assert select_path(cfg, "raw.path") == "a.txt"
    assert select_path(cfg, "nope.missing", default="fallback") == "fallback"
    assert select_path(cfg, "nope.missing") is None


def test_history_survives_a_yaml_round_trip(cfg) -> None:
    """Snapshots are YAML strings: a config with odd values must still reload."""
    hist = ConfigHistory(cfg)
    hist.record(OmegaConf.create({"raw": {"path": None}, "time_ranges": [["2024-01-01", None]]}))
    assert hist.current()["time_ranges"][0][0] == "2024-01-01"


@pytest.fixture
def _panel():
    pytest.importorskip("panel", reason="panel is not in this environment")


def test_editor_shows_the_config_as_a_tree(cfg, _panel) -> None:
    editor, hist = build_config_tree(cfg)
    assert editor.value["raw"]["path"] == "a.txt"
    assert isinstance(hist, ConfigHistory)
    assert hist.depth == 1


def test_editor_edit_is_recorded_and_reverted(cfg, _panel) -> None:
    editor, hist = build_config_tree(cfg)
    editor.value = {**editor.value, "processing": {"nan_out": {"max": {"g": 2.0}}}}
    assert hist.can_undo
    assert hist.current()["processing"]["nan_out"]["max"]["g"] == 2.0  # the edit is current
    assert hist.undo()["processing"]["nan_out"]["max"] == {}  # undo → the original config


def test_editor_malformed_value_is_rejected_without_history(cfg, _panel) -> None:
    """An edit that is not a mapping is a display problem, not a config to record."""
    editor, hist = build_config_tree(cfg)
    editor.value = ["not", "a", "mapping"]
    assert hist.depth == 1
    assert editor.value["raw"]["path"] == "a.txt"  # reverted
