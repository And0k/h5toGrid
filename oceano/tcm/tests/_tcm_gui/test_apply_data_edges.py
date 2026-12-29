"""``tcm_gui.app.reload.apply_data_edges``: one data-edge event updates the tab.

The auto-written ``raw.time_ranges`` follows the new default, a hand-edited
crop survives, and the path/window holders plus the plot are re-pointed without
touching Tk widgets (headless fakes).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from tcm_gui.app import reload

OLD = ["2024-01-01T00:00:00", "2024-01-01T00:00:09"]
NEW = ["2024-01-01T00:00:00", "2024-01-01T00:00:04"]


def _sheet(path: Path, cells: list[str], *, edge_from_scan: bool = False):
    values = {"input": [str(path)], "tr": list(cells)}
    meta = {
        "input": {"type": "input", "max_col": 1},
        "tr": {"path": "raw.time_ranges", "label": "time_ranges", "max_col": 5},
    }
    written: list[tuple[int, int, object]] = []

    def _set(row: int, col: int, value: object, redraw: bool = False) -> None:
        written.append((row, col, value))
        if row == 2:
            values["tr"][col] = value

    sheet = SimpleNamespace(
        _cfg={"raw": {"path": str(path), "time_ranges": list(cells)}},
        _page_stem="240101_0000@i_1",
        _data_time_ranges=list(OLD),
        _edge_time_range=list(OLD) if edge_from_scan else None,
        _time_ranges_overlay=["x"],
        _newly_generated_overlay=True,
        _meta=meta,
        _written=written,
        _row_map=lambda: {"input": 1, "tr": 2},
        _own_cols=lambda m: int(m.get("max_col", 1)),
        _cell_str=lambda iid, j: values[iid][j] if j < len(values.get(iid, [])) else "",
        _time_ranges_iid=lambda: "tr",
        sh=SimpleNamespace(set_cell_data=_set, redraw=MagicMock()),
        _apply_placeholders=MagicMock(),
        _apply_time_ranges_tint=MagicMock(),
        _apply_combine_tint=MagicMock(),
        _apply_validations=MagicMock(),
        _apply_node_label_colors=MagicMock(),
        _invalidate_base_cache=MagicMock(),
        _schedule_time_plot=MagicMock(),
    )
    return sheet


def _app(sheet):
    return SimpleNamespace(_yaml_paths={}, _tab_of={}, _pages={}, _disabled_tabs=set())


def test_auto_window_is_replaced_and_path_holders_follow(tmp_path):
    new_data = tmp_path / "240101_0000@i_1.txt"
    sheet = _sheet(tmp_path / "230101_0000@i_1.txt", OLD)

    reload.apply_data_edges(_app(sheet), sheet, new_data, NEW)

    assert sheet._data_time_ranges == NEW, "held default follows the repair"
    read = sheet._cfg["raw"]
    assert (read["path"], read["time_ranges"]) == (str(new_data), NEW), (
        "loaded cfg follows the data path and the replaced auto window"
    )
    assert [v[2] for v in sheet._written if v[0] == 2][:2] == NEW, "auto cells show the new default"
    assert sheet._time_ranges_overlay is None and sheet._newly_generated_overlay is False
    sheet._schedule_time_plot.assert_called_once()
    sheet._apply_validations.assert_called_once()


def test_hand_edited_crop_survives(tmp_path):
    crop = ["2023-05-05T00:00:00", "2023-05-06T00:00:00"]
    sheet = _sheet(tmp_path / "230101_0000@i_1.txt", crop)

    reload.apply_data_edges(_app(sheet), sheet, tmp_path / "240101_0000@i_1.txt", NEW)

    assert not [v for v in sheet._written if v[0] == 2], "user cells are never overwritten"
    assert sheet._cfg["raw"]["time_ranges"] == crop, "user crop kept in cfg"
    assert sheet._data_time_ranges == NEW, "the default holder still follows the data"


def test_scan_edge_range_is_refreshed(tmp_path):
    sheet = _sheet(tmp_path / "230101_0000@i_1.txt", OLD, edge_from_scan=True)

    reload.apply_data_edges(_app(sheet), sheet, tmp_path / "240101_0000@i_1.txt", NEW)

    assert sheet._edge_time_range == NEW, "a scan-derived edge window is refreshed too"


def test_no_edges_keeps_the_window_holders(tmp_path):
    sheet = _sheet(tmp_path / "230101_0000@i_1.txt", OLD)

    reload.apply_data_edges(_app(sheet), sheet, tmp_path / "240101_0000@i_1.txt", None)

    assert sheet._data_time_ranges == OLD, "an empty repair span changes no window"
    assert sheet._cfg["raw"]["time_ranges"] == OLD
    assert sheet._cfg["raw"]["path"].endswith("240101_0000@i_1.txt"), (
        "but the path follows the rename"
    )
