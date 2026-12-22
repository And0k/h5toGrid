"""Device metadata: the ``_setups`` model, dirty tracking, mirror and grouped write.

Tk sources: ``tcm_gui/sheet/metadata_node.py`` (model, split, dirty, read-back,
``autofill_burst``) and ``tcm_gui/app/metadata.py`` (grouped write, value dedup).
The 11-array ↔ paired-rows mapping is ``tcm._meta_pairs``, reused, not restated.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mult import metadata as md


def _arr(**kw) -> list:
    """An 11-array with the named indices set (``i0``..``i10``)."""
    out = [None] * 11
    for key, value in kw.items():
        out[int(key.lstrip("i"))] = value
    return out


class TestPairedFieldTable:
    """The metadata pane's six paired rows, with the cells a user must see.

    Expectations are literals, so a reordering in ``_meta_pairs`` fails here instead of
    silently showing a depth where a symbol belongs. The storage layout is *not*
    positional-by-accident — it comes from ``PAIRS``:
    ``point`` 0, ``sea depth`` 1, ``h_above`` 2, ``symbol`` 3, ``lat``/``lon`` 4/5,
    window 6/7, ``burst_dt``/``burst_t`` 8/9, ``comment`` 10. Note the symbol sits at 3,
    after the two depth fields — a table that assumed "point, symbol" were adjacent
    would read ``h_above`` as the symbol.
    """

    FILLED = _arr(
        i0=3,
        i1=7.5,
        i2=0,
        i3="P3",
        i4=54.62,
        i5=19.84,
        i6="2000-01-01T00:00:00",
        i7="2000-01-02T00:00:00",
        i8=60,
        i9=600,
        i10="deployment note",
    )

    @pytest.mark.parametrize(
        ("label", "v0", "v1"),
        [
            pytest.param("point, symbol", "3", "P3", id="point-and-symbol"),
            pytest.param("sea depth, h_above", "7.5", "0", id="depth-and-height"),
            pytest.param("lat, lon", "54.62", "19.84", id="coordinates"),
            pytest.param("time_range", "2000-01-01T00:00:00", "2000-01-02T00:00:00", id="window"),
            pytest.param("burst_dt/t", "60", "600", id="burst"),
            pytest.param("comment", "deployment note", "", id="comment-single-cell"),
        ],
    )
    def test_a_filled_setup_renders_its_own_indices(self, label, v0, v1) -> None:
        row = {r["label"]: r for r in md.pair_rows(self.FILLED)}[label]
        assert (row["v0"], row["v1"]) == (v0, v1)
        assert (row["hint0"], row["hint1"]) == ("", "")  # hints only for empty cells

    @pytest.mark.parametrize(
        ("label", "hint0", "hint1"),
        [
            pytest.param("point, symbol", "P3", "↟", id="point-hint"),
            pytest.param("sea depth, h_above", "7.5", "0", id="depth-hint"),
            pytest.param("lat, lon", "54.62", "19.84", id="coords-hint"),
            pytest.param("time_range", "YYYY-MM-DDTHH:MM:SS", "YYYY-MM-DDTHH:MM:SS", id="window-hint"),
            pytest.param("burst_dt/t", "60", "600", id="burst-hint"),
            pytest.param("comment", "deployment note", "", id="comment-hint"),
        ],
    )
    def test_an_empty_cell_is_blank_and_carries_its_example(self, label, hint0, hint1) -> None:
        """A ghost renders empty; the example lives beside it, never inside the value."""
        row = {r["label"]: r for r in md.pair_rows(["?"] * 11)}[label]
        assert (row["v0"], row["v1"]) == ("", "")
        assert (row["hint0"], row["hint1"]) == (hint0, hint1)

    @pytest.mark.parametrize(
        "arr",
        [
            pytest.param(_arr(), id="all-none"),
            pytest.param(_arr(i1="?"), id="one-ghost"),
            pytest.param(_arr(i0=0, i1="P3"), id="partial"),
        ],
    )
    def test_every_row_is_always_two_columns_wide(self, arr: list) -> None:
        """``comment`` is single-cell in storage; the pane binds a fixed two-column shape."""
        rows = md.pair_rows(arr)
        assert len(rows) == 6
        assert all({"label", "v0", "v1", "hint0", "hint1"} <= set(r) for r in rows)
        assert all(r["v1"] == "" for r in rows if r["label"] == "comment")

    def test_the_rows_keep_their_display_order(self) -> None:
        """Order is part of the contract: the pane shows these six in this sequence."""
        assert [r["label"] for r in md.pair_rows(self.FILLED)] == [
            "point, symbol",
            "sea depth, h_above",
            "lat, lon",
            "time_range",
            "burst_dt/t",
            "comment",
        ]


class TestLoad:
    def test_absent_entry_autofills_from_time_ranges_and_is_unsaved(self) -> None:
        setups, next_num, autofilled = md.load_setups(None, ["2024-01-01T00:00:00", "2024-02-01T00:00:00"])
        assert setups == [[0, [None] * 6 + ["2024-01-01T00:00:00", "2024-02-01T00:00:00"] + [None] * 3]]
        assert (next_num, autofilled) == (1, True)

    def test_empty_time_ranges_still_autofills_a_stub(self) -> None:
        setups, _, autofilled = md.load_setups(None, [])
        assert setups == [[0, [None] * 11]] and autofilled is True

    def test_single_array_becomes_setup_zero(self) -> None:
        sets, next_num, autofilled = md.load_setups(_arr(i0="P3"), None)
        assert sets == [[0, _arr(i0="P3")]] and (next_num, autofilled) == (1, False)

    def test_numeric_station_keys_are_preserved(self) -> None:
        sets, next_num, _ = md.load_setups({"2": _arr(i0="P3"), "5": _arr(i0="P4")}, None)
        assert [num for num, _ in sets] == [2, 5] and next_num == 6

    def test_non_numeric_keys_are_renumbered_in_file_order(self) -> None:
        sets, next_num, _ = md.load_setups({"north": _arr(i0="P3"), "south": _arr(i0="P4")}, None)
        assert [num for num, _ in sets] == [0, 1] and next_num == 2


class TestRows:
    def test_pair_rows_renders_placeholders_as_empty_with_a_hint(self) -> None:
        rows = {r["label"]: r for r in md.pair_rows(_arr(i0="P3", i4=54.62))}
        assert rows["point, symbol"]["v0"] == "P3"
        assert rows["point, symbol"]["v1"] == ""  # symbol unset → ghost
        assert rows["point, symbol"]["hint1"]  # the example that ghosts it
        assert rows["lat, lon"]["v0"] == "54.62"
        assert rows["comment"]["v1"] == ""  # single-cell pair keeps the column

    def test_display_to_storage_round_trips_a_loaded_array(self) -> None:
        arr = _arr(i0="P3", i1=7.5, i3="↟", i4=54.62, i5=19.84, i6="a", i7="b", i10="note")
        paired = md.paired_from_rows(md.pair_rows(arr))
        assert md.rows_to_storage(paired, base=arr) == arr

    def test_empty_cells_store_as_none_not_placeholder_text(self) -> None:
        """A ghost is an absent value — ``?`` must never reach ``info_devices.yaml``."""
        paired = md.paired_from_rows(md.pair_rows([None] * 11))
        assert md.rows_to_storage(paired)[:8] == [None] * 8


class TestSplit:
    def test_split_below_pins_the_shared_lower_boundary_and_autonumbers(self) -> None:
        base = [[0, _arr(i6="t0", i7="t1")]]
        sets, next_num = md.split_setup(base, 0, 1, above=False)
        assert [num for num, _ in sets] == [0, 1] and next_num == 2
        assert sets[0][1][7] == "t1"  # the original keeps its window
        assert sets[1][1] == [None] * 6 + ["t1", "t1"] + [None] * 3

    def test_split_above_pins_the_shared_upper_boundary(self) -> None:
        sets, _ = md.split_setup([[0, _arr(i6="t0", i7="t1")]], 0, 1, above=True)
        assert sets[0][1][:8] == [None] * 6 + ["t0", "t0"]  # the copy sits first
        assert sets[1][1][:8] == [None] * 6 + ["t0", "t1"]

    def test_the_source_array_is_not_mutated(self) -> None:
        base = [[0, _arr(i6="t0", i7="t1")]]
        md.split_setup(base, 0, 1, above=False)
        assert base[0][1][6] == "t0" and len(base) == 1


class TestDirty:
    def test_an_unedited_snapshot_is_clean(self) -> None:
        sets = [[0, _arr(i0="P3")]]
        assert md.is_dirty(md.snapshot(sets), sets) is False

    def test_an_edited_row_is_dirty(self) -> None:
        sets = [[0, _arr(i0="P3")]]
        snap = md.snapshot(sets)
        sets[0][1][0] = "P4"
        assert md.is_dirty(snap, sets) is True

    def test_autofilled_metadata_is_dirty_from_birth(self) -> None:
        """An absent ``info_devices.yaml`` must be created by the next Run."""
        sets = [[0, [None] * 11]]
        assert md.is_dirty(md.snapshot(sets), sets) is False
        assert md.is_dirty(md.snapshot(sets), sets, unsaved=True) is True


class TestAutofillBurst:
    def test_placeholders_receive_the_burst_pair(self) -> None:
        sets, changed = md.autofill_burst([[0, [None] * 11]], 60, 600)
        assert changed is True and sets[0][1][8:10] == [60, 600]

    def test_a_set_burst_pair_is_never_overwritten(self) -> None:
        sets, changed = md.autofill_burst([[0, _arr(i8=30, i9=300)]], 60, 600)
        assert changed is False and sets[0][1][8:10] == [30, 300]

    def test_one_placeholder_means_both_fields_are_filled(self) -> None:
        sets, changed = md.autofill_burst([[0, _arr(i8=30)]], 60, 600)
        assert changed is True and sets[0][1][8:10] == [60, 600]


class TestGroupForWrite:
    def test_clean_existing_file_contributes_nothing(self) -> None:
        entry = md.MetaWrite(pcid="i01", device_dir="d", info_path="d/info_devices.yaml", dirty=False)
        assert md.group_for_write([entry]) == {}

    def test_a_dirty_entry_creates_a_device_file_that_does_not_exist_yet(self) -> None:
        """A missing device file is created on Run — but from **dirty** data, not clean.

        The rule is "clean is never written". The earlier form used ``dirty=False`` as the
        create-the-file signal, so a clean entry for a probe with no resolved device file
        fell through to the writer and produced ``Unsupported file format: .`` —
        ``Path("").suffix`` is ``""``.
        """
        entry = md.MetaWrite(
            pcid="i01",
            device_dir="d",
            info_path="d/info_devices.yaml",
            dirty=True,  # autofilled-from-absent is dirty-from-birth, so this creates the file
            setups=((0, [None] * 11),),
            file_exists=False,
        )
        assert md.group_for_write([entry]) == {("d", "d/info_devices.yaml"): {"i01": {"0": [None] * 11}}}

    def test_a_clean_entry_never_writes(self) -> None:
        """Clean means "the device file already holds this" — writing it again is noise."""
        entry = md.MetaWrite(
            pcid="i01",
            device_dir="d",
            info_path="d/info_devices.yaml",
            dirty=False,
            setups=((0, [None] * 11),),
            file_exists=True,
        )
        assert md.group_for_write([entry]) == {}

    def test_an_entry_with_no_resolved_path_never_reaches_the_writer(self) -> None:
        """A probe that was never selected has no device file — the real Run failure."""
        entry = md.MetaWrite(
            pcid="i67", device_dir="", info_path="", dirty=False, setups=(), file_exists=False
        )
        assert md.group_for_write([entry]) == {}

    def test_two_identical_synced_setups_keep_the_first(self) -> None:
        """Value dedup: mirrored tabs must not write the same station twice."""
        arr = _arr(i0="P3")
        rows = [
            md.MetaWrite(pcid="i01", device_dir="d", info_path="d/i.yaml", dirty=True, setups=((0, arr),)),
            md.MetaWrite(pcid="i01", device_dir="d", info_path="d/i.yaml", dirty=True, setups=((0, arr),)),
        ]
        assert md.group_for_write(rows) == {("d", "d/i.yaml"): {"i01": {"0": arr}}}

    def test_different_values_under_one_pcid_are_both_kept(self) -> None:
        rows = [
            md.MetaWrite(
                pcid="i01", device_dir="d", info_path="d/i.yaml", dirty=True, setups=((0, _arr(i0="A")),)
            ),
            md.MetaWrite(
                pcid="i01", device_dir="d", info_path="d/i.yaml", dirty=True, setups=((1, _arr(i0="B")),)
            ),
        ]
        assert md.group_for_write(rows) == {
            ("d", "d/i.yaml"): {"i01": {"0": _arr(i0="A"), "1": _arr(i0="B")}}
        }

    def test_rows_split_by_device_dir(self) -> None:
        rows = [
            md.MetaWrite(pcid="i01", device_dir="a", info_path="a/i.yaml", dirty=True, setups=((0, _arr()),)),
            md.MetaWrite(pcid="i02", device_dir="b", info_path="b/i.yaml", dirty=True, setups=((0, _arr()),)),
        ]
        assert set(md.group_for_write(rows)) == {("a", "a/i.yaml"), ("b", "b/i.yaml")}


class TestWriteMetadata:
    def test_write_merges_into_the_existing_file_then_saves(self, monkeypatch) -> None:
        seen: dict = {}
        monkeypatch.setattr(
            "meta_finder.io_info_files.read_metadata_file", lambda path: {"i01": {"0": _arr(i0="old")}}
        )
        monkeypatch.setattr(
            "meta_finder.io_info_files.write_metadata_file",
            lambda device_dir, info_file, content: seen.update(call=(device_dir, info_file, content)) or True,
        )
        groups = {("d", "d/i.yaml"): {"i01": {"0": _arr(i0="new", i1=7.5)}}}
        assert md.write_metadata(groups, exists={"d/i.yaml": True}) == [("d/i.yaml", True)]

        device_dir, info_file, content = seen["call"]
        assert (Path(device_dir), Path(info_file)) == (Path("d"), Path("d/i.yaml"))
        # Existing non-placeholder values win (meta_finder merge), new ones fill the gaps
        assert content["i01"]["0"][0] == "old" and content["i01"]["0"][1] == 7.5

    def test_absent_file_is_written_without_a_read(self, monkeypatch) -> None:
        def boom(path):
            raise AssertionError("must not read a file that does not exist")

        monkeypatch.setattr("meta_finder.io_info_files.read_metadata_file", boom)
        monkeypatch.setattr("meta_finder.io_info_files.write_metadata_file", lambda *a: True)
        assert md.write_metadata({("d", "d/i.yaml"): {"i01": {"0": _arr(i0="P3")}}}, exists={}) == [
            ("d/i.yaml", True)
        ]


class TestMetadataPane:
    @pytest.fixture(autouse=True)
    def _panel(self):
        pytest.importorskip("panel", reason="panel is not in this environment")

    def _state(self, tmp_path, **kw) -> md.PaneState:
        state = md.PaneState(stem="i_p01", device_dir=str(tmp_path), info_path=str(tmp_path / "i.yaml"))
        state.setups, state.next_num, state.unsaved = md.load_setups(
            _arr(**kw) if kw else _arr(i0="P3"), None
        )
        return state

    def test_pane_builds_setup_picker_and_paired_table(self, tmp_path) -> None:
        state = self._state(tmp_path)
        pane = md.build_metadata_pane(state, on_dirty=lambda **kw: None)
        assert list(pane[1].value["label"]) == [label for label, _ in md.PAIRS]
        assert pane[0].options == ["0"]  # one interval → one setup node

    def test_editing_a_row_reports_dirty_and_updates_storage(self, tmp_path) -> None:
        state = self._state(tmp_path)
        seen: list = []
        pane = md.build_metadata_pane(state, on_dirty=lambda **kw: seen.append(kw))

        table = pane[1]
        frame = table.value
        frame.loc[list(frame["label"]).index("point, symbol"), "v0"] = "P9"
        table.value = frame

        assert state.setups[0][1][0] == "P9"
        assert seen and seen[-1]["dirty"] is True

    def test_split_button_adds_a_setup_and_reports_dirty(self, tmp_path) -> None:
        state = self._state(tmp_path, i6="t0", i7="t1")
        pane = md.build_metadata_pane(state, on_dirty=lambda **kw: None)
        pane[3][1].clicks += 1  # split below
        assert [num for num, _ in state.setups] == [0, 1] and state.next_num == 2
        assert state.is_dirty is True

    def test_a_stub_is_created_when_no_array_exists(self) -> None:
        sets, changed = md.autofill_burst([], 60, 600)
        assert changed is True and sets[0][1][8:10] == [60, 600]


class TestMirror:
    def test_mirror_is_a_deep_copy(self) -> None:
        sets = [[0, _arr(i0="P3")]]
        peer = md.mirror(sets)
        peer[0][1][0] = "P9"
        assert sets[0][1][0] == "P3"
