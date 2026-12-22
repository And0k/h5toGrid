"""Device metadata: the ``_setups`` model, its edit surface, and the grouped write.

Tk source: ``tcm_gui/sheet/metadata_node.py`` (``_setups`` model, split, dirty
tracking, read-back, ``autofill_burst``) and ``tcm_gui/app/metadata.py``
(``_write_metadata`` grouping with value dedup, per-device merge+write).

The 11-array ↔ six paired display rows mapping is **reused**, not restated:
:mod:`tcm._meta_pairs` owns ``PAIRS``/``to_storage``/``EXAMPLES``, and the on-disk
file is read and written by ``meta_finder.io_info_files`` with the merge in
``meta_finder.create_info_files._merge_device_metadata`` (existing
non-placeholder values win).  What this module adds is the state container and
the Panel surface over it — same pattern as :mod:`mult.tabs` and
:mod:`mult.config_tree`.

Model: ``setups = [[num, 11-array], …]`` where *num* doubles as the ``setup``
node label and the ``info_devices.yaml`` station key.  A single interval renders
the paired rows directly; several become autonumbered nodes.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from tcm._meta_pairs import EXAMPLES, PAIRS, is_placeholder, to_storage
from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

#: The burst pair occupies 8/9; a fresh stub's window comes from ``time_ranges`` at 6/7.
BURST_IDX = (8, 9)
WINDOW_IDX = (6, 7)
ARRAY_LEN = 11


def load_setups(entry: Any, time_ranges: Sequence[Any] | None) -> tuple[list[list[Any]], int, bool]:
    """``info_devices.yaml`` entry → ``(setups, next_num, autofilled)``.

    *entry* is the raw device entry: ``None`` (absent file) autofills a stub from
    *time_ranges* and reports ``autofilled=True`` — a new device file the next Run
    must create; a bare 11-array becomes setup ``0``; a mapping of station keys →
    arrays becomes groups, keeping numeric keys and renumbering non-numeric ones in
    file order (Tk ``_metadata`` setter).
    """
    if not entry:
        arr: list[Any] = [None] * ARRAY_LEN
        bounds = [b for b in (time_ranges or ()) if b not in (None, "")]
        if len(bounds) >= 2:
            arr[WINDOW_IDX[0]], arr[WINDOW_IDX[1]] = bounds[0], bounds[-1]
        return [[0, arr]], 1, True
    if isinstance(entry, Mapping):
        groups = [(key, list(value)) for key, value in entry.items() if isinstance(value, (list, tuple))]
    elif isinstance(entry, (list, tuple)) and len(entry) == 2 and isinstance(entry[1], (list, tuple)):
        groups = list(entry)  # already [[num, arr], …]
    else:
        groups = [(0, list(entry))]
    if all(str(key).isdigit() for key, _ in groups):
        setups = [[int(key), list(arr)] for key, arr in groups]
        return setups, max(num for num, _ in setups) + 1, False
    setups = [[i, list(arr)] for i, (_, arr) in enumerate(groups)]
    return setups, len(groups), False


def pair_rows(arr: Sequence[Any]) -> list[dict[str, Any]]:
    """11-array → six display rows ``{label, v0, v1, hint0, hint1}``.

    An unset value renders empty (a ghost) and carries its ``EXAMPLES`` hint in the
    neighbouring column, so the pane can show a hint without ever storing the
    placeholder text.
    """
    padded = list(arr) + [None] * max(0, ARRAY_LEN - len(arr))
    rows = []
    for label, idxs in PAIRS:
        cells, hints = [], []
        for j, idx in enumerate(idxs):
            empty = is_placeholder(padded[idx] if idx < len(padded) else None)
            cells.append("" if empty else str(padded[idx]))
            hints.append(str(EXAMPLES.get(label, [""])[j]) if empty else "")
        # ``comment`` is a single-cell pair: pad to the two-column shape the pane binds.
        rows.append(
            {
                "label": label,
                "v0": cells[0],
                "v1": cells[1] if len(cells) > 1 else "",
                "hint0": hints[0],
                "hint1": hints[1] if len(hints) > 1 else "",
            }
        )
    return rows


def paired_from_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Display rows → ``{label: [v0, v1]}`` — the inverse of :func:`pair_rows`."""
    return {str(row["label"]): [str(row["v0"]), str(row["v1"])] for row in rows}


def rows_to_storage(paired: Mapping[str, Sequence[Any]], base: Sequence[Any] | None = None) -> list[Any]:
    """``{label: [v0, v1]}`` → the 11-array (reused: :func:`tcm._meta_pairs.to_storage`)."""
    return to_storage({label: list(vals) for label, vals in paired.items()}, base=base)


def split_setup(
    setups: Sequence[Sequence[Any]], idx: int, next_num: int, *, above: bool = True
) -> tuple[list[list[Any]], int]:
    """Copy setup *idx* to an adjacent node with the shared boundary pinned.

    ``above`` pins ``time_en := time_st`` into the copy, ``below`` the reverse, so the
    two intervals stay adjacent.  The next free autonumber is appended (Tk
    ``split_setup``); the source list is not mutated.
    """
    out = [[num, list(arr)] for num, arr in setups]
    k = max(0, min(idx, len(out) - 1))
    copy_of = list(out[k][1])
    src, dst = (WINDOW_IDX[0], WINDOW_IDX[1]) if above else (WINDOW_IDX[1], WINDOW_IDX[0])
    if len(copy_of) > dst and copy_of[src] not in (None, ""):
        copy_of[dst] = copy_of[src]
    out.insert(k + (0 if above else 1), [next_num, copy_of])
    lf.debug("metadata split {} setup {} → {} nodes", "above" if above else "below", idx, len(out))
    return out, next_num + 1


def snapshot(setups: Sequence[Sequence[Any]]) -> tuple[tuple[str, ...], ...]:
    """Hashable snapshot of every setup's 11-array — the dirty baseline (Tk ``_meta_snap``)."""
    return tuple(tuple("?" if v is None else str(v) for v in arr) for _, arr in setups)


def is_dirty(baseline: tuple, setups: Sequence[Sequence[Any]], *, unsaved: bool = False) -> bool:
    """True when any value differs from *baseline*, or the data is new (``unsaved``)."""
    return unsaved or snapshot(setups) != baseline


def autofill_burst(setups: Sequence[Sequence[Any]], bdt: Any, bst: Any) -> tuple[list[list[Any]], bool]:
    """Seed the burst pair (8/9) of setup 0 when a field is a placeholder.

    A pair the user (or the file) already set is never overwritten; one unset field
    means both are filled, because the two halves describe one burst window.
    Returns ``(setups, changed)``; empty *setups* gets a stub.
    """
    out = [[num, list(arr)] for num, arr in setups] or [[0, [None] * ARRAY_LEN]]
    out[0][1] = arr = list(out[0][1]) + [None] * max(0, ARRAY_LEN - len(out[0][1]))
    if not (is_placeholder(arr[BURST_IDX[0]]) or is_placeholder(arr[BURST_IDX[1]])):
        return out, False
    if [str(arr[BURST_IDX[0]]), str(arr[BURST_IDX[1]])] == [str(bdt), str(bst)]:
        return out, False
    arr[BURST_IDX[0]], arr[BURST_IDX[1]] = bdt, bst
    return out, True


@dataclass(frozen=True, slots=True)
class MetaWrite:
    """One probe's contribution to the grouped write.

    *dirty* is the metadata-dirty verdict (M3's ``TabState.dirty_meta``);
    *file_exists* is the on-disk state the Tk rule asks for — a clean entry whose
    file already exists contributes nothing, a clean entry whose file is absent
    still creates it.
    """

    pcid: str
    device_dir: str
    info_path: str
    dirty: bool
    setups: tuple[tuple[Any, Sequence[Any]], ...] = ()
    file_exists: bool = True


def group_for_write(entries: Sequence[MetaWrite]) -> dict[tuple[str, str], dict[str, dict[str, list[Any]]]]:
    """Dirty entries → ``{(device_dir, info_path): {pcid: {station: 11-array}}}``.

    Dedup is by **value**: two tabs whose metadata was mirrored to each other carry
    identical arrays, and writing both would duplicate one station in the device
    file.  First wins (Tk ``_seen``).

    Two exclusions, both learned from a real Run. A **clean** entry is never written —
    the write is only for metadata the device file does not hold yet. And an entry with
    **no resolved path** is skipped with a warning: a probe that was never selected has
    no device file, and `Path("").suffix` is ``""``, which the writer reports as the
    baffling ``Unsupported file format: .`` after a 40-line traceback.
    """
    groups: dict[tuple[str, str], dict[str, dict[str, list[Any]]]] = {}
    seen: set[tuple[str, str, str, tuple]] = set()
    for entry in entries:
        if not entry.dirty:
            continue  # clean == already on disk (or nothing to say)
        if not entry.info_path:
            lf.warning("skipping metadata for {}: no device file resolved", entry.pcid)
            continue
        content = groups.setdefault((entry.device_dir, entry.info_path), {}).setdefault(entry.pcid, {})
        for num, arr in entry.setups:
            key = (entry.device_dir, entry.pcid, str(num), tuple(str(v) for v in arr))
            if key not in seen:
                seen.add(key)
                content[str(num)] = list(arr)
    return groups


def write_metadata(
    groups: Mapping[tuple[str, str], Mapping[str, Mapping[str, list[Any]]]], exists: Mapping[str, bool]
) -> list[tuple[str, bool]]:
    """Merge each group into its device file and write; report ``(info_path, ok)``.

    The merge is ``meta_finder``'s: existing non-placeholder values win, so a
    hand-edited ``info_devices.yaml`` is never overwritten by a pane that simply has
    less information.  *exists* says which paths are already on disk.
    """
    from meta_finder import io_info_files
    from meta_finder.create_info_files import _merge_device_metadata

    out: list[tuple[str, bool]] = []
    for (device_dir, info_path), content in groups.items():
        if not content:
            continue
        if not info_path:  # defence in depth: never hand an empty path to the writer
            lf.error("refusing to write device metadata with no file name (pcids: {})", ", ".join(content))
            out.append((info_path, False))
            continue
        try:
            path = Path(info_path)
            existing = io_info_files.read_metadata_file(path) if exists.get(info_path, path.is_file()) else {}
            ok = bool(
                io_info_files.write_metadata_file(
                    Path(device_dir), path, _merge_device_metadata(existing, dict(content))
                )
            )
            lf.info("wrote metadata for {} to {}", ", ".join(content), info_path)
        except Exception:  # noqa: BLE001 — a failed write is reported, not raised into the UI thread
            lf.exception("failed to write metadata to {}", info_path)
            ok = False
        out.append((info_path, ok))
    return out


@dataclass
class PaneState:
    """Mutable metadata state for one probe — the pane's single source of truth.

    ``setups``/``next_num`` follow the module model, ``baseline`` is the dirty
    comparison point, and ``unsaved`` marks data the device file does not hold yet
    (autofilled or split), which the next Run must write.
    """

    stem: str
    device_dir: str = ""
    info_path: str = ""
    setups: list[list[Any]] = field(default_factory=list)
    next_num: int = 0
    baseline: tuple = ()
    unsaved: bool = False

    def __post_init__(self) -> None:
        if self.setups and not self.baseline:
            self.baseline = snapshot(self.setups)

    def touch(self) -> None:
        """Re-arm the baseline after a write so the row stops reading dirty."""
        self.baseline = snapshot(self.setups)
        self.unsaved = False

    @property
    def is_dirty(self) -> bool:
        return is_dirty(self.baseline, self.setups, unsaved=self.unsaved)

    @property
    def station_map(self) -> dict[str, list[Any]]:
        """``{station_key: 11-array}`` — the ``info_devices.yaml`` shape."""
        return {str(num): list(arr) for num, arr in self.setups}

    @property
    def current(self) -> list[Any]:
        """The selected setup's 11-array (setup 0 when nothing is selected)."""
        nums = [str(num) for num, _ in self.setups]
        return self.setups[nums.index(self.current_setup) if self.current_setup in nums else 0][1]

    @current.setter
    def current(self, arr: Sequence[Any]) -> None:
        nums = [str(num) for num, _ in self.setups]
        self.setups[nums.index(self.current_setup) if self.current_setup in nums else 0][1] = list(arr)

    current_setup: str = "0"


def build_metadata_pane(state: PaneState, on_dirty: Any = None, loc: Any = None) -> Any:
    """``pn.Column``: device-file row, setup picker + paired rows, split buttons.

    Layout mirrors the Tk ``metadata`` node flattened: the device-file path is its
    own row (always editable), then one row per ``_meta_pairs.PAIRS`` entry.  The
    value cells are editable; the *hint* columns are read-only — a ghost cell
    shows its example until the user types, and an empty cell stores as ``None``,
    never as the ``?`` placeholder text.
    """
    import panel as pn

    from mult import i18n

    loc = loc or i18n.Loc()

    def _say(**kw) -> None:
        if on_dirty is not None:
            on_dirty(stem=state.stem, dirty=state.is_dirty, **kw)

    def _render() -> Any:
        import pandas as pd

        return pn.widgets.Tabulator(
            pd.DataFrame(pair_rows(state.current), columns=["label", "v0", "v1", "hint0", "hint1"]),
            editors={
                "label": None,
                "hint0": None,
                "hint1": None,
                "v0": {"type": "input"},
                "v1": {"type": "input"},
            },
            header_filters=False,
            sizing_mode="stretch_width",
        )

    table = _render()
    picker = loc.widget(
        partial(pn.widgets.Select, options=[str(num) for num, _ in state.setups], value=state.current_setup),
        "workbench.setup",
    )
    path_field = loc.widget(partial(pn.widgets.TextInput, value=state.info_path), "workbench.device_file")
    above = loc.widget(partial(pn.widgets.Button, width=110), "workbench.split_above")
    below = loc.widget(partial(pn.widgets.Button, width=110), "workbench.split_below")

    def _refresh() -> None:
        """Rebuild the table for the selected setup, then report the dirty verdict."""
        nonlocal table
        state.current_setup = str(picker.value) if picker.value is not None else "0"
        table = _render()
        column[1] = table
        _say()

    def _on_edit(_event: Any) -> None:
        state.current = rows_to_storage(paired_from_rows(table.value.to_dict("records")), base=state.current)
        _say()

    def _split(above_: bool) -> None:
        state.setups, state.next_num = split_setup(
            state.setups, _index_of(state, picker.value), state.next_num, above=above_
        )
        state.unsaved = True  # a split is new data the device file does not hold
        picker.options = [str(num) for num, _ in state.setups]
        _refresh()

    column = pn.Column(picker, table, path_field, pn.Row(above, below), sizing_mode="stretch_width")
    table.param.watch(_on_edit, "value")
    picker.param.watch(lambda _e: _refresh(), "value")
    path_field.param.watch(lambda e: setattr(state, "info_path", e.new) or _say(path=e.new), "value")
    above.on_click(lambda _e: _split(True))
    below.on_click(lambda _e: _split(False))
    return column


def _index_of(state: PaneState, value: Any) -> int:
    """Index of the selected setup label, defaulting to 0 (EAFP: unknown → first)."""
    nums = [str(num) for num, _ in state.setups]
    return nums.index(str(value)) if str(value) in nums else 0


def mirror(setups: Sequence[Sequence[Any]]) -> list[list[Any]]:
    """Deep copy for a peer tab — a mirror must not share arrays with the source."""
    return copy.deepcopy([[num, list(arr)] for num, arr in setups])
