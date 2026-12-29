"""Config surface: flat dotted rows over the Hydra config, defaults, checks, help.

**Edit surface.** ``tcm_gui``'s tree (``sheet/``) cannot supply defaults, per-field
validation or per-field help to a Panel widget: ``JSONEditor`` knows nothing about
leaves, and every check/help helper lives in modules that import ``tksheet``.  So
the surface is a flat ``Tabulator`` of dotted paths, with the *state* carried as
text markers (Tabulator has no per-cell colour API) — the same text-contract choice
as [the rail cell](../docs/reference/decisions.md#the-rail-cell-contract-in-text).

**Reused, not reimplemented:** :func:`tcm_gui.cli_cfg.default_for_path` +
``CFG_DEFAULTS`` (the gray-cell rule), ``tcm_gui._cell_spec.as_date`` (date parsing),
``tcm_gui._help.help_for_path``/``section_body_short`` (the doc-driven help),
:class:`ConfigHistory` (snapshots, unchanged by the widget swap).  Only
``_path_exists`` is ported: its home (``tcm_gui.sheet.style``) imports ``tksheet``
at package level, so the two-line check is restated here and pinned by a test.
"""

from __future__ import annotations

import glob as _glob_mod
from collections.abc import Collection, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import yaml
from omegaconf import DictConfig, OmegaConf
from tcm_gui._cell_spec import any2str, as_date
from tcm_gui.cli_cfg import NO_DEFAULT, default_for_path
from utils import log_init

lf = log_init.LoggingStyleAdapter(__name__)

#: Snapshots kept; a long session must not grow the stack without limit.
HISTORY_LIMIT = 100

#: The sheet's own height, CSS px. A cruise config flattens to a few hundred rows, and a table
#: that tall pushes the undo row, the help and the panes under it off the bottom of the window —
#: the report was "the configurations appear one under another and are very long". Bounding the
#: grid makes it scroll *inside* the pane, so the controls under it stay reachable. Not a row
#: count: the rows are variable-height (a matrix row is a list), only a box is predictable.
SHEET_HEIGHT = 600

#: State → text marker.  Tabulator cannot colour one cell, so the state is data.
STATE_MARKS: dict[str, str] = {"invalid": "✗", "modified": "·", "at_default": "="}

#: Which check guards which field — the Tk sheet's ``check: exists|sorted`` column,
#: restated for the flat rows (``coefficients.path`` mirrors
#: ``raw.path``).
CHECKS: dict[str, str] = {
    "raw.path": "exists",
    "coefficients.path": "exists",
    "raw.time_ranges": "sorted",
    "coefficients.corrections.zeroing.time_ranges": "sorted",
    "coefficients.corrections.azimuth.time_ranges": "sorted",
}


def plain(cfg: Any) -> Any:
    """*cfg* as plain, YAML-able data — the one form the workbench holds, shows and writes.

    Two normalisations, one place, because each of them fails somewhere the caller cannot see:

    - **Container form.** ``tcm_gui`` hands this module ``DictConfig`` objects and every test
      builds one through :func:`OmegaConf.create`; the workbench's own caller passes the ``dict``
      that ``shell.scan`` stores in ``Candidate.cfg``. ``to_container`` accepts only the first, so
      on the workbench's own path it raised ``ValueError: Input cfg is not an OmegaConf config
      object`` — inside the rail's ``active`` watcher, which Panel logs and swallows. Nothing
      crashed, the rail switched, and the page kept its "select a configuration" placeholder.
    - **Leaf types.** ``processing.run`` composes ``coefficients.path``,
      ``write.tsv.text_path`` and
      ``_yaml_path`` as :class:`~pathlib.Path`, and :func:`OmegaConf.to_yaml` then emits
      ``!!python/object/apply:pathlib.WindowsPath``, which ``yaml.safe_load`` refuses — so the
      sheet could not open even once the container form was right. A config that round-trips
      through YAML can only hold scalars.

    The leaf half is **tcm's** :func:`~tcm.to_omegaconf.to_omegaconf_compatible_types`, not a
    second copy of it: ``config_yaml.update_run_yaml`` already calls it for the Run pre-write, so
    this is the same rule the writer uses — one answer for what a config may contain.
    """
    from tcm.to_omegaconf import to_omegaconf_compatible_types

    node = OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else cfg
    return to_omegaconf_compatible_types(node)


def snapshot(cfg: Any) -> str:
    """*cfg* as YAML text — the undo/redo unit, and what makes two equal states compare equal."""
    return OmegaConf.to_yaml(OmegaConf.create(plain(cfg)))


def as_config(cfg: Any) -> Any:
    """*cfg* as an OmegaConf object — the form ``OmegaConf.select``/``update`` require.

    ``select`` calls ``_resolve_key_and_root`` on what it is handed, so a plain ``dict`` raises
    ``AttributeError: 'dict' object has no attribute '_resolve_key_and_root'`` there instead of
    answering.  A ``DictConfig`` is returned **unchanged**, so a caller that already wrapped pays
    nothing: :func:`_make_config_df` wraps once and the sheet's hundreds of lookups are then free.
    A dict is wrapped through :func:`plain`, so this stays the only place a raw row is converted.
    """
    return cfg if OmegaConf.is_config(cfg) else OmegaConf.create(plain(cfg))


def select_path(cfg: Any, dotted: str, default: Any = None) -> Any:
    """Dotted lookup on the config — the counterpart of :meth:`ConfigHistory.current`.

    Takes either form; see :func:`as_config` for why the wrap is not optional.
    """
    return OmegaConf.select(as_config(cfg), dotted, default=default)


def _path_exists(path_str: str) -> bool:
    """True iff *path_str* (after ``~`` expansion) exists or matches files via glob.

    Ported from ``tcm_gui.sheet.style._path_exists`` — that module's package
    ``__init__`` imports ``tksheet``, so the two-line check cannot be imported by a
    headless workbench.  Globs are supported because ``raw.path`` accepts masks.
    """
    return Path(path_str).expanduser().exists() or bool(_glob_mod.glob(path_str))


def flatten(cfg: Any, prefix: str = "") -> list[dict[str, Any]]:
    """Config → flat rows ``{path, value}``: leaves, one list level expanded.

    Paths use OmegaConf's bracket index (``raw.time_ranges[0]``) because both
    :func:`OmegaConf.update` and :func:`default_for_path` parse that form — one
    spelling covers reading, writing and the default lookup.  A list *inside* a
    list (the ``Ag``/``Ah`` matrices) stays one row: its default is the whole row
    (:func:`default_for_path` resolves it), and per-element rows would add paths no
    writer accepts.
    """
    node = plain(cfg)
    out: list[dict[str, Any]] = []
    _walk(node, prefix, out)
    return out


def _walk(node: Any, prefix: str, out: list[dict[str, Any]]) -> None:
    """Recursive collector for :func:`flatten` — one level of list expansion."""
    if isinstance(node, Mapping):
        for key, value in node.items():
            _walk(value, f"{prefix}.{key}" if prefix else str(key), out)
    elif isinstance(node, Sequence) and not isinstance(node, str):
        for i, value in enumerate(node):
            path = f"{prefix}[{i}]"
            if isinstance(value, Sequence) and not isinstance(value, str):
                out.append({"path": path, "value": value})  # matrix row: one row, not indices
            else:
                _walk(value, path, out)
    else:
        out.append({"path": prefix, "value": node})


def cell_default(path: str) -> Any:
    """Default for one row's path, or :data:`NO_DEFAULT` (container → children).

    Two Tk rules live here, not in :func:`default_for_path`: a ``None`` default
    reads as ``""`` (so a cleared ``time_ranges`` row is at-default, not modified)
    and a ``dict`` default means the container has no default of its own — its
    state is delegated to the children.
    """
    value = default_for_path(path)
    if value is None:
        return ""
    return NO_DEFAULT if isinstance(value, Mapping) else value


def _same(a: Any, b: Any) -> bool:
    """Loose equality for a value/default pair: ``None`` ⇔ ``""``, ``ListConfig`` ⇔ list."""
    coerce = lambda v: (
        "" if v is None else list(v) if isinstance(v, Sequence) and not isinstance(v, str) else v
    )
    return coerce(a) == coerce(b)


def field_state(cfg: Any, path: str, invalid: Collection[str] | None = None) -> str:
    """``invalid`` | ``modified`` | ``at_default`` for one row.

    Invalid outranks modified: a wrong path is not merely "different from default",
    and the same precedence gates Run (Tk ``_update_run_btn_state``).

    *invalid* is :func:`violations`' result, for the caller that already has it: the sheet asks
    about a few hundred rows against one config, and recomputing the checks per row re-ran
    :func:`_path_exists` — a ``stat`` and a glob — that many times per rebuild.  ``None`` (the
    default) means "not known yet", so a lone call still answers on its own.
    """
    if invalid is None:
        invalid = violations(cfg)
    if path in invalid:
        return "invalid"
    default = cell_default(path)
    return (
        "at_default" if default is not NO_DEFAULT and _same(select_path(cfg, path), default) else "modified"
    )


def violations(cfg: Any, checks: Mapping[str, str] = CHECKS) -> list[str]:
    """Paths failing their check — the Run gate's list.

    ``exists``: empty cells and ``<…>`` sentinels are skipped, never validated (a
    placeholder is not a wrong path); globs violate only at zero matches.
    ``sorted``: every non-empty date cell must parse and the window must ascend —
    the ``sheet/style.py:_validate_dates`` rule.
    """
    bad: list[str] = []
    for path, check in checks.items():
        value = select_path(cfg, path)
        if check == "exists":
            text = any2str(value).strip()
            if text and not text.startswith("<") and not _path_exists(text):
                lf.warning("input check failed: {} (from {}) does not exist", text, path)
                bad.append(path)
        elif not _dates_ok(value):
            lf.warning("input check failed: {} is not an ascending date pair: {}", path, list(value or ()))
            bad.append(path)
    return bad


def _dates_ok(window: Any) -> bool:
    """True when *window* is a parseable, ascending ``[start, end, …]`` pair list."""
    if not window:
        return True
    cells = list(window)
    parsed = [as_date(str(c)) if c not in (None, "") else None for c in cells]
    if any(d is None and c not in (None, "") for d, c in zip(parsed, cells, strict=True)):
        return False  # a non-empty cell that does not parse
    return all(a <= b for a, b in zip(parsed[::2], parsed[1::2], strict=False) if a and b)


class ConfigHistory:
    """Undo/redo over YAML snapshots.

    *record* appends and drops the abandoned future after an undo (a new edit is a new
    branch).  An edit identical to the current state is not recorded — a keystroke that
    changes nothing must not cost an undo step.

    Built through :func:`plain`/:func:`snapshot`, so the ``dict`` the workbench's own
    :class:`~mult.shell.Candidate` carries and the ``DictConfig`` ``tcm_gui`` passes are the
    same config here — a snapshot step that raised would leave the sheet unable to open at all.
    """

    def __init__(self, cfg: Any, limit: int = HISTORY_LIMIT) -> None:
        self._snaps: list[str] = [snapshot(cfg)]
        self._at = 0
        self._limit = limit

    def __len__(self) -> int:
        return len(self._snaps)

    @property
    def depth(self) -> int:
        """States reachable by *undo* (always ≥ 1)."""
        return self._at + 1

    @property
    def can_undo(self) -> bool:
        return self._at > 0

    @property
    def can_redo(self) -> bool:
        return self._at < len(self._snaps) - 1

    def current(self) -> DictConfig:
        # OmegaConf.load takes a *path*; the snapshot is YAML text → parse it, then wrap.
        return OmegaConf.create(yaml.safe_load(self._snaps[self._at]))

    def record(self, cfg: Any) -> bool:
        """Snapshot *cfg* as the new head; ``False`` when nothing changed."""
        snap = snapshot(cfg)
        if snap == self._snaps[self._at]:
            return False
        del self._snaps[self._at + 1 :]  # abandon the redo tail
        self._snaps.append(snap)
        if len(self._snaps) > self._limit:  # drop the oldest, never the head
            del self._snaps[0 : len(self._snaps) - self._limit]
        self._at = len(self._snaps) - 1
        lf.debug("config snapshot recorded, undo depth {} ({} states)", self._at, self.depth)
        return True

    def undo(self) -> DictConfig:
        """Step back and return the state now current (a no-op at the beginning)."""
        if self.can_undo:
            self._at -= 1
            lf.debug("undo → state {} of {}", self._at, self.depth)
        return self.current()

    def redo(self) -> DictConfig:
        """Step forward and return the state now current (a no-op at the end)."""
        if self.can_redo:
            self._at += 1
            lf.debug("redo → state {} of {}", self._at, self.depth)
        return self.current()


def _make_config_df(cfg: Any) -> Any:
    """Build a DataFrame of flat config rows {path, value, state, default}."""
    import pandas as pd

    cfg = as_config(cfg)  # once: the loop below reads this same config a few hundred times
    invalid = set(violations(cfg))
    rows = flatten(cfg)
    data = []
    for r in rows:
        p = r["path"]
        v = r["value"]
        st = field_state(cfg, p, invalid)
        d = cell_default(p)
        default_str = any2str(d) if d is not NO_DEFAULT else ""
        data.append(
            {
                "path": p,
                "value": any2str(v) if not isinstance(v, (list, tuple)) else str(v),
                "state": STATE_MARKS.get(st, st),
                "default": default_str,
            }
        )
    return pd.DataFrame(data, columns=["path", "value", "state", "default"])


def _with_apply(frame: Any, verdicts: Mapping[str, str]) -> Any:
    """Add the instant-apply pair: ``trigger``/``note`` (read-only) and ``apply`` (bool).

    A list trigger is one checkbox, not three: the cell sits on the trigger's first
    indexed row (``coefficients.corrections.zeroing.g0xyz[0]``), which is where
    the value starts.  The tri-state lives in the read-only ``note`` column so ``apply``
    can stay a real boolean — Tabulator's editor is per column, so the *state* cannot
    gate the checkbox; the host honours it instead (only ``ready`` rows are applied).
    """
    from mult.calib_state import KIND_PATHS

    def kind_of(path: str) -> str:
        for kind, trigger in KIND_PATHS.items():
            if path == trigger or path == f"{trigger}[0]":
                return kind
        return ""

    kinds = [kind_of(p) for p in frame["path"]]
    return frame.assign(trigger=kinds, note=[verdicts.get(k, "") for k in kinds], apply=[False] * len(kinds))


#: Editors for the apply pair — only the checkbox is editable.
LOCKED: dict[str, None] = {"path": None, "state": None, "default": None, "trigger": None, "note": None}


def build_config_sheet(
    cfg: Any,
    on_edit: Any | None = None,
    on_undo: Any | None = None,
    on_redo: Any | None = None,
    loc: Any = None,
    on_apply: Any | None = None,
) -> tuple[Any, ConfigHistory, Any]:
    """Tabulator-based config editor over *cfg* with defaults, state marks and help.

    Returns ``(table, history, pane)`` where *pane* is the sheet column (table +
    help + undo/redo row). *on_edit/on_undo/on_redo* receive the current config
    after the transition, so the host can persist the write and re-gate Run.

    With *on_apply*, the three one-shot trigger rows also carry an apply
    cell: a checkbox enabled only where the trigger is complete.  Ticking it calls
    ``on_apply(kind)`` and un-ticks itself — the apply is the host's business (it
    rewrites the coefficients and re-renders), and the trigger cells stay as typed
    until the Run consumes the one-shot.

    *cfg* is taken in either form — a ``DictConfig`` or the plain ``dict`` a
    :class:`~mult.shell.Candidate` carries — and normalised once, at the top, because everything
    below reads it: :func:`ConfigHistory` snapshots it, :func:`_make_config_df` wraps it for
    :func:`violations`, and :func:`calib_state.read_triggers` selects out of it.
    """
    import panel as pn
    import param

    from mult import calib_state, help_view, i18n

    loc = loc or i18n.Loc()
    cfg = as_config(cfg)
    history = ConfigHistory(cfg)
    current_cfg = [history.current()]
    verdicts: list[dict[str, str]] = [calib_state.states(calib_state.read_triggers(current_cfg[0]))]

    def _frame() -> Any:
        base = _make_config_df(current_cfg[0])
        return _with_apply(base, verdicts[0]) if on_apply is not None else base

    table = pn.widgets.Tabulator(
        _frame(),
        editors={**LOCKED, "value": {"type": "input"}, "apply": {"type": "boolean"}},
        header_filters=True,
        sizing_mode="stretch_width",
        height=SHEET_HEIGHT,
    )
    help_pane = pn.pane.Markdown("", sizing_mode="stretch_width")

    def _ide_text(lang: str | None = None) -> str:
        """The "nothing selected" line, in *lang* — ``loc.apply`` passes the language in."""
        return i18n.label(lang or loc.current, "workbench.help_idle")

    help_pane.object = _ide_text()

    def _on_selection(event: Any) -> None:
        """Point the help pane at the selected row's field.

        The text comes from :mod:`mult.help_view`, which reads the same
        ``config_reference`` the Tk hover and F1 read — and in the *selected* language,
        which the previous inline lookup could not do.
        """
        if not table.selection:
            help_pane.object = _ide_text()
            return
        row_idx = table.selection[0] - 1  # 1-based index in Panel
        if not (0 <= row_idx < len(table.value)):
            return
        path = table.value.iloc[row_idx]["path"]
        short, _body = help_view.entry_in(path, loc.current)
        help_pane.object = f"### `{path}`\n\n{short}" if short else f"### `{path}`\n\n{_ide_text()}"

    loc.apply(help_pane, "object", fmt=_ide_text)  # the idle line follows the flag
    table.param.watch(_on_selection, "selection")
    undo_btn = loc.widget(partial(pn.widgets.Button, width=90, disabled=True), "workbench.undo")
    redo_btn = loc.widget(partial(pn.widgets.Button, width=90, disabled=True), "workbench.redo")

    def _sync_buttons() -> None:
        undo_btn.disabled = not history.can_undo
        redo_btn.disabled = not history.can_redo

    def _on_edit(event: Any = None) -> None:
        """A cell was edited: fold the frame back into the config and record it."""
        # Cell editing in Tabulator mutates table.value DataFrame
        new_df = table.value
        # Reconstruct updated config
        new_cfg = OmegaConf.create(OmegaConf.to_container(current_cfg[0], resolve=True))
        for _, row in new_df.iterrows():
            p = row["path"]
            raw_v = row["value"]
            # Parse value
            parsed = yaml.safe_load(str(raw_v))
            try:
                OmegaConf.update(new_cfg, p, parsed)
            except Exception:  # noqa: BLE001, S110 — malformed edit expression ignored during typing
                pass
        history.record(new_cfg)
        _commit(new_cfg, on_edit)
        if on_apply is not None and (ticked := _ticked(new_df)):
            on_apply(ticked[0])  # the checkbox is an action, not config state — never recorded

    def _ticked(frame: Any) -> list[str]:
        """Trigger kinds whose apply cell the user just set to True.

        ``row["apply"]`` is a bracket read, never attribute access: ``apply`` is a
        ``Series`` method, so ``row.apply`` would silently return the method.
        """
        if "trigger" not in frame.columns:
            return []
        return [
            str(row["trigger"])
            for _, row in frame.iterrows()
            if str(row["trigger"])
            and row["apply"] is True
            and verdicts[0].get(str(row["trigger"])) == "ready"
        ]

    table.param.watch(_on_edit, "value")

    def _commit(new_cfg: Any, cb: Any | None) -> None:
        """Adopt *new_cfg* as the edited config, repaint the rows, then notify the host.

        The repaint is silent (``discard_events``): rewriting ``table.value`` would re-fire
        the ``value`` watcher, which is :func:`_on_edit`, and one keystroke would record
        the same edit twice.
        """
        current_cfg[0] = new_cfg
        verdicts[0] = calib_state.states(calib_state.read_triggers(new_cfg))  # re-gate the apply cells
        with param.discard_events(table):
            table.value = _frame()  # state marks recomputed for all rows
        _sync_buttons()
        if cb is not None:
            cb(new_cfg)

    def _on_undo(_event: Any) -> None:
        _commit(history.undo(), on_undo)

    def _on_redo(_event: Any) -> None:
        _commit(history.redo(), on_redo)

    undo_btn.on_click(_on_undo)
    redo_btn.on_click(_on_redo)
    _sync_buttons()

    return table, history, pn.Column(table, pn.Row(undo_btn, redo_btn), help_pane)


def build_config_tree(cfg: Any) -> tuple[Any, ConfigHistory]:
    """JSON editor over *cfg* plus its history.

    A malformed edit (anything that is not a mapping) is logged and the editor is reverted
    to the last good state: a half-typed tree must not become the config that Run uses.
    """
    import panel as pn

    history = ConfigHistory(cfg)
    editor = pn.widgets.JSONEditor(value=plain(cfg), mode="tree")

    def _on_edit(event: Any) -> None:
        if not isinstance(event.new, dict):
            lf.warning("config edit is not a mapping — reverted")
            editor.value = plain(history.current())
            return
        history.record(OmegaConf.create(event.new))

    editor.param.watch(_on_edit, "value")
    return editor, history
