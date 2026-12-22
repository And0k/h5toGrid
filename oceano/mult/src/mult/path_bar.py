"""Path bar: pure helpers behind the browse + recents + commit→scan row.

Tk source: ``tcm_gui/_path_field.py`` (dual placeholders, commit→rescan),
``tcm_gui/_browse_button.py`` (one button; Shift-at-click picks files vs directory
dialog), ``tcm_gui/_numbered_dropdown.py`` (recents with ``n/N`` caption).

Web adaptation (no Shift key, no OS-native dialog): a single Browse button opens a
``panel.widgets.FileSelector`` with ``only_files=False`` — directories are
selectable values, ``file_pattern`` narrows the listing, ``value: list[str]``
carries multi-select. Intent is expressed by *what was picked*, not by a modifier:
see `path bar without a mode toggle`_.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from utils import log_init

from mult import status_bar, views

lf = log_init.LoggingStyleAdapter(__name__)

#: Recents kept per session — mirrors the Tk dropdown's short history.
RECENT_CAP = 10

#: Listing masks: dir mask narrows to data files; files mode admits YAML configs —
#: the Tk ``SEARCH_FILETYPES`` vs ``DATA_FILETYPES`` split (chosen files bypass it).
DIR_MASK = "*i*.txt"
FILES_MASK = "*i*.txt *.yaml *.nc *.h5"

#: Seconds a typed path must sit still before it is committed. Panel's ``AutocompleteInput``
#: reports keystrokes as ``value_input`` and never publishes ``value`` from the browser, so this
#: window is what turns typing into one commit instead of one per character — long enough to
#: outlast a pause mid-path, short enough that Enter-then-wait still feels immediate.
TYPED_SETTLE = 0.6


def placeholder_for(has_files: bool) -> str:
    """Hint text: dir mask vs explicit file alternation (the Tk placeholder pair)."""
    return "D:/data/_raw/(i*file1[.]txt|i*file2[.]txt)" if has_files else f"D:/data/_raw/{DIR_MASK}"


def file_filter_for(has_files: bool) -> str:
    """FileSelector ``file_pattern`` for the listing (picked files bypass it)."""
    return FILES_MASK if has_files else DIR_MASK


def join_pick(value: Sequence[str]) -> str:
    """Selector values → path text: one dir itself, N files an alternation group."""
    vals = [str(v) for v in value]
    return vals[0] if len(vals) == 1 else f"({'|'.join(vals)})" if vals else ""


def picked_path(value: Sequence[str], directory: str) -> str:
    """The browser's answer: what is selected, or — when nothing is — the directory it shows.

    Typing a path into the browser's **own address field** *navigates*; it selects nothing,
    so ``FileSelector.value`` stays ``[]``.  Answering that with ``join_pick([])`` committed
    ``""``, and an empty path is not a path: the pipeline resolves it against the process
    working directory — the code project — and refused it with *"Not a data directory: … is
    inside the code project"*, while the log blamed ``find_dir_raw_absolute`` for a path the
    user never typed.  So the browsed directory is the fallback, and the answer is empty only
    when the browser is genuinely nowhere.
    """
    return join_pick(value) or str(directory)


def push_recent(recents: Sequence[str], value: str) -> list[str]:
    """Most-recent-first deduped history, capped at :data:`RECENT_CAP`."""
    return [value, *(r for r in recents if r != value)][:RECENT_CAP]


def is_path_present(value: str) -> bool:
    """Non-empty + exists; full ``is_path_valid`` gating stays an M7 concern."""
    return bool(value) and Path(value).exists()


def browsed_dir(value: str) -> str | None:
    """The directory a committed path should browse to, or ``None`` to leave it alone.

    A directory browses itself; a concrete file browses its parent, so the tree always
    shows the file it just committed. A multi-file alternation has no single parent the
    user meant, and a path that does not exist must not blank the listing — both leave
    the current directory as it is.
    """
    if not value or "|" in value or "[" in value:
        return None
    path = Path(value)
    if path.is_dir():
        return str(path)
    return str(path.parent) if path.is_file() else None


def browsed_root(value: str) -> str | None:
    """The anchor the browser may not navigate above — a drive or a share root.

    ``FileSelector`` guards navigation with ``root_directory``, and Panel defaults it to
    the **initial** directory. Built with ``directory="."`` that locked the browser to the
    workbench's own folder: another drive was rejected server-side, and typing it in the
    browser's address field produced the root concatenated with the path. Anchoring on
    the committed path instead makes any location reachable, standard input path or not.
    """
    target = browsed_dir(value) or (value if value and "|" not in value else "")
    return Path(target).anchor or None


def effective(text: Any) -> str:
    """The path field's *current* content: what the user has typed, not the last commit.

    Panel's `TextInput` only commits `value` on Enter/blur, so typing a data path and
    clicking Scan handed the button callback an **empty** `value`. The pipeline then read
    `./` — the working directory — and the reported error named the *code project* instead
    of the path that had been typed. `value_input` is updated per keystroke and is the
    truth; `value` is its fallback once the field is committed and cleared of stray input.
    """
    return (getattr(text, "value_input", "") or "").strip() or (text.value or "").strip()


class PathBar(NamedTuple):
    """What the host needs: the committed directory, and the row+dialog to render.

    ``text`` is named, not positional: the host reads it on every Scan and Run, and a
    ``bar[0]`` that silently became the *Row* when the layout gained a second row broke
    both buttons with an ``AttributeError`` no construction test could see.
    """

    text: Any
    root: Any
    retarget: Any = None
    remember: Any = None

    def effective(self) -> str:
        """The committed path every host action must use; see the module docstring."""
        return effective(self.text)


def recents_path() -> Path:
    """Where the recent directories live, across restarts.

    Under the user's application-data directory, not the repo: a workbench habit list is
    not a source file, and a frozen build has no writable project folder. The file is
    plain JSON so it can be inspected and deleted by hand.

    ``MULT_STATE_DIR`` redirects it, which is how the test suite keeps its temp paths out
    of a real user's history instead of writing pytest directories into it.
    """
    import os

    override = os.environ.get("MULT_STATE_DIR")
    if override:
        return Path(override) / "recent_paths.json"
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_STATE_HOME") or str(Path.home())
    return Path(base) / "mult-workbench" / "recent_paths.json"


def load_recents() -> list[str]:
    """The stored recents, newest first; ``[]`` when absent or unreadable.

    A corrupt file is not worth an error dialog on start-up — the list is a convenience,
    so it degrades to empty and the next commit rewrites it.
    """
    try:
        data = json.loads(recents_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [str(p) for p in data][:RECENT_CAP] if isinstance(data, list) else []


def build_path_bar(on_commit: Any, loc: Any = None, *, recents: Sequence[str] | None = None) -> PathBar:
    """``Column(Row(text, browse), dialog)`` — one commit path, pick/Enter/history.

    The directory field *is* the history dropdown (an ``AutocompleteInput`` over
    :func:`load_recents`), which is why there is no second widget to keep in step; *recents*
    overrides the stored list, for tests and for a caller that knows the history.

    The file browser lives in its **own row, hidden until Browse is pressed**: inline it
    took a full pane of vertical and horizontal space for a control used once per session.
    Collapsed it also stops the dialog from occupying a slot in the horizontal layout at all.
    """
    import panel as pn

    import time  # the typed-text settle window below is wall-clock, not tick-counted

    from mult import i18n

    loc = loc or i18n.Loc()
    # One control for both jobs: the directory *and* the history.  A separate `Select` kept its
    # own value, showed a path the user never chose, and needed a re-entrancy flag plus an echo
    # guard to survive its own writes — an `AutocompleteInput` filters the same list under the
    # text, so a path is only ever committed by typing it or picking it.
    text = loc.widget(
        partial(
            pn.widgets.AutocompleteInput,
            options=list(recents if recents is not None else load_recents()),
            placeholder=placeholder_for(False),
        ),
        "workbench.directory",
    )
    mask = loc.widget(partial(pn.widgets.TextInput, value=DIR_MASK, width=160), "workbench.mask")
    files = pn.widgets.FileSelector(directory=".", file_pattern=DIR_MASK)
    pick = loc.widget(pn.widgets.Button, "workbench.pick")
    dialog = pn.Column(
        loc.md("workbench.browse"),
        files,
        pn.Row(mask, pick),
        sizing_mode="stretch_width",
    )
    dialog.visible = False
    browse = pn.widgets.Button(label="📂", width=40)
    # Hover hints ride on a CSS class (status_bar.hint_class): the captions change with the
    # language, so a text-keyed map would have to be rebuilt on every flag click to stay right.
    for widget, key in ((text, "path"), (browse, "browse"), (pick, "pick")):
        widget.css_classes = [*getattr(widget, "css_classes", []), status_bar.hint_class(key)]

    def _persist(paths: list[str]) -> list[str]:
        """Write the recents, tolerating a read-only profile — a habit list is not a blocker."""
        try:
            target = recents_path()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(paths, indent=1), encoding="utf-8")
        except OSError:
            lf.warning("cannot write the recent-paths file", exc_info=True)
        return paths

    # What `_commit` last published, so a value the host has already seen is never committed
    # twice — `retarget` writes the resolved anchor back into the field, which would otherwise
    # make the parked text look uncommitted all over again.
    committed: list[str] = [""]

    def _commit(value: str) -> None:
        """Publish *value* to the host, keeping the history and the field in step.

        *value* is never empty: :func:`picked_path` falls back to the browsed directory, and
        every route into here guards it, which
        ``TestTheBrowsersAnswer.test_no_interaction_commits_an_empty_path`` pins. An empty
        path would be re-read by the pipeline as the process working directory.
        """
        if pushed := push_recent(list(text.options), value):
            text.options = pushed  # does not touch `value`, so no scan is triggered
            _persist(pushed)
        text.placeholder = placeholder_for("|" in value)
        if (target := browsed_dir(value)) is not None:
            _retarget(target)  # the tree follows the text field, not the other way round
        dialog.visible = False  # a committed pick closes the browser
        committed[:] = [value]
        lf.debug("path commit → {}", value)
        on_commit(value)

    def _retarget(target: str) -> None:
        """Point the browser at *target*, re-anchoring first.

        Order matters: the guard is evaluated when ``directory`` changes, so a root that
        still points at the previous drive would reject the very path being committed.
        """
        if (root := Path(target).anchor) and files.root_directory != root:
            files.root_directory = root
        files.directory = target

    def _pick(_event: Any = None) -> None:
        """✔ Pick answers with the selection, or with the directory the browser is showing."""
        text.param.update(value=picked_path(files.value, files.directory))
        _commit(text.value)

    browse.on_click(lambda _e: setattr(dialog, "visible", not dialog.visible))
    mask.param.watch(lambda e: setattr(files, "file_pattern", e.new), "value")
    pick.on_click(_pick)

    # Measured in the real page: Panel's `AutocompleteInput` publishes `value_input` on every
    # keystroke, but its `value` only on commit gestures it rarely receives — a typed path
    # arrived as `value_input` and `value` never fired at all, neither on Enter nor on blur.
    # Watching `value` alone therefore made the field unusable: nothing typed was ever scanned
    # and only a recent entry could start one. Committing `value_input` directly would scan per
    # keystroke, so the text is parked here and committed once it stops changing.
    parked: list[str] = []

    def _park(event: Any) -> None:
        if event.new:
            parked[:] = [event.new, str(time.monotonic())]

    def _flush() -> None:
        if len(parked) < 2 or time.monotonic() - float(parked[1]) < TYPED_SETTLE:
            return
        value, _ = parked
        parked.clear()
        # The scan this text triggered resolves a cruise directory to its `_raw` anchor and
        # `retarget` writes that back into the field, so the parked text no longer equals
        # `text.value` by the time the window closes. Committing it a second time would undo the
        # retarget and start the whole scan → retarget → scan cycle again.
        if value != text.value and value != committed[0]:
            _commit(value)

    text.param.watch(_park, "value_input")
    text.param.watch(lambda e: _commit(e.new) if e.new else None, "value")
    pn.state.add_periodic_callback(_flush, period=int(TYPED_SETTLE * 500))  # twice per window

    def _reanchor(event: Any) -> None:
        """Accept an absolute path the browser was asked to open, whatever drive it is on.

        Panel's navigation guard (``_dir_change``) reverts a directory outside
        ``root_directory`` — which defaults to the *initial* one, so a browser built with
        ``directory="."`` could not leave the workbench's folder. param forbids a negative
        precedence for user watchers, so this runs *after* the guard: the request has been
        reverted by then, and re-applying it once the root matches succeeds. The follow-up
        event carries a root that already matches, so it stops there.
        """
        if (root := Path(event.new).anchor) and root != files.root_directory:
            files.root_directory = root
            files.directory = event.new

    files.param.watch(_reanchor, "directory")

    def retarget(path: str) -> None:
        """Show *path* in the field **without** re-scanning or re-recording it.

        The pipeline resolves a cruise directory to its ``_raw`` anchor, so the text the
        user typed (``…/260711_Pionerskiy@i``) is not what is read
        (``…/260711_Pionerskiy@i/_raw``). Reported as "the path was not updated to _raw".
        The field now names the anchor, the way ``tcm_gui`` shows the anchor it picked.

        Silent on purpose: writing ``text.value`` would re-enter ``_commit`` and scan twice.
        """
        import param

        if text.value != path:
            with param.parameterized.discard_events(text):
                text.value = path
        lf.debug("path field retargeted to the resolved anchor {}", path)

    def remember() -> list[str]:
        """Persist the recents now — called on shutdown, where a failing write can log."""
        return _persist(list(text.options))

    return PathBar(
        text=text,
        root=pn.Column(
            views.bordered(pn.Row(text, browse, sizing_mode="stretch_width")),
            dialog,
            sizing_mode="stretch_width",
        ),
        retarget=retarget,
        remember=remember,
    )
