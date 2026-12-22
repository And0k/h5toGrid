"""Tab state: select / mute / remove / progress fill — pure, no panel.

Tk source: ``tcm_gui/_tab_rail.py`` (state + fills), ``tcm_gui/app/pages.py``
(select/context/remove/mute), ``tcm_gui/app/run.py`` (muted excluded from stems).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Final

#: Glyph width of the progress fill in the row label — six keeps the label under a
#: 10-character stem plus two dots.
FILL_CELLS: Final = 6


@dataclass(frozen=True, slots=True)
class TabState:
    """One row's chrome: selection, mute filter, dirty dots, progress fill."""

    stem: str
    selected: bool = False
    muted: bool = False
    dirty_cfg: bool = False
    dirty_meta: bool = False
    state: str = "pending"  # pending | running | done | error
    frac: float = 0.0

    @property
    def label(self) -> str:
        """Dirty dots prefix, progress fill, stem, muted marker — the rail cell in text.

        The fill is omitted while ``pending``: the bank has never run for this row, and a
        0 % bar on every freshly scanned probe is noise, not information.
        """
        dots = ("●" if self.dirty_cfg else "") + ("◐" if self.dirty_meta else "")
        fill = f"{'▰' * round(self.frac * FILL_CELLS)}{'▱' * (FILL_CELLS - round(self.frac * FILL_CELLS))} "
        return f"{dots}{fill if self.state != 'pending' else ''}{self.stem}{' ⏸' if self.muted else ''}"


def select(tabs: list[TabState], stem: str) -> list[TabState]:
    """One selected tab; unknown *stem* leaves the list unchanged (pane keeps old)."""
    if not any(t.stem == stem for t in tabs):
        return tabs
    return [replace(t, selected=t.stem == stem) for t in tabs]


def remove(tabs: list[TabState], stem: str) -> list[TabState]:
    """Drop *stem*; a removed selection advances to the next survivor."""
    kept = [t for t in tabs if t.stem != stem]
    if kept and not any(t.selected for t in kept):
        kept[0] = replace(kept[0], selected=True)
    return kept


def set_muted(tabs: list[TabState], stem: str, muted: bool) -> list[TabState]:
    """Flip the mute flag only — filtering happens at run-stem collection."""
    return [replace(t, muted=muted) if t.stem == stem else t for t in tabs]


def toggle_muted(tabs: list[TabState], stems: Sequence[str]) -> list[TabState]:
    """Per-row Enable↔Disable menu of the Tk rail — each row flips its own flag."""
    wanted = set(stems)
    return [replace(t, muted=not t.muted) if t.stem in wanted else t for t in tabs]


def muted_stems(tabs: Sequence[TabState]) -> set[str]:
    """The exclusion set both Run rules share: mute lives here, once."""
    return {t.stem for t in tabs if t.muted}


def run_stems(tabs: list[TabState]) -> list[str]:
    """Ordered stems minus muted — the Tk ``_on_run`` stems line, session-scoped."""
    drop = muted_stems(tabs)
    return [t.stem for t in tabs if t.stem not in drop]


def apply_progress(tabs: list[TabState], snaps: dict[str, tuple[str, float, str, int]]) -> list[TabState]:
    """Merge ``ProgressBank.snapshot_all`` ({cfg: (state, frac, …)}) by stem."""
    return [replace(t, state=snaps[t.stem][0], frac=snaps[t.stem][1]) if t.stem in snaps else t for t in tabs]


def progress_moved(tabs: Sequence[TabState], snaps: dict[str, tuple[str, float, str, int]]) -> bool:
    """True when a snapshot would change any row's fill — the poll's repaint guard.

    Only the first two snapshot fields are compared: ``stage`` and ``lvl`` are not
    drawn, and a repaint for them would cost a full table rebuild per tick.
    """
    return any((snaps[t.stem][0], snaps[t.stem][1]) != (t.state, t.frac) for t in tabs if t.stem in snaps)
