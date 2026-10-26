"""Vertical-tab sizing policy — shared by ``tcm_gui``'s Tk rail and ``mult``'s Panel rail.

A vertical rail of configurations has one problem that both toolkits hit identically: the
entries are as long as their labels, so the strip's total length follows the *labels*, not
the space available. The policy below turns a label-length ideal plus a height budget into
a per-entry allocation, and nothing in it knows whether the pixels came from Tk or a
browser.

**Origin — ``tcm_gui/_tab_rail.py``.** The Tk rail grew this in place (waterfill, then a
selected-tab guarantee, then capped growth) and the arithmetic was correct but unreachable:
the workbench was about to re-derive a *second* copy in Panel, where it would drift from
the first on the first bug fix. It is here instead, with the toolkit parts left as
parameters.

Two rules the policy encodes, and why they are not obvious:

- **The selected entry shows its whole label.** Everything else is negotiable, so the
  budget is spent on the selected entry first (:func:`allocate` calls
  :func:`_ensure_selected_full` last). Users identify "which config am I editing" by the
  name, so that name must never be the thing that got squeezed.
- **Growth is capped, shrinkage is floored.** Capped growth keeps a three-entry rail from
  inflating to fill a tall window with empty bands; the ``min_h`` floor keeps every entry
  at least a few characters wide — an entry thinner than its own text is worse than a
  slightly over-long rail, because it is unreadable rather than merely untidy.

Measurement is a parameter, not an assumption: Tk hands in ``tkfont.Font.measure`` and the
browser hands in a pixel-per-character estimate. Both are monotonic in label length, which
is all :func:`fit_middle` needs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

#: Floor for a compressed inactive entry — logical px in Tk, CSS px in the browser.
MIN_H: int = 32
#: Most a single entry may grow, in the same unit as :data:`MIN_H`.
GROW_CAP: int = 48
#: Share of an entry's own size that growth may consume, in percent — the rest of a
#: surplus is deliberately left empty rather than distributed.
GROW_SHARE_PCT: int = 35


def _compress(ideal: Mapping[str, int], budget: int, selected: str | None, floor: int) -> dict[str, int]:
    """Distribute *budget* over *ideal*: waterfill above the floor, even split below it.

    Enough room for every floor: the smallest entries freeze at their ideal first and the
    rest share what is left, so a two-line stem keeps both lines while a one-line stem
    gives up nothing.

    Not enough: every entry gets a share proportional to its ideal, with the selected one
    weighted :data:`SEL_WEIGHT`. Proportional (rather than equal) because a rail of equal
    bands would give a short label the room a long one needs, and truncating the *long*
    entry is what loses the device id. **No entry ever reaches zero** — an invisible entry
    cannot be selected, and the rail would silently shrink.
    """
    n = len(ideal)
    if n == 0:
        return {}
    if budget < n * floor:
        sel_count = 1 if selected and selected in ideal else 0
        n_others = n - sel_count
        num, den = SEL_WEIGHT
        per_tab = budget // (n_others + (sel_count * num) // den)
        bonus = max(per_tab // (den - num), 1)
        sel_h = min(per_tab + bonus, budget - n_others) if sel_count else 0
        remaining = budget - sel_h
        base_others = remaining // max(n_others, 1)
        rem = remaining - base_others * n_others
        result: dict[str, int] = {}
        if selected and selected in ideal:
            result[selected] = max(sel_h, 1)
        for name in ideal:
            if name == selected:
                continue
            result[name] = base_others + (1 if rem > 0 else 0)
            rem -= 1
        return result

    pool = sorted(ideal, key=ideal.__getitem__)  # smallest first: they freeze at ideal
    heights: dict[str, int] = {}
    remaining = budget
    for i, name in enumerate(pool):
        share = remaining // max(n - i, 1)
        heights[name] = min(ideal[name], max(share, floor))
        remaining -= heights[name]
    return heights


def _ensure_selected_full(
    heights: dict[str, int], selected: str | None, need: int, budget: int
) -> dict[str, int]:
    """Lend the selected entry room up to *need*, paid for by the others.

    Debited one pixel per entry in turn rather than tallest-first: taking from the largest
    repeatedly drives one neighbour to 1 px while its siblings stay full, which looks like
    a bug even though the arithmetic is right.

    When the rail cannot hold ``need`` at all, the others are pinned at 1 px and the
    selected entry takes the remainder — still truncating, which is the honest outcome
    rather than dropping the label.
    """
    if not selected or heights.get(selected, 0) >= need:
        return heights
    n = len(heights)
    if budget >= need + (n - 1):
        deficit = need - heights[selected]
        heights[selected] = need
        others = [k for k in heights if k != selected]
        while deficit > 0 and any(heights[k] > 1 for k in others):
            for k in others:
                if deficit <= 0:
                    break
                if heights[k] > 1:
                    heights[k] -= 1
                    deficit -= 1
        return heights
    for k in heights:
        if k != selected:
            heights[k] = 1
    heights[selected] = max(budget - (n - 1), 1)
    return heights


#: Weight multiplier for the selected entry in extreme shortage (6/5 = +20%).
SEL_WEIGHT: tuple[int, int] = (6, 5)
#: Below this many characters' worth of room, :func:`fit_middle` drops the ellipsis and
#: returns a bare suffix — at that size head and tail are indistinguishable anyway.
ELLIPSIS_MIN_CHARS: int = 6


def allocate(
    ideal: Mapping[str, int],
    budget: int,
    *,
    selected: str | None = None,
    min_h: int = MIN_H,
    grow_cap: int = GROW_CAP,
    need_selected: int = 0,
) -> dict[str, int]:
    """Per-entry heights for a vertical rail, from label ideals within *budget*.

    :param ideal: each entry's height if nothing constrained it (measured label + padding);
    :param budget: the height actually available. The three regimes, in order:

    - **Surplus** — every entry grows, but a single entry may add at most
      ``min(grow_cap, grow_share_pct% of its own size)``, so a short rail does not inflate
      into a column of empty bands.
    - **Shortage, room for the selected entry** — the selected entry keeps its ideal and the
      others are compressed around it.
    - **Shortage, not even that** — everyone is compressed together, then the selected
      entry is re-raised to *need_selected* by :func:`_ensure_selected_full`.

    :param need_selected: the height at which the selected entry shows its label *``whole``*;
    pass ``0`` when the caller does not guarantee it. Keys come back in *ideal*'s order.
    """
    if not ideal:
        return {}
    heights = dict(ideal)
    if selected in heights:
        heights[selected] = max(heights[selected], need_selected)

    total = sum(heights.values())
    if total < budget:
        surplus = budget - total
        return {
            name: h + min(min(grow_cap, h * GROW_SHARE_PCT // 100), h * surplus // max(total, 1))
            for name, h in heights.items()
        }

    n = len(heights)
    sel = selected if selected in heights and n > 1 else None
    if sel is not None and heights[sel] + (n - 1) * min_h <= budget:
        sel_h = min(heights[sel], budget)
        rest = _compress({k: v for k, v in heights.items() if k != sel}, budget - sel_h, sel, min_h)
        return _ensure_selected_full({sel: sel_h, **rest}, sel, need_selected, budget)
    return _ensure_selected_full(_compress(heights, budget, sel, min_h), sel, need_selected, budget)


def fit_middle(text: str, measure: Callable[[str], float], max_len: float, ellipsis: str = "…") -> str:
    """Shorten *text* to *max_len* as measured by *measure*, keeping head **and** tail.

    Configuration stems share long prefixes (``260711_…``), so head-only truncation hides
    the device and tail-only hides the date. Middle keeps both partly readable, with the
    head getting the extra character on odd splits — the date is what tells two same-day
    devices apart at a glance.

    Two escapes, both because a rail that *looks* full but reads wrong is worse than a
    short one:

    - under ~:data:`ELLIPSIS_MIN_CHARS` characters of room the ellipsis is dropped and a
      bare suffix returned — at that size head and tail are the same pixels;
    - when nothing fits, the result is ``""`` rather than a lone ellipsis.
    """
    if measure(text) <= max_len:
        return text
    if measure(ellipsis + "n" * (ELLIPSIS_MIN_CHARS - 1)) > max_len:
        tail = text
        while tail and measure(tail) > max_len:
            tail = tail[1:]
        return tail

    def candidate(kept: int) -> str:
        head, tail = (kept + 1) // 2, kept // 2
        return text[:head] + ellipsis + (text[len(text) - tail :] if tail else "")

    lo, hi, best = 0, len(text), 0
    while lo <= hi:  # binary search on kept length: longest middle that fits
        mid = (lo + hi) // 2
        if measure(candidate(mid)) <= max_len:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return candidate(best) if best > 0 else ""
