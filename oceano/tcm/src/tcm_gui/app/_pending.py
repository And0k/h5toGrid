"""Small Tk ``after`` job helpers shared by app mixins."""

from __future__ import annotations

from contextlib import suppress


def _cancel_pending(root, holder: object, attr: str) -> None:
    """Cancel one pending ``after`` job stored as *attr* on *holder*."""
    if (job := getattr(holder, attr, None)) is not None:
        with suppress(Exception):
            root.after_cancel(job)
        setattr(holder, attr, None)


def _schedule_pending(root, holder: object, attr: str, delay: int, callback) -> None:
    """Replace the pending *attr* job with *callback* after *delay* milliseconds."""
    _cancel_pending(root, holder, attr)
    setattr(holder, attr, root.after(delay, callback))
