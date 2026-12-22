"""Expected workbench conditions — a category the shell logs without a stack trace.

A missing optional backend or a declared gap in a plugin is a *state the user is told
about*, not a bug.  ``Shell._run_job`` uses this to log one line and keep the session
alive; anything else still gets a full traceback, because that is how a real bug is
diagnosed.
"""

from __future__ import annotations


class ExpectedUnavailable(RuntimeError):
    """A capability the workbench knows it cannot offer right now.

    Subclasses keep their own base (``ImportError``, ``NotImplementedError``) so callers
    that already catch those keep working; the shell only needs this marker.
    """
