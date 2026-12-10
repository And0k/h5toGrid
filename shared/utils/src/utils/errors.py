import enum
import logging
from collections.abc import Callable
from functools import wraps
from typing import TypeVar


class Ex_nothing_done(Exception):
    def __init__(self, msg=""):
        self.message = f'{msg} => nothing done. For help use "-h" option'


class ProcessingCancelled(Exception):
    """User cancelled the running pipeline from the GUI.

    Raised at cooperative checkpoints (``csv_load._pause_point``) and re-raised
    past the per-config error handlers in ``cli.process_loading_yaml`` so the
    whole scan stops.  The GUI worker maps it to a cancelled result instead of
    an error dialog.
    """


class UserInputError(ValueError):
    """
    Known user-fixable error: show the message, suppress the traceback.

    marks a known, actionable configuration/data problem
    (e.g. ``input.time_ranges`` excludes every sample).  Callers (CLI, GUI worker,
    status surface) report only its message — never a traceback — because there is
    no code defect to diagnose.

    Used as user-facing error taxonomy for the TCM pipeline.
    """


@enum.unique
class ExitStatus(enum.IntEnum):
    """Portable definitions for the standard POSIX exit codes.
    https://github.com/johnthagen/exitstatus/blob/master/exitstatus.py
    """

    success = 0  # Indicates successful program completion
    failure = 1  # Indicates unsuccessful program completion in a general sense


A = TypeVar("A")

def fallible(*exceptions, logger=None) -> Callable[[Callable[..., A]], Callable[..., A | None]]:
    """
    Decorator (very loosely inspired by the Maybe monad and lifting) to return None if specified errors are caught
    :param exceptions: a list of exceptions to catch
    :param logger: pass a custom logger; None means the default logger,
                   False disables logging altogether.

    >>> @fallible(ArithmeticError)
    ... def div(a, b):
    ...     return a / b
    ... div(1, 2)
    0.5


    >>> res = div(1, 0)
    ERROR:root:called <function div at 0x10d3c6ae8> with *args=(1, 0) and **kwargs={}
    Traceback (most recent call last):
        ...
    File "...", line 3, in div
        return a / b

    >>> repr(res)
    'None'
    """

    def fwrap(f: Callable[..., A]) -> Callable[..., A | None]:

        @wraps(f)
        def wrapped(*args, **kwargs):
            try:
                return f(*args, **kwargs)
            except exceptions:
                (logger or logging).exception("called %s with *args=%s and **kwargs=%s", f, args, kwargs)
                return None

        return wrapped

    return fwrap


def rerase(msg_before, e: Exception):
    try:
        e.message = msg_before + e.message
    except AttributeError:  # no message attribute
        e.args = (msg_before,) + e.args
    raise


def standard_error_info(e):
    msg_trace = "\n==> ".join(s for s in e.args if isinstance(s, str))
    return f"{e.__class__}: {msg_trace}"
