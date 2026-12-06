"""Instrument registry."""

from __future__ import annotations

from . import tcm

REGISTRY = {"tcm": tcm}


def get_instrument(name: str = "tcm"):
    return REGISTRY.get(name)
