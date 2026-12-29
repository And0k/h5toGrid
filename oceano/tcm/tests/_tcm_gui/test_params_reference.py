"""``parameters_reference``: the plot legend's doc-driven channel definitions.

Covers the shared parser's per-document section registration, the automatic
field-name folding (display labels like ``Gz - 1`` become lookup keys without a
hand-written alias), and completeness of both localized documents against the
channel registries the legend builds from.
"""

from __future__ import annotations

import pytest

from tcm_gui import _help
from tcm_gui.plot.data import COMPUTED_CHANNEL_ORDER, RAW_CHANNEL_ORDER, channel_label


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("Ax", "Ax"),
        ("P_counts", "P_counts"),
        ("Gz - 1", "Gz-1"),
        ("Az - 1", "Az-1"),
        ("|G| - 1", "G-1"),
        ("|V|", "V"),
        ("Ψ°", "Ψ"),
        ("θ°", "θ"),
    ],
)
def test_field_key_folds_display_names(text, key):
    """Identifiers stay verbatim; notation a table cannot hold folds to one key."""
    assert _help.field_key(text) == key


def test_field_key_keeps_case_distinct():
    """Speed magnitude ``|V|`` and north component ``v`` must not collide."""
    assert _help.field_key("|V|") != _help.field_key("v")


def test_parse_reference_registers_only_given_sections():
    """The parser scans the sections of the document it is asked to parse."""
    text = (
        "## `channels`\n\n"
        "| Parameter | Definition |\n"
        "|---|---|\n"
        "| `Gz - 1` | deviation |\n"
        "| `|G| - 1` | magnitude |\n"
    )
    entries = _help.parse_reference(text, field_sections={"channels"})
    assert entries["channels.Gz-1"].short == "deviation"
    assert entries["channels.G-1"].short == "magnitude"
    assert _help.parse_reference(text) == {}, "channels is not a config_reference section"


@pytest.mark.parametrize("lang", ["en", "ru"])
def test_every_legend_channel_has_a_definition(monkeypatch, lang):
    """Both localized references document every name the legend can show."""
    monkeypatch.setattr(_help, "resolve_lang", lambda: lang)
    assert _help.params_reload_cache(lang), f"parameters_reference_{lang}.md must parse"
    for name in RAW_CHANNEL_ORDER:
        label = channel_label(name, raw=True)
        assert _help.channel_help(label), f"raw channel {name} ({label!r}) is undocumented"
    for name in COMPUTED_CHANNEL_ORDER:
        label = channel_label(name, raw=False)
        assert _help.channel_help(label), f"computed channel {name} ({label!r}) is undocumented"


def test_undocumented_channel_is_empty():
    """An unknown name yields no hint: the legend keeps only its shared text."""
    assert _help.channel_help("no such channel") == ""
