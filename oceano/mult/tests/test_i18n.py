"""i18n: the workbench reuses the Tk translations and adds only its own keys."""

from __future__ import annotations

import pytest

from mult import i18n


def test_both_languages_are_available() -> None:
    assert set(i18n.STRINGS) == {"en", "ru"}


class TestTheFlagRespectsTheHost:
    """Floating over the page is right in the app view and wrong in marimo's editor.

    ``position: fixed`` pins the flag to the viewport, and the editor's own toolbar —
    the three marimo buttons — occupies that corner. The editor already offers a language
    control in its instruments panel, so the flag steps aside there and takes its place in
    the workbench's own first row instead of sitting on top of the host's chrome.
    """

    def test_the_flag_floats_in_the_app_view(self, monkeypatch) -> None:
        monkeypatch.delenv(i18n.EDIT_ENV, raising=False)
        assert not i18n.in_editor()

    def test_the_flag_goes_inline_in_the_editor(self, monkeypatch) -> None:
        monkeypatch.setenv(i18n.EDIT_ENV, "1")
        assert i18n.in_editor()

    def test_a_floated_picker_is_what_the_app_view_uses(self, monkeypatch) -> None:
        pytest.importorskip("panel")  # the picker builds widgets; headless has no panel
        from mult import i18n as mod

        monkeypatch.delenv(mod.EDIT_ENV, raising=False)
        import panel as pn

        assert isinstance(mod.locale_picker().root, pn.Column)

    def test_the_editor_picker_is_not_floated(self, monkeypatch) -> None:
        pytest.importorskip("panel")
        import panel as pn

        from mult import i18n as mod

        monkeypatch.setenv(mod.EDIT_ENV, "1")
        picker = mod.locale_picker()
        assert isinstance(picker.root, pn.widgets.MenuButton), "it joins the layout, unpinned"
        assert "position" not in (picker.root.styles or {}), "an inline control carries no style"


def test_every_language_carries_every_key() -> None:
    """A dropped translation key must fail here, not show an English word in a RU pane."""
    en, ru = i18n.STRINGS["en"], i18n.STRINGS["ru"]
    assert set(en) == set(ru), f"en-only: {set(en) - set(ru)}; ru-only: {set(ru) - set(en)}"


def test_tk_chrome_keys_are_reused_not_retyped() -> None:
    """Keys the Tk app already owns come from its YAML, so translations live in one place."""
    for lang in ("en", "ru"):
        assert i18n.STRINGS[lang]["run.pause"] == i18n.TK_STRINGS[lang]["run.pause"]
        assert i18n.STRINGS[lang]["log.status"] == i18n.TK_STRINGS[lang]["log.status"]


def test_workbench_keys_are_added_on_top() -> None:
    """The workbench's own labels are the ones missing from the Tk chrome."""
    assert i18n.STRINGS["en"]["workbench.language"] == "Language"
    assert i18n.STRINGS["ru"]["workbench.language"] == "Язык"
    assert i18n.STRINGS["en"]["workbench.undo"] == "Undo"


def test_label_falls_back_to_the_key() -> None:
    """An untranslated key renders as itself — never a KeyError mid-session."""
    assert i18n.label("en", "no.such.key") == "no.such.key"
    assert i18n.label("zz", "workbench.language") == i18n.STRINGS["en"]["workbench.language"]


def test_detect_returns_a_supported_language() -> None:
    assert i18n.detect() in {"en", "ru"}


@pytest.fixture
def _panel():
    pytest.importorskip("panel", reason="panel is not in this environment")


def test_bound_label_reacts_to_a_locale_change(_panel) -> None:
    """``pn.bind`` needs the locale passed explicitly; a closure would never re-render."""
    import panel as pn

    picker = pn.widgets.Select(options=list(i18n.STRINGS), value="en")
    label = pn.bind(i18n.label, picker, "workbench.language")
    assert label() == "Language"
    picker.value = "ru"
    assert label() == "Язык"


def test_locale_picker_is_one_menu_button_showing_only_the_flag(_panel) -> None:
    """One purpose-built widget, not a Column of a button and a hidden list.

    The reported session needed *two* clicks to reach the list and showed a floating panel in
    between: that panel was the ``description`` tooltip, and the extra click came from a
    hand-rolled ``Column(button, menu)`` toggle. ``pn.widgets.MenuButton`` *is* "a button that
    opens a list on click" — the flag is its face, the list is the browser's own, and it has no
    tooltip. Hand-rolling it was strictly worse.
    """
    import panel as pn

    lp = i18n.locale_picker()
    assert isinstance(lp.button, pn.widgets.MenuButton), "the purpose-built widget, not a toggle"
    assert lp.root.objects == [lp.button], "one widget — nothing else to click through"
    assert lp.button.label == i18n.flag_of(i18n.detect()), "the flag is the button's face"
    assert dict(lp.button.items) == i18n.FLAGS, "flag -> language, the same mapping"
    assert not hasattr(lp.button, "description"), "MenuButton has no tooltip — the stray panel is gone"


def test_the_menu_button_reports_the_chosen_language(_panel) -> None:
    """``clicked`` carries the item's *value*, which is what a caption follows.

    ``MenuButton`` has no ``value`` param, and ``Loc.current`` routes ``None`` through
    ``resolved_loc`` so "nothing chosen yet" means the detected session, not English.
    """
    lp = i18n.locale_picker()
    loc = i18n.Loc(picker=lp)
    assert lp.button.clicked is None  # nothing chosen: the detected locale applies
    assert loc.current == i18n.detect()

    lp.button.clicked = "ru"
    assert loc.current == "ru"


def test_every_offered_language_has_a_flag() -> None:
    assert set(i18n.FLAGS.values()) == set(i18n.STRINGS)


def test_a_builder_never_falls_back_to_english(_panel) -> None:
    """``loc: str = "en"`` made the path bar English inside a Russian session."""
    import panel as pn

    from mult import path_bar

    picker = i18n.locale_picker()
    assert path_bar.build_path_bar(lambda _v: None).text.label == i18n.label(
        i18n.detect(), "workbench.directory"
    )
    assert isinstance(picker.root, pn.Column)  # the float the layout places


def test_the_flag_face_follows_the_choice() -> None:
    """The reported bug: the list worked, but the button kept showing the old flag.

    Checked against **every** language in turn, not just the other one: an earlier version of
    this test asserted a single value and passed on a fallback, because on a Russian machine
    the "other" language happened to be the fallback flag. A test that can be satisfied by the
    default proves nothing.
    """
    pytest.importorskip("panel", reason="panel is not in this environment")
    lp = i18n.locale_picker()
    faces = {i18n.flag_of(code) for code in i18n.FLAGS.values()}
    assert lp.button.name in faces, lp.button.name

    for code in i18n.FLAGS.values():
        lp.button.clicked = code
        assert lp.button.label == i18n.flag_of(code), f"clicked {code!r} showed {lp.button.label!r}"


class TestLoc:
    """A caption must follow the flag; a builder that captured ``detect()`` never can.

    The reported regression was exactly that: ``i18n.label(i18n.detect(), key)`` read the
    machine locale once, at build time, so the MenuButton's own watcher repainted the flag
    while every caption in the workbench stayed frozen.
    """

    def test_a_loc_without_a_picker_resolves_to_a_plain_string(self, _panel) -> None:
        assert i18n.Loc(lang="ru").caption("workbench.language") == i18n.STRINGS["ru"]["workbench.language"]

    def test_a_bound_expression_in_a_string_param_does_not_survive(self, _panel) -> None:
        """The trap this design exists to avoid, pinned so nobody "rediscovers" it.

        ``Button(label=pn.bind(...))`` looks reactive and is not: Panel resolves the
        expression while setting the parameter, so the label is a plain ``str`` and a later
        language change moves nothing.  Only a *pane-returning* bind stays live.
        """
        import panel as pn

        lp = i18n.locale_picker()
        bound = pn.bind(i18n._lookup, lp.button.param.clicked, "workbench.language", "x")
        button = pn.widgets.Button(label=bound)
        assert not callable(button.label), "a resolved expression must not look like a live caption"
        assert button.label == i18n.label(None, "workbench.language")

    def test_a_widget_caption_follows_the_flag(self, _panel) -> None:
        import panel as pn

        lp = i18n.locale_picker()
        loc = i18n.Loc(picker=lp)
        button = loc.widget(pn.widgets.Button, "workbench.language")
        for lang in i18n.LANGS:  # both languages, so this machine's locale cannot mask a failure
            lp.button.clicked = lang
            assert button.label == i18n.STRINGS[lang]["workbench.language"], f"caption stuck in {lang}"

    def test_current_is_the_language_in_force_right_now(self, _panel) -> None:
        lp = i18n.locale_picker()
        loc = i18n.Loc(picker=lp)
        assert loc.current in i18n.LANGS, "nothing chosen: the detected session applies"
        lp.button.clicked = "ru"
        assert loc.current == "ru"

    def test_an_unknown_key_falls_back_to_the_given_name(self, _panel) -> None:
        """A tab caption must not leak ``workbench.<name>`` into the bar."""
        assert i18n.Loc(lang="en").caption("workbench.nope", fallback="nope") == "nope"

    def test_md_is_a_pane_whose_text_follows_the_flag(self, _panel) -> None:
        import panel as pn

        lp = i18n.locale_picker()
        md = i18n.Loc(picker=lp).md("workbench.stages", "probe-01")
        assert isinstance(md, pn.pane.Markdown)
        for lang in i18n.LANGS:
            lp.button.clicked = lang
            assert md.object == f"### {i18n.STRINGS[lang]['workbench.stages']}: probe-01"

    def test_md_without_a_picker_is_plain_text(self, _panel) -> None:
        import panel as pn

        md = i18n.Loc(lang="ru").md("workbench.stages", "probe-01")
        assert isinstance(md, pn.pane.Markdown)
        assert md.object == f"### {i18n.STRINGS['ru']['workbench.stages']}: probe-01"
