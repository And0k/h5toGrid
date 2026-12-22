# Adding a control (and its captions)

A recipe for adding one control to the workbench so that it **follows the language flag** and
**works in both languages**. Written for anyone joining the module — a Python or marimo
programmer — who should not have to rediscover why a caption silently froze.

The rule in one line: **a caption is a key, never a string.** A literal in a builder is the
defect this page exists to prevent.

## 1 · Add the keys to both YAML files

`src/mult/str.yaml` (English) and `src/mult/str_ru.yaml` (Russian), under the existing
`workbench:` block:

```yaml
workbench.my_control: "My control"
```

Both files, same key, same order. `tests/test_i18n.py::test_every_language_carries_every_key`
fails on a key present in one and missing from the other, so a forgotten translation cannot
reach a Russian pane as an English word. That test already exists — you do not need to add it.

Keys the Tk app already owns (`run.pause`, `log.status`, `status.default`, …) are **not** to be
retyped: they are overlaid from `tcm_gui/str.yaml`, so one translation serves both GUIs. Check
`i18n.TK_STRINGS` before adding one.

## 2 · Take a `Loc`, never a language string

A builder signature must end in `loc: Any = None`, defaulting to `i18n.Loc()`:

```python
def build_my_pane(loc: Any = None):
    from mult import i18n

    loc = loc or i18n.Loc()
```

`i18n.label(i18n.detect(), key)` is **wrong** — `detect()` reads the machine's locale once — and
a bare `"en"` string cannot change at all. Both are the shipped defects, recorded with the
`Loc` cure in [a caption is a key, not a string](decisions.md#a-caption-is-a-key-not-a-string).

## 3 · Build the caption through `Loc`

Which method for which widget kind is tabulated under
[Every caption is a watched attribute](../project_developer_guide/config_tree.md#every-caption-is-a-watched-attribute);
the one choice this recipe has to make is the factory: `loc.widget` takes `partial(pn.widgets.X, …)`
because Panel widgets are keyword-only, and a plain attribute (a Bokeh figure title, a status
line) goes through `loc.apply`/`loc.current` instead.

## 4 · Compose it in `app.build_workbench`

Pass the workbench's own `loc` — the one built from the flag:

```python
my_pane_obj = my_pane.build_my_pane(loc)
```

A builder that creates its own `i18n.Loc()` is **detached**: it resolves once at build time and
never repaints — the reported bug, in
[a caption is a key, not a string](decisions.md#a-caption-is-a-key-not-a-string).

## 5 · Let the sweep test find it

`tests/test_app.py::test_no_caption_in_the_layout_is_frozen_in_the_language_it_was_built_in`
walks the composed pane, finds every widget carrying a `workbench.*` caption, and flips the
flag through every language. A new control in the always-present chrome is covered **without
being listed anywhere**.

Two blind spots, each with its own test, because those panes are built only once a probe is
loaded and the sweep cannot reach them:

- `test_the_selector_panes_captions_follow_the_flag_too`
- `test_the_calibration_pane_s_captions_follow_the_flag_too`

If your control appears only after a scan or a fit, add it to the matching test.

## Checklist

- [ ] key added to **both** `str.yaml` and `str_ru.yaml`
- [ ] not a key `tcm_gui` already owns
- [ ] builder takes `loc`, defaults to `i18n.Loc()`
- [ ] caption built by `loc.widget` / `loc.apply` / `loc.md` / `loc.caption` — no literals
- [ ] `app.build_workbench` passes the workbench's `loc`
- [ ] covered by the sweep, or by one of the two on-demand tests
- [ ] `pixi run -e mult python -m pytest oceano/mult/tests -q`

## Field-name captions are exempt

A control that sets a config field is captioned with **that field's name** — `mad_threshold`,
`robust` — and is deliberately not translated. A caption that disagreed with the field it sets
would be worse than an untranslated one.
