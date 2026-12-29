# Config tree and i18n

Three small layers the shell composes: the editable config sheet with its undo
history, the locale switch, and the Run validation gate. None is a general
framework — each is the minimum that does the job.

## The config sheet and its history

`build_config_sheet(cfg, on_edit/on_undo/on_redo, loc)` returns
`(table, history, pane)` — a `Tabulator` of flat dotted rows plus its own
undo/redo buttons and help Markdown in one column:

| Operation | Behaviour |
|---|---|
| `record(cfg)` | appends a snapshot; `False` when the state is unchanged (no empty undo step) |
| `current()` | the state at the cursor |
| `undo()` / `redo()` | step and return the new current state; a no-op at either end |
| `can_undo` / `can_redo` / `depth` | what the buttons show |

Rows are `{path, value, state, default}`: `flatten` expands one list level to
indexed leaves (`raw.time_ranges[0]`) because `OmegaConf.select`,
`OmegaConf.update` and `default_for_path` all parse `[i]` — one spelling covers
reading, writing and the default lookup. A matrix row
(`coefficients.Ag[0]`) stays one row: its default is the whole
row. Containers are not rows.

`field_state` is `invalid` > `modified` > `at_default`, rendered as text marks
(`✗`/`·`/`=` — Tabulator has no per-cell colour API). A `None` default reads as
`""` (a cleared row is at-default, not modified); a `dict` default is
`NO_DEFAULT` (the container's state is its children's). `violations()` runs the
`CHECKS` table (`exists` for `raw.path`/`coefficients.path`,
`sorted` for `raw.time_ranges` and both correction windows) and is the list
the Run gate reads.

- **A new edit after an undo discards the redo tail.** Undo then typing is a *branch*;
  replaying the abandoned future would contradict what the user just did.
- **The history is bounded** (`HISTORY_LIMIT = 100`) and drops the **oldest** state —
  the head is never discarded, so the visible config is always reachable.
- **A malformed edit expression is ignored mid-typing.** A half-typed cell must not
  crash the sheet; `history.record`'s identical-state suppression keeps it out of
  the undo stack.
- **The state-column refresh suppresses its own watcher** (`param.discard_events`):
  rewriting `table.value` re-fires the edit watcher, which recomposes the config
  and walks OmegaConf parents recursively — without the guard the first edit ends
  in `RecursionError`.
- Callbacks (`on_edit`/`on_undo`/`on_redo`) receive the current config after the
  transition, so the host persists the write and re-gates Run through the same
  path as an undo.
- Clicking a row (not hovering — Tabulator has no hover event) shows
  `tcm_gui._help.help_for_path` for the dotted path in the Markdown sink.
- `_path_exists` is ported from `tcm_gui.sheet.style` (two lines): that module's
  package imports `tksheet`, so the check cannot be imported headless. Pinned by
  a test.
- Snapshots are plain YAML strings — no framework undo machinery and no OmegaConf
  internal state. `OmegaConf.load` takes a *path*, so `current()` parses the text with
  `yaml.safe_load` and re-wraps it.

Probes without YAML fall back to `build_config_tree` (the generic `JSONEditor`
over the same history shape).

The `Tabulator` is built with a fixed `SHEET_HEIGHT`, so a cruise config's few
hundred rows scroll *inside* the pane. Unbounded, the grid pushed the undo row,
the field help and the panes below it off the bottom of the window — the report
was "the configurations appear one under another and are very long". A height
rather than a row count because the rows are variable-height (a matrix row is a
list), so only a box is predictable.

## The config has two forms and one normaliser

`tcm_gui` hands this module **`DictConfig`** objects, and so does every test that
builds a config through `OmegaConf.create`. The workbench's own caller hands over
a **plain `dict`** — `shell.scan` stores `to_container` output in
`Candidate.cfg`, which is annotated `dict`. Two functions accept either, and they
are the only two that may:

| Function | Why the raw form cannot be used |
|---|---|
| `plain(cfg)` | `to_container` accepts only a config object: on the dict it raises `ValueError: Input cfg is not an OmegaConf config object`. It also resolves and reduces every leaf with tcm's own `to_omegaconf_compatible_types`. |
| `as_config(cfg)` | `OmegaConf.select` calls `_resolve_key_and_root` on what it is given, so a dict raises `AttributeError` there rather than answering. A `DictConfig` is returned unchanged, so a caller that already wrapped pays nothing. |

`snapshot` is `plain` + `to_yaml`, and both halves were needed — each fixed a
failure the other did not:

- **container form** — `ConfigHistory.__init__` raised inside the rail's `active`
  watcher. Panel *logs and swallows* a failing watcher, so nothing crashed: the
  rail switched configuration and the page kept its "select a configuration"
  placeholder. The report was "the configurations are empty".
- **leaf types** — `processing.run` composes `coefficients.path`,
  `write.tsv.text_path` and `_yaml_path` as `Path` (measured on a real cruise: three per row).
  `OmegaConf.to_yaml` emits `!!python/object/apply:pathlib.WindowsPath` for one,
  and `yaml.safe_load` — which `current()` uses to re-read every snapshot —
  refuses it. A config that round-trips through YAML can only hold scalars.

The leaf rule is **tcm's**, not a second copy: `config_yaml.update_run_yaml`
already calls the same function for the Run pre-write, so the sheet and the writer
answer one question — what may a config contain — the same way.

**Why 500 tests could not see it.** Every test built the `DictConfig` form. The
gap is now pinned from the *other* side: `TestConfigForm` is parametrized over
both, and `test_a_path_leaf_survives_the_yaml_round_trip` snapshots a config with
`Path` leaves. The general rule for this suite: a test that only ever builds the
form `tcm_gui` passes is not testing the workbench's contract.

## The Run validation gate

`views.run_ready(frame, states, bad)` = an explicit checkbox choice exists
(`run_choice`, muted excluded) AND the violation list is empty. A selected but
invalid probe must not run — the Tk `is_path_valid + is_dates_valid` line
composed with the choice gate. `app.py` keeps the selected probe's violations in
`bad[:]`, refreshed on sheet edit/undo/redo and on probe switch.

## i18n is one translation source

The workbench **reuses the Tk chrome's YAML** rather than typing a second set. Each
language is:

```text
tcm_gui/str{,_ru}.yaml   (chrome keys the desktop app already owns: run.pause, log.status, …)
        +
mult/src/mult/str{,_ru}.yaml   (workbench keys: language, undo, redo, regions, promote, …)
        = STRINGS[lang]
```

So a translator edits one place per language, and a key present in one language but not the
other fails `test_every_language_carries_every_key` instead of surfacing as an English
word in a Russian pane. `test_tk_chrome_keys_are_reused_not_retyped` fails if the overlay
ever stops inheriting the Tk mapping.

- `label(loc, key)` falls back to the key itself — an untranslated string must never
  raise mid-session.
- `detect()` reuses `tcm_gui._i18n.resolve_lang`, i.e. the same `LANG`/locale decision as
  the desktop app, clamped to what the workbench ships.
- **A caption is a watched attribute, not a bound expression** — see
  [Every caption is a watched attribute](#every-caption-is-a-watched-attribute).

## The language selector is one MenuButton

`i18n.locale_picker()` returns a `LocalePicker(root, button)` over a single
`pn.widgets.MenuButton` floated over the workbench's top-right corner. The flag is the
button's face (`label`), `items` is the flag-to-language mapping (`i18n.FLAGS`), and the
language arrives on `clicked` - `MenuButton` has no `value` param. `FLAG_CSS` only
resizes the button box; the dropdown arrow stays, because it is the affordance that says
"clicking me opens something".

Two earlier attempts were worse in ways no test could see. A `Select` restyled with CSS can
never remove the browser's own option list, so the list was always there. A `Column` of a
Button plus a hidden `Select` needed **two** clicks and painted a `description` tooltip
that read as a stray panel under the flag - `MenuButton` has no `description` param at
all. A control that already exists should be used, not rebuilt from a Column and a boolean.

`label(None, key)` resolves through `resolved_loc`, so "nothing chosen yet" means the
detected session rather than a silent English.

## Adding a control

The procedure for a new captioned control - keys in both languages, Loc rather than a
language string, which Loc method per widget kind, and the test that covers it - is
[adding a control](../reference/adding_a_control.md). The language key parity test already
exists (`test_every_language_carries_every_key), so a forgotten translation fails on its own.

## Every caption is a watched attribute

Why captions travel as a key and a `Loc` handle rather than a string — the build-time
`detect()` freeze, and the measured fact that `Button(label=pn.bind(...))` resolves the
expression while *setting* the parameter, leaving a plain `str` — is the decision record's:
[a caption is a watched attribute, not a bound expression](../reference/decisions.md#a-caption-is-a-watched-attribute-not-a-bound-expression).
The `Loc` surface and the per-widget-kind choice are in
[the language selector is one MenuButton](#the-language-selector-is-one-menubutton) below.

| | |
|---|---|
| `Loc.caption(key, fallback=)` | the caption for the language in force **now** — a plain string |
| `Loc.apply(obj, attr, key)` | point an attribute at a caption, and keep it there |
| `Loc.widget(factory, key)` | build a widget whose `label` is a caption, and watch it |
| `Loc.md(key, tail)` | a `### {caption}: {tail}` header pane whose `object` is watched |
| `Loc.current` | the language in force, for text composed at call time (a status line) |

`Loc.apply` is the single door into reactivity, so "which param is watched" is answered in
one place. With no picker attached — every headless test — each method is a plain value, so
the builders are usable without a flag.

One surface cannot be watched: a `pn.Tabs` caption is a plain string in a private list, so
the host rebuilds the bar on a language change (`app._rebuild_tabs` is registered on
`clicked`) rather than pretending otherwise.


## Tests

`tests/test_config_tree.py` covers the history: transitions including the
no-op ends, the redo-tail discard, the identical-state suppression, the bound, a
YAML round trip, dotted-path reads, and the JSON-tree editor. [`tests/test_config_sheet.py`](testing.md#suite-map)
covers the surface: flatten/defaults/states, the `CHECKS` violations (missing
path, `<…>` sentinels, glob zero-match, descending/unparseable dates, correction
windows), doc-driven help, the `run_ready` gate, **both config forms**
(`TestConfigForm`, plus the sheet built from a plain `dict`) and the `Path`-leaf
round trip, and the widget (history + host notify, state recompute, undo/redo
buttons). [`tests/test_i18n.py`](testing.md#suite-map)
covers the four i18n contracts. The `param.discard_events` guard was found by a
`RecursionError` on the first live edit — removing it fails two tests.

The rendered half — that selecting a rail entry reaches *that* configuration's
sheet and metadata — is only in
[`test_browser_ui.py`](../../tests/test_browser_ui.py), and it is where the empty
configuration was finally visible: a model test cannot see a placeholder.

## Not built yet

What this page does not own: the per-instrument tab bar is
[tab_bar.md](tab_bar.md), and the browsable help layer over the per-field help is
[help.md](help.md). Both are built; what remains is in
[Planned architecture](planned.md).
