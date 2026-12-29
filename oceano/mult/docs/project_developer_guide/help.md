# Field help

`mult/help_view.py` answers one question: *what does this field do?* The Tk chrome answers
it twice, from `config_reference.md`, via a short line in the status bar and a long one on
dwell. The workbench reuses the **same tables** through
`tcm_gui._help.parse_reference` rather than parsing
its own copy: a second copy of a document that grows is a second thing to forget, and the Tk
help would still be right while the web help quietly went stale. The document's authoring
contract, and the field / `#### Detailed` / `<mode>` grammar `parse_reference` reads, belong to
tcm: [§Field detail sections](../../../tcm/docs/project_developer_guide/GUI/help_system.md#field-detail-sections-in-config_referencemd),
[§`config_reference.md` for programmatic display](../../../tcm/docs/project_developer_guide/doc_authoring.md#config_referencemd-for-programmatic-display-in-status-and-tooltips).

| Piece | Kind | What it owns |
|---|---|---|
| `entries_in(lang)` | pure + cached | the parsed reference for a language |
| `entry_in(path, lang)` | pure | `(short, body)`; `("", "")` for an undocumented path |
| `entry_for(path)` | pure | the same, in the detected language |
| `build_help(path, loc)` / `show_help(pane, path)` | widget | the pane beside the sheet |

## Two things `help_for_path` could not do, and why the module exists

- **Language.** `_help.help_for_path` resolves the language through `tcm_gui._i18n`, which
  is the *Tk app's* setting. Under the marimo host the flag belongs to `mult.i18n`, so a
  Russian sheet was showing English field help. `doc_path` + `parse_reference` are the
  public per-language pair, and the cache is local.
- **`mode` is a build tag, not a language.** `help_for_path(path, mode="noh5")` selects a
  `### noh5` section — passing a language there silently selects nothing.

An indexed row resolves to its field: the sheet shows `raw.time_ranges[0]`, the reference
documents `raw.time_ranges`. One regex, one rule, both surfaces — and a test pins that
they agree.

## Undocumented fields answer empty

`processing.nan_out.custom` is not in the reference. That is not an error: the sheet has rows
the reference does not describe, and a lookup that raised would break the page on an
undocumented field. The pane shows the field's name and the idle line instead.

## The idle line is a watched attribute

`loc.apply(help_pane, "object", ...)` — not `pn.bind`. `pn.bind` would re-evaluate on every
language change *and* on unrelated state, and a help pane that flickers while you move down
the sheet is worse than one that waits for the flag. The rule is the same one every other
caption in the workbench follows.

