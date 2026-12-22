# Path bar

The browse + recents + commit→scan row. Its Tk counterparts — the two placeholders and
commit→rescan ([`PathField`](../../../tcm/docs/project_developer_guide/GUI/widgets.md#pathfield-_path_fieldpy)),
one browse button whose Shift picks files vs directory
([§Floating browse button](../../../tcm/docs/project_developer_guide/GUI/widgets.md#floating-browse-button-_browse_buttonpy)),
the recents list and its `n`/`N` keys
([§Numbered anchor dropdown](../../../tcm/docs/project_developer_guide/GUI/widgets.md#numbered-anchor-dropdown-_numbered_dropdownpy)) —
are tcm's; what follows is only what differs in the browser.

## No mode toggle — what was picked is the mode

Panel's `FileSelector` (`only_files=False`, the default) accepts directories as values, so one
Browse button + one dialog covers both Tk dialogs: `file_pattern` narrows the listing,
`value: list[str]` carries the multi-file case of `askopenfilenames`, the address bar
handles type-ahead. Chosen files bypass the pattern, as in Tk. The Shift polarity disappears
with the keyboard — rationale in
[path bar without a mode toggle](../reference/decisions.md#path-bar-without-a-mode-toggle); the
polarity it replaces is
[§Shift-aware icon](../../../tcm/docs/project_developer_guide/GUI/widgets.md#shift-aware-icon),
and how the pipeline classifies a typed mask as glob or regex is
[§Pattern interpretation](../../../tcm/docs/reference/config_tuning.md#pattern-interpretation).

Pure helpers: `placeholder_for` (dir mask vs `(f1|f2)` alternation), `file_filter_for`,
`join_pick` (single dir
→ itself, N files → alternation), `push_recent` (MRU-first, dedup, cap
`RECENT_CAP=10`), `is_path_present` (non-empty + exists; full `is_path_valid`
gating is an [M7 concern](../../../../.kilo/plans/1790116149143-mult-instant-lab-plan.md)).

`build_path_bar(on_commit)`: Enter on the text, ✔ Pick, or a recents pick all reach
`on_commit` — the same scan the Scan button drives (Tk: commit→rescan).

## Layout: the browser is a row of its own, hidden until asked

`build_path_bar` returns a named `PathBar(text, root)`; `root` is
`Column(bordered(Row(text, browse, recents)), dialog)` with `dialog.visible = False`.
Inline in the row, the `FileSelector` took a full pane of vertical *and* horizontal
space and crowded the recents dropdown — for a control used about once per session, and
the complaint was that it drowned the recents. Browse toggles it; a committed pick
closes it again.

The host reads `bar.text.value`, never `bar[0]` — the regression that made named access a rule is
in [a widget host reads widgets by name](../reference/decisions.md#a-widget-host-reads-widgets-by-name);
the click-Scan test in `tests/test_app.py` is what covers it.

## The tree follows the text field — and may go anywhere

Committing a path moves the browser there: `browsed_dir(value)` returns the directory
to show — the path itself if it is a directory, its parent if it is a file — and `None`
for a multi-file alternation or a path that does not exist, which leaves the listing as
it is. Without it the tree kept answering a question about the *previous* path.

The browser is **not** sandboxed to the workbench's own folder: `browsed_root(value)` anchors the
root on the committed path's drive (or share), and a watcher re-anchors on any absolute path the
browser is asked to open. `param`'s negative-precedence ban on user watchers is why the watcher
runs *after* Panel's guard and re-applies the request once the root matches. Rationale, the
concatenated-path symptom and the `@i` anchor case are in
[the file browser is not sandboxed to the workbench folder](../reference/decisions.md#the-file-browser-is-not-sandboxed-to-the-workbench-folder).

## Groups are bordered, and the locale floats

`views.bordered(*objects)` applies one shared rule (`views.GROUP_BORDER`) to every
group of controls that work together: instrument+Scan+Run, the path row, the table with
its Mute/Remove, the bars with Pause. The language selector is not in a row at all — see
[i18n](config_tree.md#the-language-selector-is-one-menubutton).

## The browser answers with what it is showing

FileSelector's address field is **navigation**, not selection: typing a path there sets
directory and leaves alue at []. So the pick button must not answer from alue alone —
picked_path(value, directory) takes the selection when there is one and the browsed directory
otherwise, or a cruise directory entered by typing would commit "" and be re-read as the
process working directory. The reasoning, and why the redundant `_commit` guard was removed, are
in [the browser answers with the directory it is
showing](../reference/decisions.md#the-browser-answers-with-the-directory-it-is-showing).

## The two paths, named

The bar's field is **Directory** (`workbench.directory`) — where `_raw` and the generated
`cfg_proc` live, used by both scan and Run; the config sheet's `input.path` row is the
**per-probe data file**, set by the scan and shown in the tab header
(`workbench.directory_hint`) beside the probe's stem. They are not two ways to say the same
thing: [two paths, one owner](../reference/decisions.md#two-paths-one-owner).