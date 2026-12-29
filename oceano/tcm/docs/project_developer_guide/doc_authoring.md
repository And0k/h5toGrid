# Documentation Authoring Contract

Requirements for Markdown documents so they render identically in the built-in
documentation viewer you can start through links in "?"-button → About window (implemented in
[`tcm_gui/browser/`](../../src/tcm_gui/browser/)) and on GitHub. The viewer is fully offline:
marked (GFM CommonMark) + MathJax 4 + highlight.js are vendored (generated into
[`_build/browser-runtime/`](../../_build/browser-runtime/) by
[`browser/vendor.mjs`](../../browser/vendor.mjs)); nothing is fetched from the Internet.

## Math

Same syntax as GitHub (https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions):

| Form | Delimiters | Use |
|---|---|---|
| Inline | `$ ... $` | math inside prose: `$E = mc^{2}$` — no space right after/before the dollars |
| Display | `$$ ... $$` | standalone equation blocks (blank line before/after) |
| Inline with Markdown-conflicting syntax | `` $` ... `$ `` | GitHub's math-code-span: use when the TeX contains backticks, `\{`, `|`, or other CommonMark-active characters: `` $`\mathbf{U}_{G0}`$ `` |

- TeX inside code spans/fences stays literal (the viewer shields code first) —
  use a code span when the literal characters are the point.
- GitHub renders math through its own macro allow-list, not the full MathJax
  set — it rejects e.g. `\operatorname` ("macros are not allowed"). Use the
  portable spelling: `\mathrm{atan2}` instead of `\operatorname{atan2}`.
- In inline LaTeX, use explicit braces for all subscripts and superscripts,
  even when the index consists of a single character:
  - write `$\mathbf{U}_{G}$`, not `$\mathbf{U}_G$`;
  - write `$x^{T}$`, not `$x^T$`.
  This is standard TeX grouping hygiene; Markdown reinterpretation is
  prevented by the `$`…`$` form below, not by braces.
- Use GitHub's `$...$` syntax for simple inline mathematical expressions.
- Use GitHub's `$`...`$` syntax for inline expressions containing characters
  that may overlap with Markdown syntax, such as `_`, `*`, `[`, `]`, `|`
  (and TeX `{...}` groups, e.g. `\mathbf{U}_{G0}`, or letters past the first
  character of a sub/superscript) — e.g.
  `$`\mathbf{U}_{G} = [U_{Gx}, U_{Gy}, U_{Gz}]^{T}`$`.
  For consistency, the `$`...`$` form may be used for all inline LaTeX.
- Display equations use `$$...$$`, with the opening and closing `$$` on separate
  lines (no fenced `math` block — neither GitHub nor the local viewer supports
  it as a math environment).
- `$...$` is not recognized when the opening `$` is followed by whitespace
  (currency amounts like `$ 100` stay literal). Inside math `\$` gives a
  literal dollar; in plain text an unpaired `$` stays literal, but two `$` in
  one paragraph can pair accidentally — prefer a code span or a word instead.
- **Never** leave ASCII math in prose: `h = A^-1 (F u) + b`, `S^2`, `sum_i`
  render verbatim. Convert to TeX: `$h = A^{-1} (F u) + b$`.
- Prefer `\text{}` for words inside formulas; `\mathbb{R}`, `\lfloor\rfloor`,
  `\begin{cases}` are supported (full TeX via MathJax).

## Code

- Fenced blocks **always with a language tag** — the tag drives highlight.js:

  ````markdown
  ```python
  def f(x): ...
  ```
  ````

  Supported tags include: `python`, `bash`, `powershell`, `dos`, `yaml`, `json`,
  `toml`, `ini`, `text` (no highlighting — alignment-safe for ASCII diagrams,
  trees, tabular traces).
- **No indented (4-space) code blocks**: CommonMark renders them, but without
  highlighting, and they are ambiguous with list continuation. They are also the
  classic trap for pasting math — an equation indented 4 spaces silently becomes
  a monospace block instead of a display formula. Use fences or `$$`.
- Inline identifiers in backticks: `solve_optimal_weights`, `raw.path`.

## Links

- **Relative to the document's own directory** — the viewer resolves against the
  file's location, not the server root. From `docs/reference/`:

  | Target | Link |
  |---|---|
  | sibling doc | `config_tuning.md` |
  | other section | `../user_guide/processing.md` |
  | package source | `../../src/tcm/format.py` |
  | build scripts | `../../scripts/tcm_proc.py` |
  | sibling project | `../../../meta_finder/docs/reference/io_formats.md` |

  Source lives under [`src/tcm/`](../../src/tcm/) — `../../tcm/x.py` does not exist (a historical
  batch of such links 400'd in the viewer).  Sibling-project links (e.g.
  [`meta_finder/`](../../../meta_finder/)) traverse up to `REPO_ROOT` — allowed because
  `DocumentationBrowser` includes both `resource_root()` and `REPO_ROOT` in
  its default `allowed_roots`.
- **Heading anchors**: GitHub slugs — lowercase, punctuation dropped, each space
  → `-`; or explicit `{#my-id}` suffix on the heading. Cross-file:
  `io_formats.md#file-name-parsing`.
- **Source line anchors**: `file.py#L42` scrolls the source view to line 42.
- **Display text**:
  - Content lists (navigation enumerating documents): text = the target's H1,
    verbatim; an em-dash topic list after the link only when the target covers
    many topics (`[GUI Internals](GUI/_index.md) — module map, data flow, …`),
    otherwise absorb the description into the target's H1 and leave the link
    bare (`[GUI Progress Plumbing](GUI/progress.md)`).
  - File name as text is discouraged — acceptable only when the name is itself
    the identifier the reader meets in code (e.g. [`config_reference.md`](../reference/config_reference.md), parsed
    by [`_help.py`](../../src/tcm_gui/_help.py)).
  - Elsewhere: text clarifies what the reader finds in the target in the
    context of the link — free wording, no requirement to match any existing
    text exactly.
- **Bare filesystem paths auto-link in the Tk GUI** (not in the doc viewer):
  absolute paths with a 2–4 letter extension under the directory last entered
  in the path field render as file-name links that open with the
  OS-associated application. No authored markup needed — explicit
  `[text](url)` links behave as before.


## Specification variables

When a documented name or value is composed of parsed parts, write each parsed part in braces as
`{part}` and define the full parsing grammar once, early in the document or in a linked
specification.  Do not spell out the concrete parsed values in prose; refer to the variable and
let the linked specification carry the details.

## Images

Relative path to any configured image type (png, jpg, gif, webp, svg, bmp,
avif): `![calibration flow](images/flow.png)`. Kept next to the doc (or in a
sibling `images/` dir) so GitHub and the viewer resolve them identically.

## Browsable file classes

| Class | Extensions |
|---|---|
| markdown | `.md`, `.markdown` |
| source/text | `.py`, `.js`, `.ts`, `.yaml`, `.toml`, `.ini`, `.txt`, `.log`, `.sh`, `.ps1`, `.bat` … |
| images | see above |

Anything else is not served — link only to these classes.

## Headings and section titles

- A heading names the **theme** of its content, not a generic bucket.  Avoid
  catch-all titles (`Topics`, `Details`, `Misc`, `Other`, `Notes`) — they
  signal that the content belongs elsewhere or the page needs restructuring.
- Do not narrate document history or provenance in headings or lead-ins:
  drop filler such as `detailed`, `moved out of this page`, `see above/below`,
  `as described earlier`.  The link itself carries the "more detail" promise;
  a lead-in states what the section contains, not where it came from.
- Prefer themed blocks over an undifferentiated list; keep each block's items
  to one line and group related links under a specific heading.
- A section with a single vague item should be folded into its parent or
  split into a dedicated page instead of kept as a catch-all.
- **One hierarchy per document**: when a page needs both an overview and
  per-item details, use the same section tree for both. Do not repeat a
  directory/class hierarchy or the same file list in a second table or a
  parallel section; merge the lists under their common root. Put per-node
  metadata (marker, timing, owner, status) in that node's short description
  instead of a duplicate summary table. Headings are labels, not process
  arrows — prefer `Test suites` over `Workflow → test map`.
- **Heading level follows the hierarchy, not a template.**  Derive it from the
  parent chain: page topic `##`, module of that topic `###`, concern of that
  module `####`, sub-concern `#####`; never skip a level.  A flat page (one H1,
  no grouping) uses `##` for its topics.
- **A bold lead-in is not a heading.**  Keep `**Lead.**` only for a short
  subordinate note inside an open section (`Tests:`, `Caveat:`, a warning
  qualifying the preceding text).  When a block is a self-contained theme, is
  followed by a list/table/code block, or would be cross-linked, make it a
  heading at its correct level and drop the bold: the heading names the theme,
  the body must not repeat it.
- **One theme per paragraph.**  Split at every change of subject (mechanism →
  edge cases → lifecycle → tests); a paragraph covering a whole module is not a
  paragraph.  Do not merge prose just to remove free-standing text: a short lead
  under H1 is normal, and a paragraph may continue a heading's theme without its
  own heading.

## Self-check

Use markdown rendering software (or tcm_gui: we use `marked.js` in
`tcm_gui/browser/server.py`).
Open the document through the viewer (About → Documentation tree, or any doc
link in it) and verify: every formula is typeset (no literal `$` / `^` in
prose), every code block highlighted, every local link navigates without a
400/404, back button returns.


# config_reference.md for programmatic display in status and tooltips

General rules:

- Do not refer to a section's position in the document ("see details below")
  — a section body may be displayed programmatically in an arbitrary place.
- `###`/`####` bodies are interface-neutral: no GUI widget names, no
  CLI-argument framing — the consumer context is expressed only by `<mode>` tags.
- The Tk dwell tooltip renders plain text only — display math (`$$…$$`) never
  goes into `###`/`####` bodies. Put formulas on a methodology page and link,
  e.g. `[§Pressure computation](../methodology/pressure.md)`; the link opens
  the doc browser where MathJax typesets it.
- Child `###`/`####` bodies stay lean: never repeat the parent `##` section's
  shared description (e.g. one-shot trigger consumption stated once under
  `## coefficients.corrections`) — state only what is specific to the field, and link the
  parent section when the shared context matters.

## Structure

| Doc element | GUI consumer |
|---|---|
| Paragraph between a `## ` heading and its table | status bar message (falls back to the `## ` subtitle when absent) |
| `### Detailed` — bare heading (no backticks) under a `## ` section | parent section's dwell tooltip; does not close the section |
| `### \`field.path\`` — modeless, single-context detail | browser/doc view; its `#### Detailed` body arms the dwell tooltip |
| `### \`field.path\` <mode>value</mode>` — one section per consumer context | consumer selects by mode (e.g. hypothetical context-dependent field); its `#### Detailed` arms dwell |
| `#### <mode>value</mode>` nested under `### \`field.path\`` — inherits parent field path | same as `### \`field.path\` <mode>value</mode>` but keeps general description; its `##### Detailed` arms dwell |

- The `<mode>` tag is **optional**: use it only when the field's meaning
  depends on the consumer context; otherwise write a modeless section. A
  modeless body is also the fallback for any requested mode that has no
  tagged section.
- Heading syntax: `` ### `dotted.field.path` `` optionally followed by
  `<mode>value</mode>` (`</>` shorthand accepted) and an explicit `{#id}`.
- `##` section headings accept plain titles (backticks optional): a heading
  registers a field section iff its name is a known config group or
  `metadata` / `path_field`; general prose headings (CLI keys, "See also")
  are free-form.
- A `` ### `path_field` `` heading alone opens its section — no `##` heading
  or table row needed (its `###` bodies attach to the auto-created entry).
- `#### <Tag>`` / `##### <Tag>` blocks nest inside the active section; `#### Detailed`
  (child of `###`) and `##### <Tag>` (child of `#### <mode>`) are the only bodies
  that arm the dwell tooltip.  Heading level = parent level + 1, so a `#### <mode>`
  detail must be `#####`.
- **Bare `### Detailed`** (no backticks) under a `## ` section is the parent
  section's tooltip: the parser starts a mode for the current section with tag
  `"Detailed"` and stores the content as the mode body's short.  Unlike a
  `` ### `path` `` heading it does **not** close the section, so subsequent
  `` ### `` path blocks (e.g. `` ### `metadata.path` ``) still parse.  Use this
  when the tooltip text should not itself be a navigable field row.
- **Post-heading paragraph**: the paragraph between a `## ` heading and its
  table becomes the section's status-bar short (the `## ` subtitle is the
  fallback when the paragraph is absent).  Keep it to one concise sentence.
  Headings are labels, not prose: an intermediate heading (e.g. `#### Detailed`,
  a table title) keeps the section open but its text never enters the short.
  A sibling non-mode heading at/below an open mode's level (e.g. a table title
  after bare `### Detailed`) closes that mode, so the table below parses as
  field rows instead of tooltip text.  Opening a mode finalizes the short
  capture: earlier paragraph stays the status short, later prose arms the
  dwell body — the two never share text, so the dwell firing stays visible.
- **Citation blockquote** (`>`): a line starting with `>` finalizes the current
  section (post-heading paragraph or mode body) and discards the citation line
  itself.  Subsequent headings still start new sections.  Use it to exclude
  supplementary asides from GUI status/tooltip text.
- **New**: `#### <mode>value</mode>` under a `### \`field.path\`` heading
  inherits the parent field path — equivalent to a separate
  `### \`field.path\` <mode>value</mode>` heading but nests the mode detail
  under the general field description.  This lets the general description
  (stored under the modeless key; its `#### Important` sub-block is the error hint)
  be shown on field-associated errors (e.g. ``FileNotFoundError``) while the
  mode-specific bodies feed consumer statuses.
- **When mode differences belong in STR vs markdown ``<mode>`` tags** — the
  split follows the interface-neutrality rule above.  When the field's
  **meaning itself** depends on the consumer context (one interpretation per
  context), each meaning lives in its own ``<mode>`` section in markdown —
  the doc captures the semantic difference.  But when the meaning is
  mode-neutral and only the **GUI action** differs (e.g. "browse directory"
  vs "browse file" — same field, same meaning, just a different dialog on
  click), the mode-specific verb is an interface concern that belongs in
  `[`str.yaml`](../../src/tcm_gui/str.yaml): write a single modeless ``### `` section for the field, then
  augment it at runtime with ``STR["{field}.status.{mode}"]`` (e.g.
  ``path_field.status.dirs``, ``coefficients.path.status.dir``).  The doc stays
  clean; the GUI action hint is localized like any other chrome string.  The
  same pattern applies to ``time_ranges.hover.*`` on ``metadata.time_range``.
- Parser: a `###` section does not close the parent `##` field section; the
  next `###`/`##` (or a `####` sibling of a `#### <mode>` section) closes the
  accumulation; any `[a-z_]+` mode value is recognized, no code changes needed
  in `_help.py`.
- A bare `### Detailed` heading (no backticks) starts a mode for the current
  section with tag `"Detailed"` — its content becomes the section's tooltip.
  It does not close the section, so subsequent `###` path blocks still parse.
- The paragraph between a `##` heading and its table is captured as the
  section's short (falls back to the subtitle).  A `>` citation line
  finalizes the current accumulation and is itself discarded.

| Mode | Content regime | Example consumer |
|-------|---------|-------------------|
| `<mode>dirs</mode>` (STR `path_field.status.dirs`) | Input data directory + GUI browse-dir hint | GUI path field with Shift — md general + STR suffix |
| `<mode>files</mode>` (STR `path_field.status.files`) | Individual file selection — data files or their configs + GUI browse-files hint | GUI path field (default) — md general + STR suffix |
| `<mode>dir</mode>` / `<mode>file</mode>` (STR `coefficients.path.status.*`) | Coefficient source: directory vs single file | `coefficients.path` status hints (md general + STR suffix) |
| - | Input specification patterns — glob, regex, directory, YAML | General field information, error message, CLI help |

## parameters_reference.md

The plot legend's channel definitions reuse this contract through the same
parser with their own registered section set: only `## `channels`` is scanned
(`parse_reference(..., field_sections={"channels"})`).  One row per name shown
in the legend (`| `Gx` | … |`), no `<mode>` tags: raw and computed sources
display different names for the same channel (`Ax` vs `Gx`), so each displayed
parameter has exactly one row.  Field text is normalized on both sides by
`_help.field_key` (identifiers verbatim; display notation folds: `Gz - 1` →
`Gz-1`, `|G| - 1` → `G-1`), so rows may omit glyphs a Markdown table cannot
hold.  Both localized files (`parameters_reference[_Ru].md`) are required.

Parser internals: [§Field detail sections](GUI/help_system.md#field-detail-sections-in-config_referencemd).
