# Run YAML Write Path

Every edit to a `cfg_proc/run/*.yaml` goes through [`config_yaml.py`](../../src/tcm/config_yaml.py) — the
pipeline, the Tk chrome and the Panel workbench all call the same write layer, so a hand-written
config, a GUI edit and a calibration promotion differ only in the patch they pass.

| Concern | Owner |
|---|---|
| Which fields exist | [Configuration Schema and Device Metadata Reference](config_reference.md) |
| File naming, discovery, staleness, generation | [CLI Internals §Config system](../project_developer_guide/CLI.md#config-system) |
| Exact float policy and backup naming | [§YAML float format and write policy](io_formats.md#yaml-float-format-and-write-policy) |
| `# @package _global_` and the per-file layout | [§Per-file run YAMLs](config_tuning.md#per-file-run-yamls-package-_global_) |
| What a one-shot trigger means, and where coefficients otherwise persist | [§Coefficient persistence](../user_guide/processing.md#coefficient-persistence) |

## Single write layer {#single-write-layer}

`_write_run_yaml(path, data, *, backup=True, newly_generated=False)` serializes first and compares
the result with the current file text. `backup` accepts `True`/`False` or a suffix word
(`"original"` for generated configs):

| Case | Behavior |
|---|---|
| Text equal | `DEBUG` no-op: no write, no backup |
| Text changed | Back up the pre-write text (below), then replace atomically via a same-directory temp file and `os.replace` |
| Missing file | Created with parents and the `# @package _global_` header |
| Round trip | `ruamel.yaml` `typ="rt"`, `preserve_quotes`, width 4096 — comments, quoting, key order and untouched scalars survive |
| Floats | No significant-digit rounding; existing scalars keep their text, new values use full float64 round-trip |
| Header | Exactly one leading `# @package _global_` line; comments already attached to a round-trip document are preserved |
| Generated configs | Recursively sorted keys; updated configs keep their existing order |

## `update_run_yaml(yaml_path, patch, *, backup=True, newly_generated=False, target_path=None)` {#update-run-yaml}

Deep-merges `patch` into the run YAML and writes through the single layer. The single write path for
every non-calibration edit.

| Property | Behavior |
|---|---|
| Merge | `_deep_merge` on the parsed YAML, so **untouched keys survive** — hand-written comments, `coefficients.path`, unrelated sections |
| Legacy prune | Known pre-stage spellings (`input.time_ranges`, …) are deleted from the parsed document before merging (`config_migrate.prune_legacy`, one INFO log) — a replacement never sits next to its old spelling in a saved file; unknown hand-edited extras survive. Same pruning in `update_coefs_in_run_yaml` (shared `_load_run_yaml_doc`) |
| Unreadable file | `WARNING` `Could not read … — creating fresh`; the backup holds the unparsable content |
| Delete | A `RESET` patch value removes the key; an absent key is a no-op |
| No-op | A patch that leaves the serialized text unchanged does not rewrite and does not back up |
| Backup label | `newly_generated=True` → ` - original…`; default ` - backup…`; a string `backup` overrides the word |
| Retarget write | `target_path=…` writes the merged result there; the backup still captures `yaml_path`, and a stale source copy is removed |
| Log | `INFO` `Updated [<patch keys>] in <file>` on an actual change |

## `update_coefs_in_run_yaml(yaml_path, coefs_changed, dates=None, date=None, *, consume_calib=True, backup=True, newly_generated=False)` {#update-coefs-in-run-yaml}

The coefficient variant and the only writer that can **consume a trigger**. It wraps the patch as
`{"coefficients": …}` (nested through the flat coefficient vocabulary), filters
default-valued coefficients, and optionally drops `coefficients.corrections`.

| Property | Behavior |
|---|---|
| `coefs_changed` empty | No coefficient write; with `consume_calib=True` an existing `coefficients.corrections` is still cleared (calibration retirement needs this) |
| Trigger consumption | `coefficients.corrections` is removed in full and logged at INFO `Consumed coefficients.corrections in <file>`. `g0xyz` / `time_ranges_*` recompute idempotently; `azimuth_add` / `coordinates` re-add on top of stored `azimuth_shift_deg` — see [§Coefficient persistence](../user_guide/processing.md#coefficient-persistence) |
| `dates` | Per-coefficient markers through `stamp_coef_dates` → `coefficients.dates.dates`: non-empty strings preserved, other truthy markers become *now* at full-second resolution, falsy entries dropped |
| `date` | Sets `coefficients.dates.date`, the overall calibration timestamp |
| Defaults | `dates` empty/`None`, `date` `None`, `P_t` all-zero and schema-default coefs are omitted; date markers of dropped coefs are dropped with them |
| Unchanged coefficients | Keep their existing entries and dates — only the supplied patch is merged |
| Backup label | `newly_generated=True` (calibration retirement's freshly created normal config) → ` - original…`; otherwise ` - backup…` |

## `_deep_merge(target, patch)` {#deep-merge}

Recurses into mappings only; **lists and scalars overwrite wholesale**.

```text
patch {"coefficients": {"Rz": [...]}}  ×  {"coefficients": {"Ag": [[…]], "Rz": [[…]]}, "raw": {"path": …}}
  → coefficients.Rz replaced; Ag and raw.path preserved
patch {"processing": {"nan_out": {"max": [1, 2, 3]}}}  →  processing.nan_out.max replaced entirely, never appended to
```

Consequently a caller that means *append* must pass the concatenation itself. `RESET` deletes a key;
`None` still writes a YAML `null`.

## Calibration retirement {#calibration-retirement}

A config with active `coefficients.corrections` is a one-shot calibration config. After a
successful coefficient computation the pipeline:

1. finds valid non-`-calib` configs of the same identity pointing at the same source; if none exist,
   moves the calibration config aside (`…-calib.yaml`), generates the normal config from full data
   edges, and records the calibrated coefficients there;
2. writes only the changed coefficients when a normal config already exists, or the full coefficient
   set when it was just generated;
3. clears `coefficients.corrections` from the retired calibration copy and logs
   `Calibration config <old> retired as <new>; coefs written to <normal>`;
4. returns a rebind map `{old_stem: normal_yaml_path}` from the run pipeline so the GUI moves its tab.

If the normal-YAML write fails, the run keeps the calibration config and its triggers for retry; data
processing is never aborted by a YAML failure. `-calib` configs are explicit-only for discovery.

## Backups

Before writing an existing file, the pre-write text is compared with the latest
`<stem> - backup*.yaml` / `<stem> - original*.yaml`:

| Case | Behavior |
|---|---|
| Pre-existing config | `<stem> - backup<yymmdd_HHMM>.yaml` |
| Newly generated config (Scan generation, newly created calibration target) | `<stem> - original<yymmdd_HHMM>.yaml` |
| Latest backup equals the pre-write text | Reused (`DEBUG`), no extra copy |
| Different, or no backup | New minute-stamped, collision-safe backup; `INFO` `Backup created: …` |

Two distinct pre-write states therefore produce two backups, while rewriting the same state adds
none. A new backup is a pure rename of the original file, so its modification/creation timestamps
survive; when Windows blocks the rename, the content is copied and the modification time restored.
A generated config's filename date prefix comes from its new `raw.time_ranges[0]`: on the first
persistence the live config is written directly to that prefix (no second rename of the freshly
written file), while the pre-write `- original` backup keeps the old stem (and therefore the old
prefix). The backup marker is load-bearing: the normalized comment becomes `original…`, which is an
explicit-only marker, so the backup is never counted as a config, never processed and never
deleted unless explicitly selected.
[§Which YAML names are discovered and used](io_formats.md#config-file-matching)
excludes non-config names (missing `@`, whole-stem parentheses) and explicit-only markers
(`-calib`, `-backup…`, `-original…`), so a backup or GUI trigger artifact is never counted as
a config, never processed and never deleted.

## Type conversion

Both writers pass patches through
[`to_omegaconf_compatible_types`](../../src/tcm/to_omegaconf.py) before dumping: 0-d and size-1
arrays become scalars, larger arrays become nested lists, `date` / `datetime` become ISO-8601, and
unrecognized objects become `str`.
