# Run YAML Write Path

Every edit to a `cfg_proc/run/*.yaml` goes through [`config_yaml.py`](../../src/tcm/config_yaml.py) — the
pipeline, the Tk chrome and the Panel workbench all call the same three functions, so a hand-written
config, a GUI edit and a calibration promotion differ only in the patch they pass.

| Concern | Owner |
|---|---|
| Which fields exist | [Configuration Schema and Device Metadata Reference](config_reference.md) |
| File naming, discovery, staleness, generation | [CLI Internals §Config system](../project_developer_guide/CLI.md#config-system) |
| Float rendering (`:.8g`) | [§YAML float format](io_formats.md#yaml-float-format) |
| `# @package _global_` and the per-file layout | [§Per-file run YAMLs](config_tuning.md#per-file-run-yamls-package-_global_) |
| What a one-shot trigger means, and where coefficients otherwise persist | [§Coefficient persistence](../user_guide/processing.md#coefficient-persistence) |

## `update_run_yaml(yaml_path, patch)` {#update-run-yaml}

Deep-merges `patch` into the run YAML at `yaml_path` and writes it back. The single write path for
every non-calibration edit.

| Property | Behavior |
|---|---|
| Merge | `_deep_merge` on the parsed YAML, so **untouched keys survive** — hand-written comments, `input.coefs.path`, unrelated sections |
| Missing file | Created, with parents; `patch` becomes the whole content |
| Unreadable file | `WARNING` `Could not read … — creating fresh`, then written from `patch` alone (the unparsable content is **not** recoverable — the backup holds it) |
| Header | `# @package _global_` is always written as the first line |
| Backup | A copy is taken before the first modification of an existing file (below) |
| Log | `INFO` `Updated [<patch keys>] in <file>` |
| Round trip | `ruamel.yaml` in safe/pure mode with `preserve_quotes` — comments and quote style survive, floats re-render at 8 significant digits ([§YAML float format](io_formats.md#yaml-float-format)) |

A `patch` of `{}` is a legal no-op that still rewrites the file (normalizing floats). Callers that
want to avoid touching an unmodified config must check emptiness themselves.

## `update_coefs_in_run_yaml(yaml_path, coefs_changed, dates=None, date=None)` {#update-coefs-in-run-yaml}

The coefficient variant, and the only writer that **consumes a trigger**. It is `update_run_yaml`
plus three things: the patch is wrapped as `{"input": {"coefs": …}}` so a coefficient write can
never disturb another section, `input.calib` is dropped, and changed coefficients are timestamped.

| Property | Behavior |
|---|---|
| `coefs_changed` empty | **Returns without writing.** A failed fit leaves `input.calib` in place for the next attempt — the one-shot contract is conditional on a *successful* write, not on being called |
| Trigger consumption | `input.calib` is removed in full (not key by key) and logged at INFO `Consumed input.calib in <file>`. Why the whole block: `g0xyz` / `time_ranges_*` recompute idempotently, but `azimuth_add` / `coordinates` re-add on top of the stored `azimuth_shift_deg` every run they survive — see [§Coefficient persistence](../user_guide/processing.md#coefficient-persistence) |
| `dates` | Per-coefficient markers through `stamp_coef_dates`: a non-empty string is preserved, any other truthy marker (notably `prepare_coefs`' `True` changed-flag) becomes *now* at full-second resolution, falsy entries are dropped. Merged **over** markers already inside `coefs_changed["dates"]`, so an older caller and an explicit argument cannot disagree |
| `date` | Sets `input.coefs.date`, the overall calibration timestamp |
| Unchanged coefficients | Keep their existing entries and dates — only `coefs_changed` is merged |

`update_run_yaml` must not be used for a calibration: it writes `input.calib` back untouched, so
the trigger would re-apply on the next run.

## `_deep_merge(target, patch)` {#deep-merge}

Recurses into mappings only; **lists and scalars overwrite wholesale**.

```text
patch {"input": {"coefs": {"Rz": [...]}}}  ×  {"input": {"coefs": {"Ag": [[…]], "Rz": [[…]]}, "path": …}}
  → input.coefs.Rz replaced, input.coefs.Ag and input.path preserved
patch {"filter": {"max": [1, 2, 3]}}  →  filter.max replaced entirely, never appended to
```

Consequently a caller that means *append* must pass the concatenation itself; a `None` value
deletes nothing — it writes a YAML `null`.

## Type conversion

Both writers pass the patch through
[`to_omegaconf_compatible_types`](../../src/tcm/to_omegaconf.py) before dumping, because the editors
work with numpy and OmegaConf objects that `ruamel.yaml` cannot represent: 0-d and size-1 arrays
become scalars, larger arrays become nested lists, `date` / `datetime` become ISO-8601, and anything
unrecognized becomes `str`. Patches therefore carry the same types as a hand-written config, and a
numpy-valued coefficient needs no preparation by the caller.

## Backups

Before the **first** modification of an existing file, a copy is written next to it as
`<stem> - backup<yymmdd_HHMMSS>.yaml` and logged at INFO (`Backup created: …`). A same-stamp copy
already present is not overwritten, so a rapid succession of edits in one second leaves one backup
holding the pre-edit state, not a chain.

The space before `- backup` is load-bearing, not cosmetic: [§Config-file matching](io_formats.md#config-file-matching-to-the-normalized-raw-data-file-name)
excludes whitespace-named stems from discovery, so a backup is never counted as a config, never
processed and never deleted — and a lone backup does not suppress regeneration of the real one.
