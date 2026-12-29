# Run lifecycle

`mult/run_lifecycle.py` — what happens between clicking **Run** and the pipeline
starting, and what happens to the screen when it finishes. The writes themselves are
`tcm.config_yaml`'s and `mult.metadata`'s; this module decides *whether*, *what* and
*when*.

## The order is the contract

```text
gate (blocking trigger?) → write configs → write metadata → submit → reload clean rows
```

The worker reads `cfg_proc/run/<stem>.yaml` from disk. Everything the panes edited
lives in memory, so **the pre-write is not an optimization — it is the persistence**.
Skipping it would process a stale configuration while the screen showed the edited
one. `test_run_goes_through_the_pre_write_before_submit` asserts the call order in
`app.py` so the two cannot be swapped later.

## Gate

`blocking(trigger_states)` returns the kinds whose instant trigger is `incomplete`.
`empty` and `ready` never block: an untyped trigger is simply not applied, and a
ready one has already produced its coefficients. This is the `calib_blocking` rule
from the Tk sheet, over M6's verdicts.

The rest of the gate lives in [the config surface](config_tree.md): a selection
exists, muted rows are excluded, and no validation violation is outstanding.

## The button speaks for a Run, not for the worker

`Shell.busy` cannot answer "is a Run happening?", and one control has to know. Entering a data path
starts a **scan** and every config edit starts a **preview**, both on the same worker thread, so a
`busy`-driven label turned orange and read *Пауза* the moment a path was typed — a Run the user
never pressed. `Shell` therefore records the tag of the job in flight:

| Question | Answer |
|---|---|
| is the worker occupied? | `Shell.busy` |
| which job? | `Shell.job` — the tag, or `None` |
| **is a Run in flight?** | `Shell.running` — `job == shell.RUN_TAG` |

`sync_run_button` and `sync_pause` read `running`, so the merged button is live in exactly two
states: a Run is in flight (it **pauses**), or the worker is free and the gate is open. The middle
case — gate open, worker busy — is a Run the worker would refuse, so the button is **disabled**
rather than offering a Pause that pauses nothing. The separate `build_pause_button` follows the same
rule: the gate stops the pipeline at its own checkpoints, and a scan or a preview has none.

## Pre-write

`write_configs(entries)` writes **dirty rows only**, through
`tcm.config_yaml.update_run_yaml` ([§`update_run_yaml`](../../../tcm/docs/reference/config_yaml.md#update-run-yaml))
— one deep-merge per file, so untouched keys (`coefficients.path`, hand-written
comments) survive. A row whose YAML is gone is skipped rather than created: the pipeline owns
the file set.

`config_patch(cfg)` is the whole edited config (the sheet edits a resolved config,
so every leaf is the user's state) minus `control`/`defaults`/`hydra` — per-invocation
and Hydra composition artifacts that must never be written back.

The metadata half is M5's grouped write: `metadata.group_for_write` (value dedup,
absent-file creation) then `metadata.write_metadata` (merge, write, report).

A failing write **aborts the Run**: `pre_run` logs with `lf.exception` and returns
`PreRun(ok=False, error=…)`; the UI shows a status line and submits nothing.
Processing a stale YAML while the user believes their edit was saved is worse than
not running.

## Reload

`run_ok` carries the pipeline's return, whose length varies with the stage —
`(processed_pcids, failed_pcids, last_cfg, collected, …)`, or `None` for binary
inputs. `split_result` reads only the two leading lists.

`reloadable(stem, processed, dirty_cfg, dirty_meta)` is the eligibility rule:

- the probe must be in `processed`, compared as a **canonical pcid** on both sides —
  the pipeline reports probes, the table holds run-YAML stems (`i_p01 - (tube)`);
- the row must carry no unsaved config or metadata edits. Reloading a dirty row
  would discard them.

`compose_reload_cfg(prev, disk)` deep-merges the on-disk YAML over the scan-time
config and **drops `coefficients.corrections` when the disk no longer has it** —
the triggers are one-shot, consumed on success
([§`coefficients.corrections` → `coefficients`](../../../tcm/docs/user_guide/processing.md#coefficientspreparecorrections--coefficientsprepare)),
and leaving them on screen invites a second application. It is ported from
`tcm_gui.app.reload` — that module's package imports `tksheet`, so the merge is
restated over the headless-safe `tcm.config_yaml._deep_merge` and pinned by a test.

## Tests

`tests/test_run_lifecycle.py`: the gate (incomplete blocks, empty/ready do
not), the patch (whole config, no Hydra internals), the config write (clean rows
skipped, dirty rows verified **on disk** through the real `update_run_yaml`, missing
YAML skipped), `pre_run` (blocked before any write, a failing write aborts, the
clean path reports what it wrote), the reload (consumed trigger dropped, surviving
trigger kept, clean/dirty/unprocessed rows, an unparseable stem matching itself) and
`split_result` (variable-length returns, unexpected input). `tests/test_app.py`
pins the call order and the `run_ok` handler.
