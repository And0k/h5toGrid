# Lab session

`mult/lab.py` — the one place the loaded window lives.

The four lab kernels (`preview`, `selector`, `filter_panel`, `calib_fit`) all read the same
`(3, N)`-shaped window, and before this module **nothing owned it**: the app composed none of
them, and no object held `ds`. The session is that owner, and it is the first piece of
[the instant lab](planned.md#the-instant-lab-session-panes-tab-bar-ellipsoid).

It imports Panel nowhere, so it stays headless-testable; the pane builders bind to it, it
never knows about widgets.

## What it holds

| Field | Meaning |
|---|---|
| `ds_raw` | the loaded window — `None` until the first load |
| `coefs` | coefficients the adopted result reported |
| `cfg_processing` | the `processing` stage the current preview ran with |
| `regions` | the selector's per-channel `Regions` (its own state, not a copy) |
| `result` | the last **adopted** `PreviewResult` |
| `generation` | bumped by every change that invalidates a result |
| `stem` | the probe this window belongs to |
| `pending` | single-slot coalesced request — see [off-thread preview](#off-thread-preview) |

## Request construction

`lab.request(cand, cfg, window)` turns a scanned row's **resolved config** into a
`PreviewRequest`. `cfg` is the same composed dict Run reads, so a previewed velocity is the
velocity Run computes.

Coefficients go through `tcm.incl_calc.coefs.get_coefs_from_cfg` on
`coefficients` — the lab does not resolve gains a second way.
`raw.save.raw_db_path` may serve the window instead of the raw file, but only
under the pipeline's own raw-NC fast-path conditions, whose rule and helpers
(`_load_raw_nc_if_covered`, `_source_file_in_nc_log`) are tcm's
([§`run_processing(cfg)`](../../../tcm/docs/project_developer_guide/CLI.md#run_processingcfg--single-file-processing)).

Why a binary `raw.path` takes precedence over `raw.save.raw_db_path` rather than
competing with it, and why `_EXT_BINARY` is imported from `tcm.processing` instead of copied:
[§The raw-database fast path is the pipeline's rule, not the lab's](../reference/decisions.md#the-raw-database-fast-path-is-the-pipelines-rule-not-the-labs).
Field: [§`raw.save.raw_db_path`](../../../tcm/docs/reference/config_reference.md#rawsave).

## Off-thread preview

Compute runs in the shell's worker (I0b), not in the Panel callback — a 3 s preview would
otherwise block **every** connected session. Two properties follow, each with its own record —
why the slot is newest-wins rather than a queue, and why a stale result is dropped instead of
kept:

- [§Preview requests coalesce, they do not queue](../reference/decisions.md#preview-requests-coalesce-they-do-not-queue)
- [§A stale preview never paints](../reference/decisions.md#a-stale-preview-never-paints)

The API they shape:

```text
want_preview → bump()                    every edit invalidates what is in flight
compute     →  gen = generation (BEFORE) then preview(req)  →  (gen, result)
adopt       →  store only if is_current(gen)
```

`want()` keeps a *pending slot* — the newest request replaces whatever was waiting; `take()`
claims it and empties the slot; `pump()` **puts it back** when the submit is refused, because
dropping it there is the silent failure mode, where the pane simply stops updating and nothing
says why.

`clear()` (new probe or new scan) drops the window, the result, the pending request and the
regions, then bumps — so the previous probe's window can never land in the new one.

### The window travels on the result

`PreviewResult` carries `ds_raw` — the window **as loaded**, raw columns and all. It used to be
dropped, which left `LabSession.ds_raw` permanently `None` and the panes that read the raw
triple with nothing to read. `after`/`before` are the *processed* pair and are a different
thing; the two are not interchangeable, and a test asserts they are not confused.

### Wiring

| Piece | Where |
|---|---|
| one session per workbench | `app.build_workbench` holds `LabSession()` |
| the edit path | `_preview_now()` — bump, then `want_preview` |
| the result | `_on_result` on `lab.PREVIEW_TAG` → `adopt` → `ds_raw` |
| a refused submit | `_on_tick` → `lab.pump` — **the existing 300 ms tick**, no second timer |
| new probe / new scan | `session.clear()` |

`views.session_tick` gained an `on_tick` host hook rather than a second periodic callback: the
Tk had a single poll, and a second timer would need stopping and starting as well.

The `test_app.py` test pins the *call sites*; `test_lab.py` pins the *behaviour*, against a
real raw file on disk — a source assertion cannot show that a stale result is actually
refused.


## Contracts

- **Never re-reads data.** Panes read `ds_raw`; only `request()` touches the filesystem — what
  keeps [the point budget](../reference/decisions.md#display-resolution-belongs-to-datashader-not-to-a-point-budget)
  honest over a long session.
- **Never writes.** No NC, no TSV, no YAML —
  [the preview never writes](../reference/decisions.md#the-preview-never-writes).
- **Coefficients are not the lab's to resolve.** One resolver, shared with the pipeline.

## Tests

`tests/test_lab.py`: the request field mapping including the `raw_nc` fast path and the
binary-source guard (parametrized over `tcm.processing._EXT_BINARY`); the resolver call
signature; generation monotonicity; `adopt` refusing a stale result while the kept one
survives; the newest-wins slot and its drain-once behaviour; `clear` invalidating in flight,
regions and pending; the read-before-compute ordering; and the full `pump → worker → tagged
queue → adopt` path driven against a real raw file, plus a busy-worker case proving the
request survives a refused submit.

Mutations confirm the guards bite: disabling the staleness check, making `want` a queue,
reading the generation *after* the compute, and dropping the binary guard each fail.

`tests/test_preview.py` additionally pins that the result carries the **unprocessed** window
— the raw columns at the loader's own scale — and that it is not the processed `after` dataset.

