# Device metadata

`mult/metadata.py` — the `info_devices.yaml` model behind the metadata pane: the
`_setups` list, the six paired display rows, dirty tracking, the cross-tab mirror,
and the grouped write. Nothing here formats or merges YAML by hand; that is
`meta_finder`'s job and is called, not reimplemented.

## The model

```text
setups = [[num, 11-array], ...]
```

*num* doubles as the `setup` node label and the `info_devices.yaml` station key.
One interval renders the paired rows directly; several intervals become
autonumbered nodes, and a split inserts the next free number. What each array
element *means* is the device file's own contract —
[§`metadata`](../../../tcm/docs/reference/config_reference.md#metadata--device-deployment-metadata-per-probe-info_devicesyaml)
and [§Device metadata file](../../../tcm/docs/user_guide/meta_finder.md#device-metadata-file) —
not this page's.

The display pairs (6 rows) come from `tcm._meta_pairs.PAIRS`; no pairing is
spelled here, so a change to the constant cannot leave this page behind.
`pair_rows` and `paired_from_rows` are inverses, so a display round trip is
lossless; `rows_to_storage` delegates to `tcm._meta_pairs.to_storage`.

## Load

`load_setups(entry, time_ranges)` → `(setups, next_num, autofilled)`.

- An absent entry autofills a stub from `time_ranges` (`[0]`/`[-1]` → indices 6/7)
  and reports `autofilled=True`: the device file does not exist, so the next Run
  must create it.
- A bare 11-array becomes setup `0`.
- A mapping of station keys becomes groups. Numeric keys are preserved (the file's
  own numbering), non-numeric ones are renumbered in file order.

## Dirty tracking

`snapshot(setups)` is a hashable tuple-of-strings; `is_dirty(baseline, setups,
unsaved=...)` compares against it. Autofilled or split data passes `unsaved=True`
— the Tk rule: new data is dirty by birth, so the file gets written.

`autofill_burst` seeds indices 8/9 from a scanned file's burst parameters, but
only where a field is a placeholder. A pair that is already set is never
overwritten, and one unset field means both are written, because the two halves
describe one burst window.

## The pane

`build_metadata_pane(state, on_dirty)` returns a `pn.Column`:

```text
setup picker | paired-rows Tabulator (v0, v1 editable; label + hints locked) | device-file path | split above/below
```

An unset cell renders empty and shows its `EXAMPLES` hint in a separate read-only
column; an empty cell stores as `None`, never as the `?` placeholder text, so a
ghost can never reach the device file. `comment` is a single-cell pair and is
padded to the two-column shape.

`on_dirty(stem=…, dirty=…)` fires after every edit, split and path change. The
workbench turns that into the row's `◐` dot and mirrors it to the peer probe with
the same normalized pcid.

## Split

`split_setup(setups, idx, next_num, above=…)` copies the selected interval and pins
the shared boundary — `time_en := time_st` above, the reverse below — so the two
intervals stay adjacent. The source list is never mutated.

## Grouped write

`group_for_write(entries)` → `{(device_dir, info_path): {pcid: {station: 11-array}}}`.

`write_metadata(groups, exists=…)` merges each group with
`meta_finder.create_info_files._merge_device_metadata` and writes through
`meta_finder.io_info_files.write_metadata_file`. A failed write is logged and reported as
`(info_path, False)` — never raised into the UI thread.

Why a clean row is skipped or written anyway, why dedup is over values, and why the merge is
`meta_finder`'s are three entries — [the grouped write dedups by value, not by
row](../reference/decisions.md#the-grouped-write-dedups-by-value-not-by-row), [the merge belongs to
meta_finder](../reference/decisions.md#the-merge-belongs-to-meta_finder).

Run triggers this via `MetaWrite` entries; see the run lifecycle page for when.

## Tests

[`tests/test_metadata.py`](testing.md#suite-map) (per-test panel skip for widgets): load
(autofill with and without bounds, single array, numeric and non-numeric station keys), rows (ghost
rendering, lossless round trip, no placeholder text in storage), split (boundary
pinning both directions, no source mutation), dirty (clean, edited, autofilled),
burst autofill (all four cases), mirror (deep copy), grouping (clean absent/present,
value dedup, distinct stations, per-device split), write (merge then save, no read
for an absent file), and the pane (construction, edit → dirty report, split button).

## Deliberately not ported

`AppMetadataMixin._resolve_allowed_dir` / `_allowed_dir` confine the Tk browse
overlay's dialog. The workbench's `FileSelector` reads the server filesystem with no
such confinement, so that cache has no counterpart here.
