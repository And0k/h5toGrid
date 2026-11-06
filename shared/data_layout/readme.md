# Data Layout

Canonical directory, date, and device-ID conventions shared by `meta_finder`,
`tcm`, `ctd2odv`, and `veusz_helpers`. Import this package when path parsing or
directory roles are needed; do not duplicate its constants in other packages.

## What it owns

- Directory roles: cruise, device/probe, raw input, text export, processed
  output, incoming data.
- Dated-directory parsing: `YYMMDD`, `YYMM`, ISO dates, and date ranges.
- Cruise/device resolution: nearest dated ancestor and wrapper stripping for
  `_raw`, `RAW`, `Exported`, `text_output`, `Clear`, `vsz`, and related folders.
- Device-ID normalization (`{letters}{number}`) and canonical binary/text
  extension sets.

The package is intentionally stdlib-only and must not import other project
packages.

## Use it

```python
from data_layout import ancestors, constants, dates, device_ids

cruise = ancestors.resolve_device_dir(device_dir)
device = device_ids.normalize_device_id("i_03")
```

## Documentation

- [Layout reference](docs/layout.md) — directory standards, date formats,
  cruise/device resolution, extension sets, role constants, device IDs.

## Package

- Source: [`src/data_layout/`](src/data_layout/)
- Configuration: [`pyproject.toml`](pyproject.toml)
- Tests: [`tests/`](tests/)
