[Russian readme](readme_Ru.md)

# Meta Finder

Collects metadata from files in cruise directories for AB SIO RAS inclinometers (tilt current meters), wave gauges, and combined devices.

## Start here

From the repository root:

```powershell
pixi run collect
pixi run check-paths
pixi run check-device-dirs
```

`collect` scans cruise directories and writes metadata tables; the checkers
validate paths and device-directory structure. Full options are in
[CLI Guide](docs/user_guide/cli.md) and
[Configuration Guide](docs/user_guide/configuration.md).

## Documentation

### [User guides](docs/user_guide/)

- [Getting Started](docs/user_guide/getting_started.md)
- [CLI Guide](docs/user_guide/cli.md)
- [Configuration Guide](docs/user_guide/configuration.md)
- [Input / Output Guide](docs/user_guide/input_output.md)
- [Processing Guide](docs/user_guide/processing.md)
- [Path Availability Checker](src/meta_finder/post_processing/README.md)
- [Console Messages](docs/user_guide/console_messages.md)
- [Metadata table description](docs/user_guide/metadata_table.md)

### [Reference](docs/reference/)

Exact, authoritative specs.

- [Input / Output Format Specification](docs/reference/io_formats.md)
- [Configuration Reference](docs/reference/config_reference.md)

### [Python developer guide](docs/python_developer_guide/)

- [Examples](docs/python_developer_guide/examples.md)

### [Project developer guide](docs/project_developer_guide/)

Internal architecture and build instructions.

- [CLI Internals](docs/project_developer_guide/CLI.md)
- [Discovery and instrument registry](docs/project_developer_guide/discovery_and_instruments.md)
- [Documentation Authoring Contract](docs/project_developer_guide/doc_authoring.md)
- [Testing the meta_finder Suites](docs/project_developer_guide/testing.md)
- [Binary Functionality (HDF5/MAT/NC)](docs/project_developer_guide/binary_functionality.md)
- [Multiple Intervals Handling](docs/project_developer_guide/multiple_intervals.md)
- [Workflow Tree](docs/project_developer_guide/workflow_tree.md)

## Integration

`meta_finder` is the discovery and metadata layer for
[tcm](../tcm/) — the TCM data processing pipeline. `tcm` reuses
`meta_finder`'s device discovery, metadata I/O, and file enumeration. For
details, see [meta_finder Integration](../tcm/docs/reference/meta_finder_integration.md).
