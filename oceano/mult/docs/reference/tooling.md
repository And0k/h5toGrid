# Requirements and their tools

Each requirement, the library chosen for it, and how far that choice is verified. Rationale for
the *decisions* behind these belongs in [fixed decisions](decisions.md); this is the
what-was-verified index.

| Ask | Tool | Status |
|---|---|---|
| Hierarchical config tree | `pn.widgets.JSONEditor` | ✓ verified (dict + OmegaConf round-trip) |
| Device metadata management | `pn.widgets.Tabulator` | ✓ verified |
| Region select/edit | `BoxEditTool` + `VStrip` | ✓ verified, incl. sync to table |
| i18n | the chrome's EN/RU YAML + a watch on the flag's `clicked` | ✓ verified by flipping the flag and re-reading the caption |
| Undo/redo | a bounded snapshot stack of YAML strings | ✓ verified |
| Standalone distribution | PyInstaller | ✓ verified — freeze builds and serves; 488 MB |
| Extensible by other Python users | Hydra `_target_` / `instantiate` as the plugin registry | ✓ verified — `tcm` and `ctd` both instantiate from YAML, zero shell edits |

The **unbuilt** asks — spectrograms, wave parameters, maps, T-S/section plots — carry their
tool and state in [visualization §New output](visualization.md#new-output); the 3D calibration
ellipsoid is [built](../project_developer_guide/calib_pane.md) and this page is the verified
index only.

Tooling that was **ruled out** matters as much as what was chosen: the tkinter and
Veusz-embedded-window alternatives, plus the discarded Luckysheet+Pyodide+FastAPI and
NiceGUI+Plotly-shapes prototypes — the reasoning is in
[§Process topology](../project_developer_guide/_index.md#process-topology).
