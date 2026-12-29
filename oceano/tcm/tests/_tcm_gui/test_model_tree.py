"""Model walker contract: the sheet tree is a projection of the config model.

Invariants: every model leaf renders exactly once, stage roots follow pipeline
order, simple mode is a subset of full mode, hidden date leaves never become
rows, bool groups collapse to one row and dict groups stay symmetric.
"""

from __future__ import annotations

import dataclasses

import pytest

from tcm import config, states
from tcm_gui.sheet import model_tree as mt

_SECTIONS = ("raw", "coefficients", "processing", "write", "control")


def _default_cfg() -> dict:
    """Every run section as a plain nested dict (structured defaults)."""
    root = config.Config(
        raw=config.ConfigRaw(),
        coefficients=config.ConfigCoefficients(),
        processing=config.ConfigProcessing(),
        write=config.ConfigWrite(),
        control=config.ConfigControl(),
    )
    return {name: dataclasses.asdict(getattr(root, name)) for name in _SECTIONS}


def _flatten(rows) -> list[mt.RowSpec]:
    return [row for spec in rows for row in (spec, *_flatten(spec.children))]


def _paths(rows) -> list[str]:
    return [row.path for row in _flatten(rows)]


def _find(rows, path: str) -> mt.RowSpec | None:
    return next((row for row in _flatten(rows) if row.path == path), None)


def _walk(cfg: dict | None = None, *, simple: bool = False):
    cfg = {**_default_cfg(), **(cfg or {})}
    return mt.walk_model(
        {k: (v if not hasattr(v, "__dataclass_fields__") else v) for k, v in cfg.items()}, simple=simple
    )


class TestStageRoots:
    def test_roots_follow_pipeline_order(self):
        """Stage roots in pipeline order, control last (not a stage)."""
        roots = [row.path for row in _walk()]
        assert roots == [*_SECTIONS], f"root order mismatch: {roots!r}"

    def test_stage_labels_use_states_registry(self):
        """Each root label is the states display name of its transport key."""
        labels = {row.path: row.label for row in _walk()}
        assert labels == {name: states.display_name(name) for name in _SECTIONS}, (
            f"labels mismatch: {labels!r}"
        )


class TestFieldCoverage:
    @pytest.mark.parametrize("simple", [False, True], ids=["full", "simple"])
    def test_every_path_renders_once(self, simple):
        """No duplicated row: each model path appears exactly once."""
        paths = _paths(_walk(simple=simple))
        duplicates = {p for p in paths if paths.count(p) > 1}
        assert not duplicates, f"duplicated rows: {sorted(duplicates)}"

    def test_simple_is_subset_of_full(self):
        """Simple mode only prunes - it never invents rows."""
        full, simple = set(_paths(_walk())), set(_paths(_walk(simple=True)))
        assert simple <= full, f"simple-only rows: {sorted(simple - full)}"

    def test_removed_fields_never_render(self):
        """Fields removed by the audit leave the tree entirely."""
        removed = ("text_line_regex", "b_all_to_one_col", "b_del_temp_db", "b_interact")
        paths = _paths(_walk())
        leaked = [name for name in removed for path in paths if path.endswith(name)]
        assert not leaked, f"removed fields still rendered: {leaked}"

    def test_hidden_date_leaves_are_not_rows(self):
        """CoefDates fields are consumed as date cells, never tree rows."""
        paths = _paths(_walk())
        hidden = [p for p in paths if p.endswith((".dates", ".date")) and "metadata" not in p]
        assert not hidden, f"hidden date rows rendered: {hidden}"

    @pytest.mark.parametrize(
        "path",
        [
            pytest.param("raw.path", id="raw-path"),
            pytest.param("raw.time_ranges", id="raw-time-ranges"),
            pytest.param("coefficients.path", id="coefs-path"),
            pytest.param("coefficients.Ag", id="coef-Ag"),
            pytest.param("coefficients.azimuth_shift_deg", id="coef-azimuth-shift"),
            pytest.param("coefficients.Vabs.k", id="vabs-k"),
            pytest.param("coefficients.Vabs.switch_to_linear", id="vabs-switch"),
            pytest.param("coefficients.P_t", id="coef-P_t"),
            pytest.param("coefficients.corrections.zeroing.g0xyz", id="zeroing-g0xyz"),
            pytest.param("coefficients.corrections.zeroing.time_ranges", id="zeroing-ranges"),
            pytest.param("coefficients.corrections.azimuth.time_ranges", id="azimuth-ranges"),
            pytest.param("coefficients.corrections.azimuth.coordinates", id="azimuth-coords"),
            pytest.param("coefficients.corrections.azimuth.azimuth_add", id="azimuth-add"),
        ],
    )
    def test_simple_shows_coefficients_and_calibration(self, path):
        """Simple mode keeps the pre-refactor set: source window + coefs + calibration triggers."""
        paths = _paths(_walk(simple=True))
        assert path in paths, f"simple mode must show {path}: {paths}"

    @pytest.mark.parametrize(
        "path",
        [
            pytest.param("coefficients.Vabs.version", id="vabs-version"),
            pytest.param("coefficients.corrections.auto_fit", id="auto-fit"),
            pytest.param("processing.binning.dt_bins", id="processing-binning"),
            pytest.param("write.nc.db_path", id="write-nc"),
        ],
    )
    def test_simple_hides_advanced_leaves(self, path):
        """Vabs.version/auto_fit stay full-only; processing/write never enter simple mode."""
        assert path not in _paths(_walk(simple=True)), f"simple mode must hide {path}"
        assert path in _paths(_walk()), f"full mode must show {path}"


class TestRowKinds:
    def test_bool_group_collapses(self):
        """An all-bool model renders as one checkbox row."""
        row = _find(_walk(), "write.veusz")
        assert row is not None and row.kind is mt.RowKind.BOOL_GROUP, f"veusz row: {row!r}"
        assert row.meta["bool_fields"] == ("raw", "proc", "diagnostics"), (
            f"bool fields mismatch: {row.meta['bool_fields']!r}"
        )

    def test_dict_group_is_symmetric(self):
        """min/max expose the same process-variable keys."""
        rows = _walk()
        lo, hi = _find(rows, "processing.nan_out.min"), _find(rows, "processing.nan_out.max")
        assert lo is not None and hi is not None, "min/max rows missing"
        lo_keys = [c.label for c in lo.children]
        hi_keys = [c.label for c in hi.children]
        assert lo_keys == hi_keys, f"min/max key mismatch: {lo_keys=!r} {hi_keys=!r}"

    def test_time_ranges_has_own_kind(self):
        """The pairwise window is one multi-column row, not a generic list."""
        row = _find(_walk(), "raw.time_ranges")
        assert row is not None and row.kind is mt.RowKind.TIME_RANGES, f"time_ranges row: {row!r}"

    def test_coef_rows_carry_dates(self):
        """A coefficient leaf takes its date cell from the hidden CoefDates."""
        cfg = _default_cfg()
        cfg["coefficients"]["dates"]["dates"] = {"Ag": "2026-01-02T03:04:05"}
        row = _find(mt.walk_model(cfg), "coefficients.Ag")
        assert row is not None and row.kind is mt.RowKind.COEF, f"Ag row: {row!r}"
        assert row.date == "2026-01-02T03:04:05", f"Ag date: {row.date!r}"

    def test_coef_shape_from_annotation(self):
        """Annotated shapes reach the row even when the default is None."""
        row = _find(_walk(), "coefficients.P_t")
        assert row is not None and row.shape == (3, 3), f"P_t shape: {row.shape!r}"

    @pytest.mark.parametrize(
        ("path", "flat"),
        [
            pytest.param("coefficients.Vabs.k", "kVabs", id="vabs-k"),
            pytest.param("coefficients.Vabs.switch_to_linear", "kVabs_switch_to_linear", id="vabs-switch"),
            pytest.param("coefficients.Vabs.version", "calc_version", id="vabs-version"),
            pytest.param("coefficients.Ag", "Ag", id="coef-Ag"),
        ],
    )
    def test_vabs_rows_carry_flat_leaf_key(self, path, flat):
        """Nested Vabs rows keep the flat document leaf name as their meta key."""
        row = _find(_walk(), path)
        assert row is not None and row.kind is mt.RowKind.COEF, f"row {path}: {row!r}"
        assert row.meta.get("key") == flat, f"{path} flat key: {row.meta.get('key')!r} != {flat!r}"


class TestExtensions:
    def test_calibration_rows_are_sidecars(self):
        """Linked-document rows never patch the run YAML."""
        extensions = {"calibration": config.CalibrationConfig()}
        rows = mt.walk_extensions(extensions)
        assert rows, "no extension rows"
        assert all(row.meta.get("sidecar") for row in _flatten(rows)), "sidecar marker missing"


class TestOverrideOnly:
    def test_ids_is_not_rendered(self):
        """``+ids`` selects probes but is never a tree row."""
        paths = _paths(_walk())
        assert not [p for p in paths if p.split(".")[0] == "ids"], f"ids rendered: {paths}"

    def test_ids_override_accepted_but_not_written(self):
        """A root override is accepted by composition and dropped from YAML writes."""
        from tcm import to_omegaconf

        cfg = _default_cfg()
        cfg["ids"] = ["i01"]
        converted, ignored = to_omegaconf.to_omegaconf_merge_compatible(cfg, config.Config)
        assert "ids" not in converted, f"ids leaked into the written config: {converted}"
        assert "ids" in ignored, f"ids not reported as ignored: {ignored}"

    def test_reader_override_never_written(self):
        """Reader-only keys (skiprows, b_correct_raw, path_save_diagnostics) stay out of YAML."""
        from tcm import to_omegaconf

        cfg = _default_cfg()
        cfg["raw"].update(skiprows=3, b_correct_raw=False, path_save_diagnostics="")
        converted, _ignored = to_omegaconf.to_omegaconf_merge_compatible(cfg, config.Config)
        read = converted.get("raw", {})
        leaked = {"skiprows", "b_correct_raw", "path_save_diagnostics"} & set(read)
        assert not leaked, f"override-only keys written: {leaked}"


class TestModelVocabulary:
    def test_coef_leaf_names_are_unique(self):
        """Each coefficient leaf has exactly one home in the prepare tree."""
        paths = list(config.leaf_paths().values())
        assert len(paths) == len(set(paths)), f"duplicated leaf targets: {paths}"

    @pytest.mark.parametrize(
        ("coefs", "expected"),
        [
            pytest.param({}, True, id="empty"),
            pytest.param(None, True, id="none"),
            pytest.param("defaults", True, id="schema-defaults"),
            pytest.param(
                {
                    **{k: v for k, v in config.coef_defaults().items()},
                    "Ag": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                },
                False,
                id="changed-Ag",
            ),
            pytest.param(
                {**config.coef_defaults(), "dates": {"Ag": "2026-01-01T00:00:00"}}, False, id="dated"
            ),
            pytest.param({**config.coef_defaults(), "date": "2026-01-01T00:00:00"}, False, id="overall-date"),
            pytest.param({"PTemp": [0, 1]}, True, id="ptemp-identity"),
            pytest.param({"PTemp": [1.0, 2.0]}, False, id="ptemp-changed"),
        ],
    )
    def test_coefs_are_defaults(self, coefs, expected):
        """Never-loaded coefficients (defaults, no dates) are detected schema defaults."""
        value = config.coef_defaults() if coefs == "defaults" else coefs
        actual = config.coefs_are_defaults(value)
        assert actual is expected, f"coefs_are_defaults({str(value)[:80]}) = {actual}, expected {expected}"

    def test_vabs_flat_roundtrip(self):
        """Flat document names nest under Vabs and flatten back unchanged."""
        flat = {"kVabs": [1.0, 2.0], "kVabs_switch_to_linear": 55.0, "calc_version": "polynom(force)"}
        nested = config.nest_prepare(flat)
        assert nested == {"Vabs": {"k": [1.0, 2.0], "switch_to_linear": 55.0, "version": "polynom(force)"}}, (
            f"nest_prepare mismatch: {nested!r}"
        )
        assert config.flatten_prepare(nested) == flat, f"flatten roundtrip mismatch: {nested!r}"
        defaults = config.coef_defaults()
        assert defaults["kVabs"] == [10, -10, -10, -3, 3], f"Vabs.k default: {defaults!r}"

    def test_sidecar_rows_are_skipped_by_patch(self):
        """Linked-document rows keep their own save path."""
        from tcm_gui.sheet import patch as sheet_patch

        meta = {"sidecar": True}
        assert sheet_patch.is_skipped("extensions.calibration.fit.robust.robust", meta), (
            "sidecar row not skipped"
        )
