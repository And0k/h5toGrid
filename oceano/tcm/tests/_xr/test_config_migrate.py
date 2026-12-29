"""Tests for :mod:`tcm.config_migrate`: the old→new mapping table and dict migration.

The mapping table is tested against the unified model itself: every target path must
resolve by walking :class:`tcm.config.Config` (or ``ExtensionsConfig`` for the linked
documents) with ``get_type_hints``, so a rename in the model breaks the migration test.
"""

from __future__ import annotations

from dataclasses import is_dataclass
from typing import Annotated, Any, get_args, get_origin, get_type_hints

import pytest

from tcm import config, config_migrate

# ---------------------------------------------------------------------------
# Model path resolution
# ---------------------------------------------------------------------------


def _unwrap(tp: Any) -> Any:
    """Strip ``Annotated``/``Optional`` wrappers → the concrete type."""
    while (origin := get_origin(tp)) is not None:
        args = tuple(arg for arg in get_args(tp) if arg is not type(None))
        if origin is Annotated or len(args) == 1:
            tp = args[0]
        else:
            return tp
    return tp


def _resolves(root: type, dotted: str) -> bool:
    """True when every dotted segment is a dataclass field reachable from *root*."""
    current: Any = root
    for part in dotted.split("."):
        if not is_dataclass(current):
            return False
        hints = get_type_hints(current, include_extras=True)
        if part not in hints:
            return False
        current = _unwrap(hints[part])
    return True


@pytest.mark.parametrize(("old", "new"), config_migrate.OLD_TO_NEW.items())
def test_mapping_entry_resolves(old: str, new: str):
    """Each mapped target exists in Config, or in ExtensionsConfig for extensions."""
    if new.startswith("extensions."):
        root, path = config.ExtensionsConfig, new.removeprefix("extensions.")
    else:
        root, path = config.Config, new
    assert _resolves(root, path), f"{old} -> {new} does not resolve in {root.__name__}"


def test_no_duplicate_targets():
    """Distinct old keys never collapse onto one new path."""
    targets = list(config_migrate.OLD_TO_NEW.values())
    assert len(targets) == len(set(targets))


def test_legacy_key_sets_are_disjoint():
    """A key is mapped, removed or override-only — exactly one of the three."""
    mapped, removed, override = (
        set(config_migrate.OLD_TO_NEW),
        set(config_migrate.REMOVED),
        set(config_migrate.OVERRIDE_ONLY),
    )
    assert not mapped & removed
    assert not mapped & override
    assert not removed & override


@pytest.mark.parametrize(("old", "new"), config_migrate.OVERRIDE_ONLY.items())
def test_override_only_spelling(old: str, new: str):
    """Override-only keys name a real model prefix or a documented non-model key."""
    if new.startswith("+") and "." in new:
        assert _resolves(config.Config, new[1:].rsplit(".", 1)[0]), f"{old} -> {new}"
        return
    pytest.skip(f"{old} -> {new}: run-level Hydra override, not a tcm.config field")


# ---------------------------------------------------------------------------
# Representative documents (shared by the migration and idempotence tests)
# ---------------------------------------------------------------------------

_AG = [[0.0017, 0.0, 0.0], [0.0, 0.0017, 0.0], [0.0, 0.0, 0.0017]]
_AH = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
_RZ = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
_PT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
_APEX_A = {"x": {"blocks": [5], "offsets": [2.0], "std_smooth_sigma": 1.0}}
_APEX_M = {"y": {"blocks": None, "offsets": None, "std_smooth_sigma": None}}

_OLD_LOAD = {
    "input": {
        "path": "raw/i01.txt",
        "tables": ["incl*"],
        "text_type": "b",
        "blocksize": 1000,
        "time_ranges": ["2020-01-01", None],
        "min": {"g": -1.0},
        "max": {"g": 1.0},
        "dt_hole_warning": 60,
        "dt_from_utc": 3600,
        "date_to_from": ["2020-01-01 00:00", "2020-01-01 01:00"],
        "corr_time_mode": True,
        "corr_time_outlier_threshold_s": 0.5,
        "dt_interp_between": 2.0,
        "fs": 8.0,
        "fs_rounding": 3,
    },
    "out": {"table": "i01"},
}
_NEW_LOAD = {
    "raw": {
        "path": "raw/i01.txt",
        "tables": ["incl*"],
        "pcid_override": "i01",
        "text_type": "b",
        "blocksize": 1000,
        "time_ranges": ["2020-01-01", None],
        "min": {"g": -1.0},
        "max": {"g": 1.0},
        "dt_hole_warning": 60,
        "time_correction": {
            "dt_from_utc": 3600,
            "date_to_from": ["2020-01-01 00:00", "2020-01-01 01:00"],
            "mode": "snap",
            "outlier_threshold_s": 0.5,
            "dt_interp_between": 2.0,
            "fs": 8.0,
            "fs_rounding": 3,
        },
    },
}

_OLD_COEFFICIENTS = {
    "input": {
        "coefs": {
            "path": "coef/incl_b01.yaml",
            "Ag": _AG,
            "Cg": [10.0, 20.0, 30.0],
            "Ah": _AH,
            "Ch": [1.0, 2.0, 3.0],
            "Rz": _RZ,
            "azimuth_shift_deg": 90.0,
            "kVabs": [10.0, -10.0, -3.0],
            "kVabs_switch_to_linear": 60.0,
            "calc_version": "trigonometric(incl)",
            "P_t": _PT,
            "dates": {"Ag": "2020-01-01"},
            "date": "2020-01-01",
        },
        "calib": {
            "auto_AgCgAhCh": True,
            "g0xyz": [0.0, 0.0, 9.8],
            "time_ranges_zeroing": ["2020-01-01", "2020-01-02"],
            "time_ranges_azimuth": ["2020-02-01", "2020-02-02"],
            "coordinates": [54.0, 37.0],
            "azimuth_add": 12.5,
        },
    },
    "out": {"raw_db_path": "raw/i01.raw.nc"},
}
_NEW_COEFFICIENTS = {
    "coefficients": {
        "path": "coef/incl_b01.yaml",
        "Ag": _AG,
        "Cg": [10.0, 20.0, 30.0],
        "Ah": _AH,
        "Ch": [1.0, 2.0, 3.0],
        "Rz": _RZ,
        "azimuth_shift_deg": 90.0,
        "Vabs": {
            "k": [10.0, -10.0, -3.0],
            "switch_to_linear": 60.0,
            "version": "trigonometric(incl)",
        },
        "P_t": _PT,
        "corrections": {
            "auto_fit": True,
            "zeroing": {
                "g0xyz": [0.0, 0.0, 9.8],
                "time_ranges": ["2020-01-01", "2020-01-02"],
            },
            "azimuth": {
                "time_ranges": ["2020-02-01", "2020-02-02"],
                "coordinates": [54.0, 37.0],
                "azimuth_add": 12.5,
            },
        },
        "dates": {"dates": {"Ag": "2020-01-01"}, "date": "2020-01-01"},
    },
    "raw": {"save": {"raw_db_path": "raw/i01.raw.nc"}},
}

_OLD_PROCESSING = {
    "filter": {"min": {"g_minus_1": -1.0}, "max": {"g_minus_1": 1.0}, "bad_p_at_bursts_starts_period": "1h"},
    "input": {"dt_min_binning_proc": 2},
    "out": {"dt_bins": [0, 600], "dt_bins_min_save_text": 0},
}
_NEW_PROCESSING = {
    "processing": {
        "nan_out": {"min": {"g_minus_1": -1.0}, "max": {"g_minus_1": 1.0}},
        "binning": {"dt_min_binning_proc": 2, "dt_bins": [0, 600], "dt_bins_min_save_text": 0},
        "pressure": {"bad_p_at_bursts_starts_period": "1h"},
    },
}

_OLD_WRITE = {
    "out": {
        "not_joined_db_path": "out/noavg.nc",
        "avg_db_path": "out/avg.nc",
        "db_path": "out/proc.nc",
        "overwrite_db": None,
        "text_path": "out/text",
        "text_date_format": "%Y",
        "text_columns": ["v", "p"],
        "split_period": "",
        "b_overwrite_text": False,
        "vsz_targets": {"raw": True, "proc": False, "diagnostics": True},
    },
}
_NEW_WRITE = {
    "write": {
        "nc": {
            "not_joined_db_path": "out/noavg.nc",
            "avg_db_path": "out/avg.nc",
            "db_path": "out/proc.nc",
            "overwrite_db": "append",
        },
        "tsv": {
            "text_path": "out/text",
            "text_date_format": "%Y",
            "text_columns": ["v", "p"],
            "split_period": None,
            "b_overwrite_text": False,
        },
        "veusz": {"raw": True, "proc": False, "diagnostics": True},
    },
}

_OLD_CONTROL = {
    "program": {
        "return_": "<saved_all>",
        "use_h5": "prefer",
        "plot": {"run_overlay": "on", "run_overlay_min_free_mb": 1024},
    },
}
_NEW_CONTROL = {
    "control": {
        "execution": {"return_": "<saved_all>", "use_h5": "prefer"},
        "plot": {"run_overlay": "on", "run_overlay_min_free_mb": 1024},
    },
}

_OLD_EXTENSIONS = {
    "filter": {
        "calib": {
            "blocks": [11, 5],
            "offsets": [1.0, 2.5],
            "std_smooth_sigma": 3.0,
            "A": _APEX_A,
            "M": _APEX_M,
            "min": {"g_minus_1": -2.0},
            "max": {"g_minus_1": 2.0},
            "bad_p_at_bursts_starts_period": "2h",
        },
    },
    "proc": {
        "robust": False,
        "field_magnitude": 52000.0,
        "weighted": False,
        "mad_threshold": 3.5,
        "n_iterations": 7,
        "calibration_projection": "mollweide",
        "coverage_projection": "sphere",
        "dist_outliers_max_pct": 5.0,
        "dist_check_range": [0.1, 0.5],
        "dist_check_steps": 2,
    },
}
_NEW_EXTENSIONS = {
    "extensions": {
        "calibration": {
            "despike": {
                "apex": {"blocks": [11, 5], "offsets": [1.0, 2.5], "std_smooth_sigma": 3.0},
                "A": _APEX_A,
                "M": _APEX_M,
                "limits": {
                    "min": {"g_minus_1": -2.0},
                    "max": {"g_minus_1": 2.0},
                    "bad_p_at_bursts_starts_period": "2h",
                },
            },
            "fit": {
                "robust": {
                    "robust": False,
                    "field_magnitude": 52000.0,
                    "weighted": False,
                    "mad_threshold": 3.5,
                    "n_iterations": 7,
                },
                "plots": {"calibration_projection": "mollweide", "coverage_projection": "sphere"},
                "legacy_rejection": {
                    "dist_outliers_max_pct": 5.0,
                    "dist_check_range": [0.1, 0.5],
                    "dist_check_steps": 2,
                },
            },
        },
    },
}

_CASES = [
    pytest.param(_OLD_LOAD, _NEW_LOAD, id="load"),
    pytest.param(_OLD_COEFFICIENTS, _NEW_COEFFICIENTS, id="coefficients"),
    pytest.param(_OLD_PROCESSING, _NEW_PROCESSING, id="processing"),
    pytest.param(_OLD_WRITE, _NEW_WRITE, id="write"),
    pytest.param(_OLD_CONTROL, _NEW_CONTROL, id="control"),
    pytest.param(_OLD_EXTENSIONS, _NEW_EXTENSIONS, id="extensions"),
]


@pytest.mark.parametrize(("old", "expected"), _CASES)
def test_representative_document(old: dict, expected: dict):
    """A representative old document migrates to the expected nested new document."""
    assert config_migrate.migrate_mapping(old) == expected


@pytest.mark.parametrize(("old", "expected"), _CASES)
def test_idempotent(old: dict, expected: dict):
    """Migrating an already migrated document changes nothing."""
    once = config_migrate.migrate_mapping(old)
    assert config_migrate.migrate_mapping(once) == once


# ---------------------------------------------------------------------------
# Removed / override-only / unknown keys
# ---------------------------------------------------------------------------

_REMOVED_DOC = {
    "input": {
        "path": "raw/i01.txt",
        "text_line_regex": "x",
    },
    "program": {
        "log": "proc",
        "b_interact": True,
    },
    "out": {"b_split_by_time_ranges": True, "b_all_to_one_col": True, "b_del_temp_db": True},
    "filter": {"no_works_noise": {"M": 10}, "calib": {"no_works_noise": {"M": 10}}},
}


def test_removed_keys_reported_and_dropped():
    """Removed keys are listed by legacy_keys and leave no empty section behind."""
    new, removed = config_migrate.migrate_document(_REMOVED_DOC)
    assert new == {"raw": {"path": "raw/i01.txt"}}
    assert set(removed) == {
        "input.text_line_regex",
        "program.log",
        "program.b_interact",
        "out.b_split_by_time_ranges",
        "out.b_all_to_one_col",
        "out.b_del_temp_db",
        "filter.no_works_noise",
        "filter.calib.no_works_noise",
    }
    assert removed == [
        key for key in config_migrate.legacy_keys(_REMOVED_DOC) if key in config_migrate.REMOVED
    ]


def test_prune_legacy_drops_known_leaves_and_empty_sections():
    """prune_legacy deletes known spellings in place; unknown extras survive."""
    doc = {
        "input": {"time_ranges": ["2020-01-01"], "custom": 1},
        "out": {"b_del_temp_db": True},
        "raw": {"time_ranges": ["2024-01-01"]},
    }
    dropped = config_migrate.prune_legacy(doc)
    assert dropped == ["input.time_ranges", "out.b_del_temp_db"], f"dropped mismatch: {dropped!r}"
    assert doc == {"input": {"custom": 1}, "raw": {"time_ranges": ["2024-01-01"]}}, (
        f"pruned document mismatch: {doc!r}"
    )


def test_ptemp_is_override_only_and_flattens_through():
    """PTemp: old spelling hints at +coefficients.PTemp; documents drop it, flat dicts keep it."""
    hint = config_migrate.override_hint("input.coefs.PTemp=[0,1]")
    assert hint == "+coefficients.PTemp", f"PTemp override hint: {hint!r}"
    with pytest.raises(ValueError, match=r"\+coefficients\.PTemp"):
        config_migrate.raise_on_legacy_overrides(["input.coefs.PTemp=[0,1]"])
    migrated = config_migrate.migrate_mapping({"input": {"coefs": {"PTemp": [0, 1]}}})
    assert migrated == {}, f"override-only PTemp must not persist into YAML: {migrated!r}"
    flat = config.flatten_prepare({"PTemp": [0.0, 1.0]})
    assert flat == {"PTemp": [0.0, 1.0]}, f"PTemp must pass through flatten_prepare: {flat!r}"


def test_null_legacy_sections_dropped():
    """A null legacy section has no settings and disappears."""
    assert config_migrate.migrate_mapping({"input": None, "program": {"plot": None}}) == {}


def test_override_only_keys_reported_not_written():
    """Override-only keys are dropped from the document but stay visible as legacy."""
    old = {
        "input": {
            "ids": ["i01"],
            "skiprows": 2,
            "b_correct_raw": True,
            "path_save_diagnostics": "diag",
            "coefs": {"PTemp": [0, 1]},
        },
        "program": {"verbose": "DEBUG"},
    }
    assert config_migrate.migrate_mapping(old) == {}
    assert set(config_migrate.legacy_keys(old)) == set(config_migrate.OVERRIDE_ONLY)


def test_unknown_keys_survive():
    """Hand-edited extras and untouched documents (metadata) are preserved."""
    old = {
        "input": {"path": "raw/i01.txt", "custom": {"keep": 1}},
        "my_extra": [1, 2],
        "metadata": {"devices": {"i01": {"serial": "x"}}},
        "empty_user_mapping": {},
    }
    new = config_migrate.migrate_mapping(old)
    assert new["raw"]["path"] == "raw/i01.txt"
    assert new["input"]["custom"] == {"keep": 1}
    assert new["my_extra"] == [1, 2]
    assert new["metadata"] == {"devices": {"i01": {"serial": "x"}}}
    assert new["empty_user_mapping"] == {}


# ---------------------------------------------------------------------------
# Value migrations
# ---------------------------------------------------------------------------

_MODE = config.TimeCorrectionMode


def _nest(dotted: str, value: Any) -> dict:
    """Build ``{a: {b: value}}`` from ``a.b``."""
    *parents, leaf = dotted.split(".")
    root: dict = {}
    node = root
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value
    return root


def _dig(document: dict, dotted: str) -> Any:
    """Read the value at *dotted*."""
    for part in dotted.split("."):
        document = document[part]
    return document


@pytest.mark.parametrize(
    ("old_key", "old_value", "expected"),
    [
        pytest.param("input.corr_time_mode", True, _MODE.SNAP, id="corr-time-true"),
        pytest.param("input.corr_time_mode", "increase", _MODE.SNAP, id="corr-time-increase"),
        pytest.param(
            "input.corr_time_mode", "delete_inversions", _MODE.CLEANUP, id="corr-time-delete-inversions"
        ),
        pytest.param(
            "input.corr_time_mode",
            "interpolate_dup_time",
            _MODE.INTERPOLATE_DUP,
            id="corr-time-interpolate-dup-time",
        ),
        pytest.param("input.corr_time_mode", None, _MODE.MASK, id="corr-time-none"),
        pytest.param("input.corr_time_mode", False, _MODE.OFF, id="corr-time-false"),
        pytest.param("input.corr_time_mode", "snap", _MODE.SNAP, id="corr-time-already-new"),
        pytest.param("out.overwrite_db", None, config.OverwriteDb.APPEND, id="overwrite-db-none"),
        pytest.param("out.overwrite_db", "", config.OverwriteDb.APPEND, id="overwrite-db-empty"),
        pytest.param("out.overwrite_db", "splice", config.OverwriteDb.SPLICE, id="overwrite-db-splice"),
        pytest.param("out.split_period", "", None, id="split-period-empty"),
        pytest.param("filter.bad_p_at_bursts_starts_period", "", None, id="bad-p-period-empty"),
    ],
)
def test_value_migrations(old_key: str, old_value: Any, expected: Any):
    """Renamed old values land at the mapped target; unlisted values pass through."""
    new = config_migrate.migrate_mapping(_nest(old_key, old_value))
    assert _dig(new, config_migrate.OLD_TO_NEW[old_key]) == expected
