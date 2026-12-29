"""Headless trigger state/parse contract for :mod:`tcm_gui.sheet.instant_calib`.

Each trigger enables its box only when complete and finite; blank/default
values are synced, while partial, text, NaN and infinity are incomplete.
"""

from __future__ import annotations

import numpy as np
import pytest

from tcm_gui.sheet import instant_calib as ic

_AG = np.eye(3) * 0.00173
_CG = np.array([10.0, 10.0, 10.0])

_STATE_FNS = {
    "g0xyz": (ic.g0xyz_state, ic.is_g0xyz_pending),
    "coordinates": (ic.coords_state, ic.is_coords_pending),
    "azimuth_add": (ic.add_state, ic.is_add_pending),
}


@pytest.mark.parametrize(
    ("kind", "cells", "expected"),
    [
        pytest.param("g0xyz", ["", "", ""], "empty", id="g0xyz-blank"),
        pytest.param("g0xyz", ["0", "0", "0"], "empty", id="g0xyz-zero-vector"),
        pytest.param("g0xyz", ["1", "2", "3"], "ready", id="g0xyz-ready"),
        pytest.param("g0xyz", ["1", "", "3"], "incomplete", id="g0xyz-partial"),
        pytest.param("g0xyz", ["1", "abc", "3"], "incomplete", id="g0xyz-text"),
        pytest.param("g0xyz", ["nan", "0", "0"], "incomplete", id="g0xyz-nan"),
        pytest.param("g0xyz", ["inf", "0", "0"], "incomplete", id="g0xyz-inf"),
        pytest.param("coordinates", ["", ""], "empty", id="coords-blank"),
        pytest.param("coordinates", ["54.7", "20.5"], "ready", id="coords-ready"),
        pytest.param("coordinates", ["", "1"], "incomplete", id="coords-partial"),
        pytest.param("coordinates", ["54.7", "abc"], "incomplete", id="coords-text"),
        pytest.param("coordinates", ["nan", "20.5"], "incomplete", id="coords-nan"),
        pytest.param("azimuth_add", "", "empty", id="add-blank"),
        pytest.param("azimuth_add", "0", "empty", id="add-zero"),
        pytest.param("azimuth_add", "2.5", "ready", id="add-ready"),
        pytest.param("azimuth_add", "abc", "incomplete", id="add-text"),
        pytest.param("azimuth_add", "nan", "incomplete", id="add-nan"),
        pytest.param("azimuth_add", "inf", "incomplete", id="add-inf"),
    ],
)
def test_state_matrix(kind, cells, expected):
    state, pending = _STATE_FNS[kind]
    assert state(cells) == expected, f"{kind}: {cells!r} -> {state(cells)!r}, expected {expected!r}"
    assert pending(cells) is (expected == "ready"), f"{kind}: pending disagrees with {expected=!r}"


@pytest.mark.parametrize(
    ("parser", "cells", "expected"),
    [
        pytest.param(ic.parse_g0xyz, ["1", "2", "3"], [1.0, 2.0, 3.0], id="g0xyz-valid"),
        pytest.param(ic.parse_coords, ["", ""], None, id="coords-blank"),
        pytest.param(ic.parse_coords, ["54.7", "20.5"], [54.7, 20.5], id="coords-valid"),
        pytest.param(ic.parse_add, "", None, id="add-blank"),
        pytest.param(ic.parse_add, "0", None, id="add-zero"),
        pytest.param(ic.parse_add, "2.5", 2.5, id="add-valid"),
    ],
)
def test_parse_valid(parser, cells, expected):
    assert parser(cells) == expected


@pytest.mark.parametrize(
    ("parser", "cells", "match"),
    [
        pytest.param(
            ic.parse_g0xyz,
            ["1", "", "3"],
            "coefficients.corrections.zeroing.g0xyz",
            id="g0xyz-partial",
        ),
        pytest.param(
            ic.parse_g0xyz,
            ["nan", "0", "0"],
            "coefficients.corrections.zeroing.g0xyz",
            id="g0xyz-nan",
        ),
        pytest.param(ic.parse_coords, ["", "1"], "lat='' lon='1'", id="coords-partial"),
        pytest.param(
            ic.parse_coords,
            ["nan", "20.5"],
            "coefficients.corrections.azimuth.coordinates",
            id="coords-nan",
        ),
        pytest.param(
            ic.parse_add,
            "abc",
            "coefficients.corrections.azimuth.azimuth_add",
            id="add-text",
        ),
        pytest.param(
            ic.parse_add,
            "inf",
            "coefficients.corrections.azimuth.azimuth_add",
            id="add-inf",
        ),
    ],
)
def test_parse_rejects(parser, cells, match):
    with pytest.raises(ValueError, match=match):
        parser(cells)


def test_rz_matches_pipeline():
    """Same entry point as prepare_coefs g0xyz path → 3×3 rotation."""
    from tcm._xr.coefs import get_coef_zeroing_matrix

    expect, _ = get_coef_zeroing_matrix(Rz=None, g0xyz=np.array([0.1, 0.2, 9.8]), Ag=_AG, Cg=_CG)
    got = ic.rz_from_g0xyz([0.1, 0.2, 9.8], _AG, _CG)
    np.testing.assert_allclose(got, np.asarray(expect))


def test_shift_adds_once():
    assert ic.shift_with_tuning(180.0, 2.5, None) == pytest.approx(182.5)
    assert ic.shift_with_tuning(180.0, None, None) == pytest.approx(180.0)
