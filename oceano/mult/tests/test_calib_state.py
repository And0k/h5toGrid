"""Instant-trigger contract: readiness, the two dataset-free calls, the YAML patch.

The Tk original lives in ``tcm_gui.sheet.instant_calib``; these pin the Panel
equivalent and the shared ``tcm`` calls behind it.
"""

from __future__ import annotations

import numpy as np
import pytest

from mult.calib_state import (
    NAN,
    Triggers,
    apply,
    azimuth_shift,
    calib_patch,
    read_triggers,
    rz,
    state,
    states,
    to_prepare_coefs,
)

G0XYZ = (0.0, 0.0, 1.0)  # already at the zero point → Rz must be identity
COORDS = (54.70, 20.51)  # Baltic, for a non-zero magnetic declination


class TestTriState:
    @pytest.mark.parametrize(
        ("kind", "triggers", "expected"),
        [
            pytest.param("g0xyz", Triggers(), "empty", id="g0xyz-nothing"),
            pytest.param("coordinates", Triggers(), "empty", id="coords-nothing"),
            pytest.param("azimuth_add", Triggers(), "empty", id="add-nothing"),
            pytest.param("g0xyz", Triggers(g0xyz=(0.0, NAN, 1.0)), "incomplete", id="g0xyz-partial"),
            pytest.param("g0xyz", Triggers(g0xyz=(0.0, NAN, NAN)), "incomplete", id="g0xyz-one-cell"),
            pytest.param("coordinates", Triggers(coordinates=(54.70,)), "incomplete", id="coords-partial"),
            pytest.param("g0xyz", Triggers(g0xyz=(0.0, 0.0, 1.0)), "ready", id="g0xyz-complete"),
            pytest.param("coordinates", Triggers(coordinates=(54.70, 20.51)), "ready", id="coords-complete"),
            pytest.param("azimuth_add", Triggers(azimuth_add=12.5), "ready", id="add-offset"),
            # zero is the schema default, not a half-typed trigger
            pytest.param("azimuth_add", Triggers(azimuth_add=0.0), "empty", id="add-zero"),
        ],
    )
    def test_state_of_every_trigger_for_representative_values(self, kind, triggers, expected) -> None:
        """``empty`` = nothing to apply, ``incomplete`` = blocks Run, ``ready`` = applies."""
        assert state(triggers, kind) == expected

    def test_states_feeds_the_run_gate(self) -> None:
        from mult import run_lifecycle

        verdicts = states(Triggers(g0xyz=(0.0, NAN, NAN), azimuth_add=0.0))
        assert verdicts["g0xyz"] == "incomplete"
        assert run_lifecycle.blocking(verdicts) == ["g0xyz"]


class TestReadTriggers:
    def test_a_config_round_trips_into_triggers(self) -> None:
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "coefficients": {
                    "corrections": {
                        "zeroing": {"g0xyz": list(G0XYZ)},
                        "azimuth": {"azimuth_add": 12.5},
                    }
                }
            }
        )
        t = read_triggers(cfg)
        assert t.g0xyz_ready and t.add_ready and not t.coords_ready

    def test_an_absent_block_is_all_empty(self) -> None:
        from omegaconf import OmegaConf

        assert states(read_triggers(OmegaConf.create({}))) == {k: "empty" for k in states(Triggers())}


class TestApply:
    def test_a_ready_trigger_produces_coefficients(self, identity_coefs: dict) -> None:
        out = apply("g0xyz", Triggers(g0xyz=G0XYZ), identity_coefs)
        assert out is not None and np.allclose(np.asarray(out["Rz"]), np.eye(3))

    def test_an_offset_trigger_moves_the_stored_shift(self, identity_coefs: dict) -> None:
        out = apply("azimuth_add", Triggers(azimuth_add=12.5), identity_coefs)
        assert out is not None and out["azimuth_shift_deg"] != identity_coefs["azimuth_shift_deg"]

    def test_an_unready_trigger_returns_none_and_writes_nothing(self, identity_coefs: dict) -> None:
        assert apply("g0xyz", Triggers(), identity_coefs) is None
        assert apply("coordinates", Triggers(coordinates=(54.7,)), identity_coefs) is None

    def test_an_unknown_kind_is_a_key_error(self, identity_coefs: dict) -> None:
        with pytest.raises(KeyError):
            apply("time_ranges_zeroing", Triggers(g0xyz=G0XYZ), identity_coefs)

    def test_the_source_coefficients_are_not_mutated(self, identity_coefs: dict) -> None:
        apply("g0xyz", Triggers(g0xyz=G0XYZ), identity_coefs)
        assert "Rz" not in identity_coefs


def test_g0xyz_ready_requires_three_finite() -> None:
    assert Triggers(g0xyz=G0XYZ).g0xyz_ready
    assert not Triggers().g0xyz_ready
    assert not Triggers(g0xyz=(0.0, 0.0)).g0xyz_ready
    assert not Triggers(g0xyz=(0.0, float("nan"), 1.0)).g0xyz_ready


def test_coords_ready_requires_the_pair() -> None:
    assert Triggers(coordinates=COORDS).coords_ready
    assert not Triggers(coordinates=(54.70,)).coords_ready
    assert not Triggers().coords_ready


def test_add_zero_is_not_a_trigger() -> None:
    """Zero is the schema default — a pending trigger for it would be a lie."""
    assert Triggers(azimuth_add=0.0).azimuth_add is not None
    assert not Triggers(azimuth_add=0.0).add_ready
    assert not Triggers().add_ready  # unset (NaN) is not a trigger either
    assert Triggers(azimuth_add=12.5).add_ready


def test_rz_none_when_not_ready(identity_coefs: dict) -> None:
    assert rz(Triggers(), identity_coefs) is None
    assert rz(Triggers(g0xyz=(0.0, 1.0)), identity_coefs) is None


def test_rz_is_orthonormal_rotation(identity_coefs: dict) -> None:
    matrix = rz(Triggers(g0xyz=G0XYZ), identity_coefs)
    assert matrix is not None
    np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(matrix), 1.0)


def test_rz_matches_the_pipeline_call(identity_coefs: dict) -> None:
    """The lab must call ``get_coef_zeroing_matrix`` with exactly the Run arguments."""
    from tcm._xr.coefs import get_coef_zeroing_matrix

    expected, _ = get_coef_zeroing_matrix(
        Rz=None, g0xyz=np.asarray(G0XYZ, dtype=np.float64), Ag=identity_coefs["Ag"], Cg=identity_coefs["Cg"]
    )
    np.testing.assert_allclose(rz(Triggers(g0xyz=G0XYZ), identity_coefs), expected)


def test_azimuth_shift_applies_declination_and_add() -> None:
    """Both triggers compose, and the result is the pipeline's own value."""
    from tcm.incl_calc.coefs import get_coef_azimuth_shift

    triggers = Triggers(coordinates=COORDS, azimuth_add=12.5)
    expected = get_coef_azimuth_shift(12.5, COORDS, 0.0)
    assert azimuth_shift(0.0, triggers) == pytest.approx(float(expected))
    assert azimuth_shift(0.0, triggers) != 0.0  # declination + add actually move it


def test_azimuth_shift_is_rebuilt_not_accumulated() -> None:
    """A slider drag re-derives from the stored base; it must not add twice."""
    triggers = Triggers(azimuth_add=10.0)
    first = azimuth_shift(5.0, triggers)
    assert azimuth_shift(5.0, triggers) == first == 15.0


def test_calib_patch_omits_unset_triggers() -> None:
    """Empty keys would clear a one-shot block a later Run still needs."""
    assert calib_patch(Triggers()) == {}


def test_calib_patch_carries_ready_values_and_windows() -> None:
    patch = calib_patch(
        Triggers(
            g0xyz=G0XYZ,
            coordinates=COORDS,
            azimuth_add=3.0,
            time_ranges_zeroing=(("2024-01-01T00:00:00", "2024-01-01T00:10:00"),),
        )
    )
    assert patch == {
        "zeroing": {
            "g0xyz": [0.0, 0.0, 1.0],
            "time_ranges": [["2024-01-01T00:00:00", "2024-01-01T00:10:00"]],
        },
        "azimuth": {"coordinates": [54.70, 20.51], "azimuth_add": 3.0},
    }


def test_to_prepare_coefs_uses_the_pipeline_kwarg_shapes() -> None:
    kwargs = to_prepare_coefs(
        Triggers(
            g0xyz=G0XYZ,
            coordinates=COORDS,
            azimuth_add=3.0,
            time_ranges_azimuth=(("2024-01-01T00:00:00", "2024-01-01T00:10:00"),),
        )
    )
    assert kwargs["coordinates"] == COORDS  # tuple — prepare_coefs takes a tuple
    assert kwargs["time_ranges_azimuth"] == [["2024-01-01T00:00:00", "2024-01-01T00:10:00"]]
    assert set(kwargs) == {"g0xyz", "coordinates", "azimuth_add", "time_ranges_azimuth"}
    assert to_prepare_coefs(Triggers()) == {}
