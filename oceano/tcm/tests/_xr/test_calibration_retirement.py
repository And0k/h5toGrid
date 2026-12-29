"""Calibration retirement: normal-YAML persistence and `-calib` retirement."""

from __future__ import annotations

import pytest

from tcm import config_yaml, format, processing

RZ = [[1, 0, 0], [0, 0.9848, -0.1736], [0, 0.1736, 0.9848]]


def _read(path) -> dict:
    return config_yaml._ry(write=False).load(path.open(encoding="utf-8")) or {}


@pytest.mark.parametrize(
    ("calib", "expected", "test_description"),
    [
        pytest.param({}, False, "Empty calib is inactive", id="empty"),
        pytest.param(
            {"corrections": {"zeroing": {"g0xyz": [1.0, 2.0, 3.0]}}},
            True,
            "g0xyz triggers calibration",
            id="g0xyz",
        ),
        pytest.param(
            {"corrections": {"zeroing": {"time_ranges": ["2024-01-01T00:00:00"]}}},
            True,
            "zeroing window triggers calibration",
            id="zeroing",
        ),
        pytest.param(
            {"corrections": {"azimuth": {"coordinates": [55.0, 37.0]}}},
            True,
            "coordinates trigger azimuth",
            id="coordinates",
        ),
        pytest.param(
            {"corrections": {"azimuth": {"azimuth_add": 2.5}}},
            True,
            "non-zero azimuth_add triggers",
            id="azimuth-add",
        ),
        pytest.param(
            {"corrections": {"azimuth": {"azimuth_add": 0}}},
            False,
            "zero azimuth_add is inactive",
            id="azimuth-zero",
        ),
    ],
)
def test_calib_is_active(calib, expected, test_description):
    cfg = {"coefficients": calib}
    assert config_yaml.calib_is_active(cfg) is expected, (
        f"{test_description}: got {config_yaml.calib_is_active(cfg)!r}"
    )


def test_retire_calib_file_keeps_identity(tmp_path):
    """Retiring appends the normalized `calib` comment and preserves content."""
    calib = tmp_path / "@i64.yaml"
    original = (
        "raw:\n    path: data/@i_064.TXT\n"
        "coefficients:\n    corrections:\n      azimuth:\n        azimuth_add: 2.5\n"
    )
    calib.write_text(original, encoding="utf-8")

    retired = config_yaml.retire_calib_file(calib)

    assert retired.name == "@i64-calib.yaml", f"unexpected retired name {retired.name!r}"
    assert format.is_calibration_stem(retired.stem), "retired stem must be explicit-only"
    assert retired.read_text(encoding="utf-8") == original, "retirement must be a pure rename"
    assert not calib.exists(), "original name must be freed"


def test_retire_calib_file_collision_keeps_comment(tmp_path):
    """An existing `-calib` target gets an ordinal prefix, never a changed comment."""
    (tmp_path / "@i64-calib.yaml").write_text("raw:\n    path: x\n", encoding="utf-8")
    calib = tmp_path / "@i64.yaml"
    calib.write_text("raw:\n    path: y\n", encoding="utf-8")

    retired = config_yaml.retire_calib_file(calib)

    assert retired.name == "_1@i64-calib.yaml", f"unexpected collision name {retired.name!r}"
    assert format.is_calibration_stem(retired.stem), "ordinal prefix must not change the comment"


def test_retire_calibration_updates_existing_normal(tmp_path):
    """An existing normal config receives changed coefs; calib is consumed and retired."""
    src = tmp_path / "@i_064.TXT"
    src.write_text("dummy\n", encoding="utf-8")
    calib = tmp_path / "251204_1817@i64.yaml"
    calib.write_text(
        f"# @package _global_\nraw:\n    path: {src.as_posix()}\n"
        "coefficients:\n    corrections:\n      zeroing:\n        g0xyz: [1.0, 2.0, 3.0]\n",
        encoding="utf-8",
    )
    normal = tmp_path / "250101_0000@i64.yaml"
    normal.write_text(f"# @package _global_\nraw:\n    path: {src.as_posix()}\n", encoding="utf-8")

    result = processing._retire_calibration(
        {"raw": {"path": str(src)}},
        calib,
        src,
        {"Rz": RZ},
        {"Rz": "2024-06-13T12:00:00"},
        {"Rz": RZ},
        {"Rz": "2024-06-13T12:00:00"},
        "2024-06-13T12:00:00",
    )

    assert result == normal, f"normal path not returned, got {result!r}"
    stored = _read(normal)["coefficients"]
    assert stored["Rz"] == RZ, f"calibrated coefs not written: {stored.get('Rz')!r}"
    assert "corrections" not in stored, f"normal config must stay trigger-free: {stored!r}"
    retired = tmp_path / "251204_1817@i64-calib.yaml"
    assert retired.is_file(), "calibration config was not retired"
    assert "corrections" not in _read(retired)["coefficients"], (
        "one-shot triggers were not consumed"
    )


def test_retire_calibration_creates_normal_when_missing(tmp_path, mocker):
    """No normal config: generation runs, then full coefs are written into it."""
    src = tmp_path / "@i_064.TXT"
    src.write_text("dummy\n", encoding="utf-8")
    calib = tmp_path / "251204_1817@i64.yaml"
    calib.write_text(
        f"# @package _global_\nraw:\n    path: {src.as_posix()}\n"
        "coefficients:\n    corrections:\n      azimuth:\n        azimuth_add: 2.5\n",
        encoding="utf-8",
    )
    normal = tmp_path / "250101_0000@i64.yaml"

    def _generate(*_args, **_kwargs):
        normal.write_text(
            f"# @package _global_\nraw:\n    path: {src.as_posix()}\n", encoding="utf-8"
        )

    mocker.patch.object(config_yaml, "save_config_to_yaml", side_effect=_generate)

    result = processing._retire_calibration(
        {"raw": {"path": str(src)}},
        calib,
        src,
        {"Rz": RZ},
        {"Rz": "2024-06-13T12:00:00"},
        {},
        {},
        "2024-06-13T12:00:00",
    )

    assert result == normal, f"generated normal path not returned, got {result!r}"
    assert _read(normal)["coefficients"]["Rz"] == RZ, (
        "full calibrated coefs must be written"
    )
    assert (tmp_path / "251204_1817@i64-calib.yaml").is_file(), "calib config not retired"


def test_retire_calibration_failure_keeps_calib(tmp_path, mocker):
    """A failed normal-YAML write restores the calib name and keeps triggers."""
    src = tmp_path / "@i_064.TXT"
    src.write_text("dummy\n", encoding="utf-8")
    calib = tmp_path / "251204_1817@i64.yaml"
    original = (
        f"# @package _global_\nraw:\n    path: {src.as_posix()}\n"
        "coefficients:\n    corrections:\n      azimuth:\n        azimuth_add: 2.5\n"
    )
    calib.write_text(original, encoding="utf-8")
    mocker.patch.object(config_yaml, "save_config_to_yaml", side_effect=OSError("write failed"))

    result = processing._retire_calibration(
        {"raw": {"path": str(src)}}, calib, src, {"Rz": RZ}, {}, {}, {}, None
    )

    assert result is None, "failure must not report a rebind target"
    assert calib.read_text(encoding="utf-8") == original, "calibration config was not restored"
    assert "corrections" in _read(calib)["coefficients"], "triggers must survive for retry"
