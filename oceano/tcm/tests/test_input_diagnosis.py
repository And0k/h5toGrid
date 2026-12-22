"""Input diagnosis: provable reasons for a failed scan, never blaming ``_raw``.

``find_dir_raw_absolute`` always resolves an anchor (nearest ``_raw`` or the
fallback directory), so "not under _raw" is not a truthful refusal reason and
must never appear in a diagnosis.
"""

from __future__ import annotations

import zipfile

import pytest

from tcm import input_diagnosis, policy, schema


@pytest.fixture
def io_policy(monkeypatch):
    """Force the live I/O policy (``h5`` on/off) for diagnosis calls."""

    def _set(h5: bool) -> None:
        monkeypatch.setattr(policy, "io", lambda: policy.IOPolicy(request=schema.UseH5.AUTO, available=h5))

    return _set


def _assert_reason(actual: str | None, expected: str | None, case: str) -> None:
    """Shared assertion: expected fragment present (or ``None`` exactly)."""
    assert "_raw" not in (actual or ""), f"{case}: _raw is never a truthful reason, got {actual!r}"
    if expected is None:
        assert actual is None, f"{case}: expected no specific reason, got {actual!r}"
    else:
        assert actual is not None and expected in actual, f"{case}: expected ~{expected!r}, got {actual!r}"


@pytest.mark.parametrize(
    ("h5", "name", "expected"),
    [
        pytest.param(False, "i01.nc", "not supported here", id="nc_h5_unavailable"),
        pytest.param(True, "i01.raw.nc", None, id="raw_nc_h5_available"),
        pytest.param(True, "i01.proc_noAvg.nc", None, id="combine_input_not_refused"),
        pytest.param(True, "i01.txt", None, id="text_not_binary"),
    ],
)
def test_check_unsupported(tmp_path, io_policy, h5, name, expected):
    io_policy(h5)
    p = tmp_path / name
    p.write_text("x")
    _assert_reason(input_diagnosis.check_unsupported(p), expected, f"check_unsupported({name}, h5={h5})")


@pytest.mark.parametrize(
    ("h5", "name", "expected"),
    [
        pytest.param(True, "data.nc", "no probe identity", id="nc_without_identity"),
        pytest.param(False, "i01.nc", "not supported here", id="nc_h5_unavailable"),
        pytest.param(True, "i01.proc.nc", "processed output", id="processed_nc"),
        pytest.param(True, "i01.proc_Avg.h5", "processed output", id="processed_h5_legacy"),
        pytest.param(True, "i01.raw.nc", None, id="raw_nc_valid"),
        pytest.param(True, "i01.txt", None, id="text_with_identity"),
        pytest.param(True, "notes.txt", "without probe identity", id="text_without_identity"),
        pytest.param(True, "readme.md", "text file of unknown type", id="text_unknown_type"),
        pytest.param(True, "blob.bin", "unknown type", id="binary_not_archive"),
    ],
)
def test_explain_file(tmp_path, io_policy, h5, name, expected):
    io_policy(h5)
    p = tmp_path / name
    # NUL bytes for the unknown binary case, readable text otherwise.
    p.write_bytes(b"\x00\x01\x02") if name == "blob.bin" else p.write_text("some text")
    _assert_reason(input_diagnosis.explain(p), expected, f"explain({name}, h5={h5})")


def test_explain_missing_path(tmp_path):
    _assert_reason(input_diagnosis.explain(tmp_path / "ghost"), "path does not exist", "missing path")


def test_explain_directory_keeps_discovery_message(tmp_path):
    _assert_reason(input_diagnosis.explain(tmp_path), None, "directory miss is discovery's to describe")


def test_explain_archive_without_probe_members(tmp_path):
    p = tmp_path / "data.rar"  # suffix is a hint only: content decides readability
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("readme.txt", "hello")
    _assert_reason(
        input_diagnosis.explain(p), "archive is readable but holds no probe data", "archive without members"
    )


def test_explain_archive_member_missing(tmp_path):
    p = tmp_path / "data.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("i01.txt", "x")
    _assert_reason(
        input_diagnosis.explain(p / "missing.txt"), "archive member not found", "composite member missing"
    )


def test_explain_archive_file_missing(tmp_path):
    _assert_reason(
        input_diagnosis.explain(tmp_path / "absent.zip" / "i01.txt"),
        "archive not found",
        "composite archive missing",
    )
