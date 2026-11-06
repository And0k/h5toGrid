"""Cross-package `shared/data_layout` convention contracts.

Root `tests/` keeps only these shared-convention tests: every case asserts that a
consumer package agrees with the canonical `data_layout` contract from
`shared/data_layout/docs/layout.md`. Package-internal behavior stays in the
owning package's suite. All cases are synthetic (`tmp_path` trees or name
corpuses); no binary fixtures.
"""

import pytest
from data_layout import ancestors as dla
from data_layout import constants as dlc
from data_layout import dates as dld
from data_layout import device_ids as dli
from meta_finder import config as mf_config
from meta_finder import parse_cruise_dir_name as mf_cruise
from meta_finder import parse_data_file_name as mf_names
from tcm import _constants as tcm_const
from tcm import paths as tcm_paths


@pytest.mark.parametrize(
    ("name", "expected", "description"),
    [
        ("261006_ANS62", ("26", "10", "06", "_ANS62"), "TCM YYMMDD cruise"),
        ("261015@i76,77", ("26", "10", "15", "@i76,77"), "dated device dir"),
        ("2025-06-20_ABP61", ("25", "06", "20", "_ABP61"), "CTD ISO cruise"),
        ("2024-01_D6", ("24", "01", "", "_D6"), "CTD ISO month-only"),
        ("2024-03-25..26_Nord", ("24", "03", "25", "..26_Nord"), "CTD date range in rest"),
    ],
    ids=["tcm-cruise", "dated-device", "ctd-iso", "ctd-month", "ctd-range"],
)
def test_dated_dir_parsing_matches_canonical(name, expected, description):
    """meta_finder's dated-dir parsing agrees with canonical data_layout.dates."""
    parsed = dld.parse_dated_dir_name(name)
    assert parsed is not None, f"{description}: canonical rejects {name!r}"
    assert (parsed.yy, parsed.mm, parsed.dd, parsed.rest) == expected, (
        f"{description}: canonical parse of {name!r} mismatch"
    )
    assert mf_cruise.parse_dated_dir(name) == {
        "YY": parsed.yy,
        "MM": parsed.mm,
        "DD": parsed.dd,
        "rest": parsed.rest,
    }, f"{description}: meta_finder disagrees with canonical parse of {name!r}"


@pytest.mark.parametrize("name", ["not-dated", "cruise"], ids=["letters", "plain"])
def test_non_dated_dir_rejected_by_both(name):
    """Non-dated names are rejected canonically and by meta_finder's ValueError contract."""
    assert dld.parse_dated_dir_name(name) is None, f"{name!r} should not parse canonically"
    with pytest.raises(ValueError, match="must start with date"):
        mf_cruise.parse_dated_dir(name)


@pytest.mark.parametrize(
    ("device_id", "description"),
    [("i_03", "underscore+zeros"), ("i_b27", "model+underscore"), ("w01", "leading zero")],
    ids=["i_03", "i_b27", "w01"],
)
def test_device_id_normalization_matches_canonical(device_id, description):
    """meta_finder's device-ID normalization agrees with canonical data_layout.device_ids."""
    expected = dli.normalize_device_id(device_id)
    assert expected is not None, f"{description}: canonical rejects {device_id!r}"
    assert mf_names.normalize_device_id(device_id) == expected, (
        f"{description}: meta_finder normalizes {device_id!r} differently than canonical"
    )


def test_extension_sets_match_canonical():
    """meta_finder and tcm extension sets mirror canonical data_layout.constants."""
    cfg = mf_config.Config()
    assert (cfg.extensions_text, cfg.extensions_archive) == (set(dlc.text_exts), set(dlc.archive_exts)), (
        "meta_finder text/archive extensions diverge from canonical sets"
    )
    assert (cfg.extensions_hdf5, cfg.extensions_nc) == (set(dlc.hdf5_exts), set(dlc.nc_exts)), (
        "meta_finder hdf5/nc extensions diverge from canonical sets"
    )
    assert cfg.extensions_binary == set(dlc.binary_exts), "meta_finder binary set is not hdf5|nc"
    assert (tcm_const.EXT_CSV, tcm_const.EXT_HDF5) == (set(dlc.text_exts), set(dlc.hdf5_exts)), (
        "tcm csv/hdf5 extensions diverge from canonical sets"
    )
    assert (tcm_const.EXT_NC, tcm_const.ARCHIVE_EXTS) == (set(dlc.nc_exts), set(dlc.archive_exts)), (
        "tcm nc/archive extensions diverge from canonical sets"
    )
    assert tcm_const.EXT_BINARY == set(dlc.binary_exts), "tcm binary set is not hdf5|nc"
    assert tcm_const.RAW_DIR_NAME == dlc.raw_dir, "tcm raw anchor name diverges from canonical"


def test_info_device_names_match_canonical():
    """meta_finder info-device file names are the canonical constants."""
    assert mf_config.DEVICES_FILE_NAME == dlc.info_devices_json, "json info name diverged"
    assert mf_config.DEVICES_FILE_NAME_YAML == dlc.info_devices_yaml, "yaml info name diverged"
    assert mf_config.DEVICES_FILE_NAME_UPD == dlc.info_devices_meta, "meta info name diverged"


@pytest.mark.parametrize(
    ("relative", "expected", "description"),
    [
        (("261006_ANS62", "_raw"), "_raw", "nested _raw ancestor"),
        (("261006_ANS62", "_RAW"), "_RAW", "case-insensitive _raw ancestor"),
        (("261006_ANS62", "text_output"), None, "no raw marker yields None"),
    ],
    ids=["nested", "case", "absent"],
)
def test_find_dir_raw_matches_canonical(tmp_path, relative, expected, description):
    """tcm's raw-dir resolution agrees with canonical data_layout.ancestors."""
    leaf = tmp_path.joinpath(*relative)
    leaf.mkdir(parents=True)
    expected_dir = tmp_path.joinpath(*relative[: relative.index(expected) + 1]) if expected else None
    assert dla.find_raw_dir(leaf) == expected_dir, f"{description}: unexpected canonical result under {leaf}"
    assert tcm_paths.find_dir_raw(leaf) == expected_dir, (
        f"{description}: tcm disagrees with canonical resolution under {leaf}"
    )


@pytest.mark.parametrize(
    ("parts", "description"),
    [
        (("261006_ANS62", "261015@i76,77"), "TCM cruise with dated device"),
        (("261006_ANS62", "inclinometer", "261015@i76,77"), "TCM container intermediate"),
        (("2025-06-20_ABP61", "CTD", "SST48"), "CTD ISO cruise with probe dirs"),
        (("221103@ib26,28-30",), "top-level dated device is its own cruise"),
    ],
    ids=["tcm-device", "tcm-container", "ctd-iso", "top-level"],
)
def test_cruise_resolution_on_synthetic_tree(tmp_path, parts, description):
    """Canonical cruise resolution holds on synthetic TCM/CTD trees (layout.md table)."""
    device = tmp_path.joinpath(*parts)
    device.mkdir(parents=True)
    assert dld.resolve_cruise_dir(device) == (tmp_path / parts[0]), (
        f"{description}: cruise of {device} is not {parts[0]}"
    )
