"""``vsz_draw_init_tcm`` bin discovery — ``cfg.bins`` follows the processed file, not a hardcoded set.

TDD: expectations come from the real layout ``260711.proc.nc`` groups
(``i_bin2s``, ``i_bin600s``, ``i_bin3600s``, ``i_bin7200s``).
"""

import h5py
import pytest

from veusz_helpers.common import vsz_draw_init_tcm


def _write_groups(path, names):
    with h5py.File(path, "w") as h:
        for name in names:
            h.create_group(name)


@pytest.mark.parametrize(
    ("groups", "expected", "test_description"),
    [
        pytest.param([], {}, "no bin groups give no bins", id="no_groups"),
        pytest.param(["incl67"], {}, "raw table alone gives no bins", id="only_raw_table"),
        pytest.param(["i_bin2s"], {"": 2}, "a ≤5 s finest bin keeps the empty prefix", id="single_bin"),
        pytest.param(
            ["i_bin600s", "i_bin3600s"],
            {"bin_": 600, "bin2_": 3600},
            "no ≤5 s bin means no empty prefix, finest takes bin_",
            id="two_bins_sorted",
        ),
        pytest.param(
            ["i_bin5s", "i_bin600s"],
            {"": 5, "bin_": 600},
            "a 5 s finest bin still keeps the empty prefix",
            id="boundary_keeps_empty",
        ),
        pytest.param(
            ["i_bin6s", "i_bin600s"],
            {"bin_": 6, "bin2_": 600},
            "a 6 s finest bin loses the empty prefix",
            id="boundary_drops_empty",
        ),
        pytest.param(
            ["i_bin3600s", "i_bin600s"],
            {"bin_": 600, "bin2_": 3600},
            "groups assign ascending regardless of file order",
            id="unordered_groups",
        ),
        pytest.param(
            ["w_bin600s", "i_bin2s", "i_bin3600s", "i_bin7200s"],
            {"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200},
            "real layout sorts by size with the empty prefix first",
            id="real_layout_sorted_by_size",
        ),
    ],
)
def test_bins_from_proc_nc(tmp_path, groups, expected, test_description):
    nc = tmp_path / "260711.proc.nc"
    _write_groups(nc, groups)
    assert vsz_draw_init_tcm.bins_from_proc_nc(nc) == expected, (
        f"{test_description}: got {vsz_draw_init_tcm.bins_from_proc_nc(nc)!r}"
    )


def test_bins_from_proc_nc_unreadable(tmp_path):
    assert vsz_draw_init_tcm.bins_from_proc_nc(tmp_path / "missing.nc") == {}


def test_bins_prefixes_cover_many_bins():
    """Prefix list is long enough for any realistic out.dt_bins."""
    assert len(vsz_draw_init_tcm.BIN_PREFIXES) >= 8
    assert len(set(vsz_draw_init_tcm.BIN_PREFIXES)) == len(vsz_draw_init_tcm.BIN_PREFIXES)
    assert vsz_draw_init_tcm.DEFAULT_BINS == {"": 2, "bin_": 600, "bin2_": 3600}


@pytest.mark.parametrize(
    ("bin0name", "expected", "test_description"),
    [
        pytest.param("", "probe", "legacy empty finest bin keeps the plain probe dataset", id="empty_prefix"),
        pytest.param(
            "bin_",
            "bin_probe",
            "no empty-prefix bin means the probe dataset carries the finest bin prefix",
            id="shifted_prefix",
        ),
    ],
)
def test_probe_column_name(bin0name, expected, test_description):
    assert vsz_draw_init_tcm.probe_column_name(bin0name) == expected, (
        f"{test_description}: got {vsz_draw_init_tcm.probe_column_name(bin0name)!r}"
    )
