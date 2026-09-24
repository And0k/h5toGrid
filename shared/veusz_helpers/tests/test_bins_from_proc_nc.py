"""``vsz_draw_init_tcm`` bin discovery — ``use_bins`` follows the processed file, not a hardcoded set.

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
    ("groups", "expected"),
    [
        pytest.param([], {}, id="no_groups"),
        pytest.param(["incl67"], {}, id="only_raw_table"),
        pytest.param(["i_bin2s"], {"": 2}, id="single_bin"),
        pytest.param(["i_bin600s", "i_bin3600s"], {"": 600, "bin_": 3600}, id="two_bins_sorted"),
        pytest.param(
            ["w_bin600s", "i_bin2s", "i_bin3600s", "i_bin7200s"],
            {"": 2, "bin_": 600, "bin2_": 3600, "bin3_": 7200},
            id="real_layout_sorted_by_size",
        ),
    ],
)
def test_bins_from_proc_nc(tmp_path, groups, expected):
    nc = tmp_path / "260711.proc.nc"
    _write_groups(nc, groups)
    assert vsz_draw_init_tcm.bins_from_proc_nc(nc) == expected


def test_bins_from_proc_nc_unreadable(tmp_path):
    assert vsz_draw_init_tcm.bins_from_proc_nc(tmp_path / "missing.nc") == {}


def test_bins_prefixes_cover_many_bins():
    """Prefix list is long enough for any realistic out.dt_bins."""
    assert len(vsz_draw_init_tcm.BIN_PREFIXES) >= 8
    assert len(set(vsz_draw_init_tcm.BIN_PREFIXES)) == len(vsz_draw_init_tcm.BIN_PREFIXES)
    assert vsz_draw_init_tcm.DEFAULT_USE_BINS == {"": 2, "bin_": 600, "bin2_": 3600}
