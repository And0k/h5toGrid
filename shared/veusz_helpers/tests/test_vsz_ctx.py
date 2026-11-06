"""Veusz context bridge, package facades and inject-free module contract.

Locks the refactor (see ``docs/vsz_contract.md``): py modules are normally imported and reach
Veusz builtins only via :mod:`vsz_ctx`; ``exec_module_into_globals`` remains for the
Veusz-document layer (GUI-saved ``~drawer@*.vsz``, cruise-local ``vsz*`` modules).
"""

import re
from pathlib import Path
from unittest.mock import Mock

import pytest

from veusz_helpers.common import vsz_ctx, vsz_loader, vsz_load, vsz_names
from veusz_helpers.common import vsz_func

COMMON = Path(vsz_ctx.__file__).parent
#: Py modules that must not call Veusz builtins bare (only ``ctx.*`` through the bridge)
_PY_MODULE_DIRS = (COMMON / "vsz_load", COMMON / "vsz_func")


def _bare_builtin_calls(path: Path) -> list[str]:
    """Lines with a builtin call NOT prefixed by ``ctx.`` (tokenize: strings/comments ignored)."""
    import io
    import tokenize

    text = path.read_text(encoding="utf-8")
    offenders, prev = [], None
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if (
            tok.type == tokenize.NAME
            and tok.string in vsz_ctx.BUILTINS
            and (prev is None or prev.string != ".")
        ):
            offenders.append(
                f"{path.name}:{tok.start[0]}: {text.splitlines()[tok.start[0] - 1].strip()[:80]}"
            )
        if tok.type not in (
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.COMMENT,
        ):
            prev = tok
    return offenders


@pytest.fixture
def bridged():
    """Bridge mock Veusz builtins; yields the mocked builtins dict."""
    mocks = {name: Mock(name=name) for name in vsz_ctx.BUILTINS}
    vsz_ctx.veusz_bridge(mocks, warn_missing=False)
    yield mocks
    vsz_ctx.veusz_bridge({}, warn_missing=False)  # unbridge after test


class TestBridge:
    def test_builtins_reachable_after_bridge(self, bridged):
        assert vsz_ctx.ImportFileHDF5 is bridged["ImportFileHDF5"]
        assert vsz_ctx.SetDataExpression is bridged["SetDataExpression"]

    def test_unbridged_access_raises_with_hint(self):
        vsz_ctx.veusz_bridge({}, warn_missing=False)
        with pytest.raises(AttributeError, match="veusz_bridge"):
            vsz_ctx.ImportFileCSV

    def test_missing_builtins_warn(self, caplog):
        with caplog.at_level("WARNING"):
            vsz_ctx.veusz_bridge({"AddCustom": Mock()})
        assert "not found" in caplog.text
        vsz_ctx.veusz_bridge({}, warn_missing=False)


class TestCustom:
    def test_setattr_adds_definition(self, bridged):
        (cus := vsz_ctx.Custom()).Coef1 = [1, 2]
        assert bridged["AddCustom"].call_args.args[:2] == ("definition", "Coef1")
        assert cus.Coef1 == [1, 2]

    def test_add_with_comments(self, bridged):
        cus = vsz_ctx.Custom()
        cus.add(comments=["first", "second"], a=1, b=2)
        assert (cus.a, cus.b) == (1, 2)
        payloads = [c.args[2] for c in bridged["AddCustom"].call_args_list]
        assert all(comment in payload for comment, payload in zip(("first", "second"), payloads))

    def test_add_comments_count_mismatch(self, bridged):
        with pytest.raises(ValueError, match="Number of comments"):
            vsz_ctx.Custom().add(comments=["only one"], a=1, b=2)

    def test_add_later_then_postponed(self, bridged):
        cus = vsz_ctx.Custom()
        cus.add_later(USE_bursts={"_i04"})  # accumulated, Veusz untouched
        assert cus.postponed == {"USE_bursts": {"_i04"}} and not bridged["AddCustom"].called
        cus.add_postponed()
        assert cus.postponed == {} and cus.USE_bursts == {"_i04"}
        assert bridged["AddCustom"].called

    def test_postponed_is_internal(self, bridged):
        with pytest.raises(NameError, match="add_later"):
            vsz_ctx.Custom().postponed = {}


class TestFacades:
    _LOADERS = (
        "veusz_load_hdf5",
        "veusz_load_hdf5_tcm_raw",
        "veusz_load_csv_tcm_raw",
        "veusz_load_hdf5_ctd_profile",
        "veusz_load_hdf5_ecmwf",
        "veusz_load_hdf5_cmems",
        "veusz_load_csv_ecmwf",
        "veusz_load_meteo",
        "veusz_load_csv_gmx500",
        "search_time_range_indexes",
        "pcid_from_parts",
        "NaT",
        "DumbMapping",
    )
    _VF_NAMES = (
        "str_date_unit_with_suffix",
        "dt64s2vsz",
        "vsz2dt64s",
        "wrap_dir",
        "norm_field",
        "bin_avg",
        "bool2ranges",
        "save2text",
        "ptmp",
        "colors_of_hue_range",
        "pl",
        "DictKeyIfNoVal",
        "I",
        "sl",
    )

    @pytest.mark.parametrize("name", _LOADERS)
    def test_vsz_load_exports(self, name):
        assert hasattr(vsz_load, name), f"vsz_load facade lost {name}"

    @pytest.mark.parametrize("name", _VF_NAMES)
    def test_vsz_func_exports(self, name):
        assert hasattr(vsz_func, name), f"vsz_func facade lost {name}"

    def test_bool2ranges_single_source(self):
        """Duplicate removed: vsz_load re-exported it from vsz_func.filt before the split."""
        assert not hasattr(vsz_load, "bool2ranges") or vsz_load.bool2ranges is vsz_func.bool2ranges

    def test_loader_light_import(self):
        """vsz_loader imports in a plain python env (no Veusz globals) and shares vsz_ctx.NaT."""
        assert callable(vsz_loader.exec_module_into_globals)
        assert vsz_loader.NaT is vsz_ctx.NaT  # single NaT object: `is not NaT` range checks stay valid


class TestNoBareBuiltinsInPyModules:
    """Regression guard: py modules must call Veusz builtins only via ``ctx.`` (bridge)."""

    @pytest.mark.parametrize(
        "path",
        sorted(p for d in _PY_MODULE_DIRS for p in d.glob("*.py")),
        ids=lambda p: f"{p.parent.name}/{p.name}",
    )
    def test_no_bare_builtin_calls(self, path):
        offenders = _bare_builtin_calls(path)
        assert not offenders, offenders

    def test_vsz_names_is_single_parser(self):
        """Name/dt syntax lives in vsz_names only (metadata re-exports nothing of it)."""
        from veusz_helpers.common import metadata

        assert not hasattr(metadata, "get_info_from_filename")
        assert {"get_info_from_filename", "parse_parent", "add_months", "re_dt_val"} <= set(dir(vsz_names))
