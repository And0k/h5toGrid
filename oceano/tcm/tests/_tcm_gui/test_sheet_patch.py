"""Headless regression for :mod:`tcm_gui.sheet.patch` — dataclass-typed generic patch.

No Tk: ``build_patch`` takes ``meta`` + ``cell_str`` directly, so int-strictness
(``processing.binning.dt_bins`` stays ``int``), corrections write-back
(``coefficients.corrections.*``) and skip-registry
(``raw.path``/coefficient leaves/containers) pin here without a Sheet.
Tk-backed round-trips stay in ``test_full_mode.py``.
"""

from __future__ import annotations

from tcm import config
from tcm_gui.sheet import patch as sp

_CORRECTIONS = "coefficients.corrections"
_CELLS = {
    "dt": ["0", "600"],
    "dt_bad": ["600.0"],
    "g0": ["1.5", "2.5", "3.5"],
    "az": ["5"],
    "trz": ["2026-01-01T00:00:00", "2026-01-02T00:00:00"],
    "tp": ["custom_out"],
    "bl": ["false"],
}
_META = {
    "dt": {"path": "processing.binning.dt_bins", "max_col": 6},
    "dt_bad": {"path": "processing.binning.dt_bins", "max_col": 1},
    "g0": {"path": f"{_CORRECTIONS}.zeroing.g0xyz", "max_col": 3},
    "az": {"path": f"{_CORRECTIONS}.azimuth.azimuth_add", "max_col": 1},
    "trz": {"path": f"{_CORRECTIONS}.zeroing.time_ranges", "max_col": 6, "is_string": True},
    "tp": {"path": "write.tsv.text_path", "max_col": 1, "is_string": True},
    "bl": {"path": "write.tsv.b_overwrite_text", "max_col": 1},
    "skip_coefs": {"path": "coefficients.Ag[0]", "max_col": 3},
    "skip_path": {"path": "raw.path", "max_col": 1},
    "skip_cont": {"path": "processing.nan_out", "max_col": 0},
}


def _rd(iid, j):
    row = _CELLS.get(iid, [])
    return row[j] if j < len(row) else ""


class TestSheetPatch:
    def test_int_list_stays_int(self):
        """``processing.binning.dt_bins: list[int]`` edits round-trip as ``int``, never ``float``."""
        patch = sp.build_patch({"dt": _META["dt"]}, _rd, 6, config.Config, ("processing",))
        assert patch["processing"]["binning"]["dt_bins"] == [0, 600], patch
        assert all(type(x) is int for x in patch["processing"]["binning"]["dt_bins"]), patch

    def test_strict_int_rejects_float_spelling(self):
        """``"600.0"`` for an int field drops the row (no silent ``600.0`` in YAML)."""
        assert sp.build_patch({"dt_bad": _META["dt_bad"]}, _rd, 6, config.Config) == {}

    def test_calib_generic(self):
        """Corrections vectors/scalar/date-lists go through the generic reader."""
        patch = sp.build_patch(
            {"g0": _META["g0"], "az": _META["az"], "trz": _META["trz"]}, _rd, 6, config.Config
        )
        assert patch == {
            "coefficients": {
                "corrections": {
                    "zeroing": {
                        "g0xyz": [1.5, 2.5, 3.5],
                        "time_ranges": ["2026-01-01T00:00:00", "2026-01-02T00:00:00"],
                    },
                    "azimuth": {"azimuth_add": 5.0},
                }
            }
        }, patch

    def test_bool_scalar(self):
        patch = sp.build_patch({"bl": _META["bl"]}, _rd, 6, config.Config)
        assert patch == {"write": {"tsv": {"b_overwrite_text": False}}}, patch

    def test_skips_dedicated_and_containers(self):
        """``load.read.path``/coefficient leaves/dict containers never enter the generic patch."""
        patch = sp.build_patch(
            {
                "skip_coefs": _META["skip_coefs"],
                "skip_path": _META["skip_path"],
                "skip_cont": _META["skip_cont"],
            },
            _rd,
            6,
            config.Config,
            None,
            None,
        )
        assert patch == {}, patch

    def test_legacy_sections_filter_kept(self):
        """Default ``get_edited_full()`` sections still exclude ``raw.*`` for old callers."""
        patch = sp.build_patch(_META, _rd, 6, config.Config, ("write", "processing", "control"))
        assert "raw" not in patch, patch
        assert "coefficients" not in patch, patch
        assert patch["processing"]["binning"]["dt_bins"] == [0, 600], patch

    def test_parse_int_strict(self):
        assert sp.parse_int_strict("600") == 600
        assert sp.parse_int_strict(" -3 ") == -3
        assert sp.parse_int_strict("600.0") is None
        assert sp.parse_int_strict("1e3") is None
        assert sp.parse_int_strict("") is None

    def test_at_default_omitted(self):
        """Rows matching dataclass defaults stay out (minimal-override contract)."""
        dflt_cells = {"tp": ["text_output"]}
        rd = lambda iid, j: dflt_cells.get(iid, [""])[j] if j < len(dflt_cells.get(iid, [])) else ""
        assert sp.build_patch({"tp": _META["tp"]}, rd, 6, config.Config) == {}


class TestGeneratedPathDefaults:
    """Dynamic ``default_for`` callback — generated out NC paths (no schema literal).

    Mirrors :meth:`ConfigSheet._default_for_path`: a needed path resolves to its
    generated default; a cleared cell must persist as explicit ``None`` (disable),
    while a filled cell equal to that default stays out of the patch.
    """

    _GEN = "B:/data/gen.proc.nc"

    def _patch(self, cells, loaded, dflt=_GEN):
        rd = lambda iid, j: cells[j] if j < len(cells) else ""
        meta = {"db": {"path": "write.nc.db_path", "max_col": 1, "is_string": True}}
        return sp.build_patch(
            meta,
            rd,
            1,
            config.Config,
            loaded_cfg=loaded,
            default_for=lambda _base: dflt,
        )

    def test_cleared_needed_path_writes_none(self):
        """Clearing a filled, still-needed path persists as ``None`` — not ``RESET``."""
        patch = self._patch([], {"write": {"nc": {"db_path": self._GEN}}})
        assert patch == {"write": {"nc": {"db_path": None}}}, f"cleared path must disable: {patch!r}"

    def test_filled_generated_path_at_default_omitted(self):
        """Cell equal to the generated default stays out — run YAMLs carry overrides only."""
        patch = self._patch([self._GEN], {"write": {"nc": {"db_path": self._GEN}}})
        assert patch == {}, f"at-default generated path must not be written: {patch!r}"

    def test_already_disabled_path_writes_nothing(self):
        """Loaded ``None`` + empty cell → nothing to persist (no redundant null)."""
        patch = self._patch([], {"write": {"nc": {"db_path": None}}})
        assert patch == {}, f"already-disabled path must not re-write: {patch!r}"

    def test_cleared_unneeded_path_resets_stale_override(self):
        """No generated default (file not needed) → a stale loaded override is dropped."""
        patch = self._patch([], {"write": {"nc": {"db_path": self._GEN}}}, dflt=sp.NO_DEFAULT)
        assert patch == {"write": {"nc": {"db_path": sp.RESET}}}, f"unneeded stale path must reset: {patch!r}"


class TestDateRows:
    """``check: "sorted"`` rows validate format + write canonical ISO-T (``iso_secs``)."""

    def test_canonical_iso_t_written(self):
        """Space / dd.mm.yyyy spellings normalize to ISO-T; empty mid-row stays an open bound."""
        cells = {
            "tr": ["2026-01-02 03:04:05", "02.01.2026"],
            "tr2": ["2026-01-01T00:00:00", "", "2026-01-03T00:00:00"],
        }
        meta = {
            "tr": {"path": "raw.time_ranges", "max_col": 6, "check": "sorted"},
            "tr2": {"path": f"{_CORRECTIONS}.azimuth.time_ranges", "max_col": 6, "check": "sorted"},
        }
        rd = lambda iid, j: cells.get(iid, [""])[j] if j < len(cells.get(iid, [])) else ""
        patch = sp.build_patch(meta, rd, 6, config.Config)
        assert patch == {
            "raw": {"time_ranges": ["2026-01-02T03:04:05", "2026-01-02T00:00:00"]},
            "coefficients": {
                "corrections": {
                    "azimuth": {"time_ranges": ["2026-01-01T00:00:00", "", "2026-01-03T00:00:00"]}
                }
            },
        }, patch

    def test_unparseable_row_skipped(self):
        """A row holding an unparseable cell is dropped — the stored YAML value survives."""
        meta = {"tr": {"path": "raw.time_ranges", "max_col": 6, "check": "sorted"}}
        rd = lambda iid, j: ["2026-01-02T00:00:00", "oops"][j] if j < 2 else ""
        assert sp.build_patch(meta, rd, 6, config.Config) == {}
