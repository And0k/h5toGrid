"""Probe identity core — parse_name / pcid / stem_to_pcid / pcid_key / normalize_probes (tcm/format.py).

Examples mirror docs/project_developer_guide/CLI.md §File name parsing and
docs/reference/io_formats.md §Config-file matching.
"""

from __future__ import annotations

import pytest

from tcm import format as fmt


class TestParseName:
    @pytest.mark.parametrize(
        ("name", "model", "number", "comment"),
        [
            pytest.param("i_01", "", "1", "", id="plain"),
            pytest.param("I_90", "", "90", "", id="case-insensitive"),
            pytest.param("INKL_P05_маг", "p", "5", "_маг", id="doc-cyrillic-comment"),
            pytest.param("INKL_P05_0_v_trube", "p", "5", "_0_v_trube", id="doc-truba-comment"),
            pytest.param("incl_b03", "b", "3", "", id="b-model"),
            pytest.param("130510_i_01.txt", "", "1", ".txt", id="date-prefix-skipped"),
            pytest.param("i_p05-маг", "p", "5", "-маг", id="dash-comment"),
        ],
    )
    def test_regular_stems(self, name, model, number, comment):
        """Step-1 stems → (model, number, comment)."""
        parts = fmt.parse_name(name)
        assert parts is not None, f"parse_name({name!r}) returned None"
        assert (parts["model"], parts["number"], parts["comment"]) == (model, number, comment)

    def test_glob_branch(self):
        """Wildcard stems take the glob branch (chars3, no comment)."""
        parts = fmt.parse_name("*i*.txt")
        assert parts is not None and parts["type"] == "i"

    def test_voln_fallback(self):
        """voln_v* → wave gauge."""
        parts = fmt.parse_name("voln_v01")
        assert parts is not None and (parts["type"], parts["number"]) == ("w", "01")

    def test_unrecognized_returns_none(self):
        assert fmt.parse_name("temperature_log") is None


class TestProbeFromName:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            pytest.param("INKL_P05_0_v_trube", ("p", 5), id="comment-ignored"),
            pytest.param("i_01", ("i", 1), id="plain-type-fallback"),
            pytest.param("I_90", ("i", 90), id="zeros-consumed"),
            pytest.param("junk", None, id="unrecognized"),
        ],
    )
    def test_identity(self, name, expected):
        assert fmt.probe_from_name(name) == expected


class TestPcidFromParts:
    @pytest.mark.parametrize(
        ("kw", "expected"),
        [
            pytest.param({"type": "i", "model": "", "number": 1}, "i01", id="plain"),
            pytest.param({"type": "i", "model": "p", "number": 2}, "i_p02", id="p-model"),
            pytest.param({"type": "", "model": "w", "number": 1}, "w01", id="wave"),
            pytest.param({"type": "i", "model": "i", "number": 3}, "i03", id="i-model-collapses"),
        ],
    )
    def test_pcid(self, kw, expected):
        assert fmt.pcid_from_parts(**kw) == expected


class TestToPcidFromName:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            pytest.param("i01", "i01", id="idempotent"),
            pytest.param("incl01", "i01", id="raw-table"),
            pytest.param("INKL_P05_маг", "i_p05", id="doc-normalize"),
            pytest.param("I_90", "i90", id="zeros-consumed-repad"),
            pytest.param(1, "i01", id="int"),
            pytest.param("01", "i01", id="digit-str"),
        ],
    )
    def test_normalize(self, name, expected):
        assert fmt.to_pcid_from_name(name) == expected


class TestNormalizeProbes:
    def test_wildcard_preserved(self):
        assert fmt.normalize_probes({"*"}) == {"*"}

    def test_prefix_normalized(self):
        assert fmt.normalize_probes({"p01"}) == {"i_p01"}

    def test_unresolvable_raises(self):
        with pytest.raises(ValueError, match="wildcard"):
            fmt.normalize_probes({"temp_log_09"})  # no i/w → parse_name None → "*"


class TestPcidKey:
    @pytest.mark.parametrize(
        ("a", "b"),
        [
            pytest.param("260624_1255@i_p05-маг", "INKL_P05_маг", id="doc-yaml-matches-source"),
            pytest.param("i_p05", "i_p5", id="zero-padding-insensitive"),
            pytest.param("i_090", "I_90", id="leading-zeros-case"),
        ],
    )
    def test_equal_identities(self, a, b):
        assert fmt.pcid_key(a) == fmt.pcid_key(b), f"{fmt.pcid_key(a)!r} != {fmt.pcid_key(b)!r}"

    def test_comment_strict(self):
        """Different comments stay distinguishable (backup copies must not match)."""
        assert fmt.pcid_key("i_90-backup251201_120000") != fmt.pcid_key("i_90")


class TestExplicitOnlyMarkers:
    @pytest.mark.parametrize(
        ("stem", "expected"),
        [
            pytest.param("@i_01-calib", True, id="calib"),
            pytest.param("@i_01-calib2024", True, id="calib-with-timestamp"),
            pytest.param("@i_01_calib_1", True, id="calib-underscore-ordinal"),
            pytest.param("@i_01 - backup", True, id="backup-plain"),
            pytest.param("@i_01 - backup260908_1502", True, id="backup-timestamp"),
            pytest.param("@i_01-original", True, id="original-plain"),
            pytest.param("@i_01 - original260625_0121", True, id="original-timestamp"),
            pytest.param("@i_01-backup-sensor", False, id="incomplete-backup-word"),
            pytest.param("@i_01-calibrated", False, id="incomplete-calib-word"),
        ],
    )
    def test_is_explicit_only_stem(self, stem, expected):
        assert fmt.is_explicit_only_stem(stem) is expected, (
            f"explicit-only marker mismatch for {stem!r}: {expected=!r}"
        )

    @pytest.mark.parametrize(
        ("stem", "expected"),
        [
            pytest.param("@i_01-calib", True, id="calib"),
            pytest.param("@i_01-calib2024", True, id="calib-with-timestamp"),
            pytest.param("@i_01-backup", False, id="backup-is-not-calib"),
            pytest.param("@i_01-original", False, id="original-is-not-calib"),
        ],
    )
    def test_is_calibration_stem(self, stem, expected):
        assert fmt.is_calibration_stem(stem) is expected, (
            f"calibration marker mismatch for {stem!r}: {expected=!r}"
        )


class TestStemToPcid:
    @pytest.mark.parametrize(
        ("stem", "expected"),
        [
            pytest.param("@i_p5-0_v_trube", "i_p5", id="at-and-comment"),
            pytest.param("260624_1255@i_p5-press", "i_p5", id="datestamp-prefix"),
            pytest.param("i_p5", "i_p5", id="bare"),
        ],
    )
    def test_strip(self, stem, expected):
        assert fmt.stem_to_pcid(stem) == expected


class TestPcidToRawName:
    @pytest.mark.parametrize(
        ("pcid", "expected"),
        [
            pytest.param("i01", "incl01", id="plain"),
            pytest.param("i_p05", "incl_p05", id="p-model"),
            pytest.param("w01", "w01", id="wave-kept"),
        ],
    )
    def test_raw_name(self, pcid, expected):
        assert fmt.pcid_to_raw_name(pcid) == expected
