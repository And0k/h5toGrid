"""The lab session — request construction, generation staleness, coalescing.

``request()`` is checked against the *field contract* of ``PreviewRequest`` and
against the real coefficient resolver's call signature, so a schema change in
``tcm`` surfaces here rather than as a wrong plot.
"""

from __future__ import annotations

import threading
from typing import ClassVar

import pytest

from mult import lab
from mult.preview import PreviewRequest
from mult.shell import Candidate
from mult.shell import Shell as _Shell

WINDOW = ("2000-01-01T00:00:10", "2000-01-01T00:00:29")


def _candidate(cfg: dict) -> Candidate:
    return Candidate(stem="i_p01", yaml_path="cfg_proc/run/i_p01.yaml", cfg=cfg)


def _cfg(**over) -> dict:
    """A minimal composed config: a load path/type and a processing threshold, no outputs."""
    base = {
        "raw": {"path": "D:/data/_raw/i_p01.txt", "text_type": "p"},
        "processing": {"nan_out": {"max": {"g_minus_1": 0.9}}},
    }
    for key, value in over.items():
        base[key] = value
    return base


@pytest.fixture(autouse=True)
def _stub_coefs(monkeypatch, identity_coefs):
    """Record what the resolver was handed; real coefficient files are not a unit input.

    Returns the ``identity_coefs`` fixture, so a worker thread that actually calls
    ``preview`` can compute a velocity — the pump tests drive the real path.
    """
    seen: list[tuple] = []

    def _resolve(prepare, pcid):
        seen.append((prepare, pcid))
        return dict(identity_coefs)

    monkeypatch.setattr("tcm.incl_calc.coefs.get_coefs_from_cfg", _resolve)
    return seen


class TestRequest:
    def test_maps_the_row_onto_every_request_field(self):
        req = lab.request(_candidate(_cfg()), _cfg(), WINDOW)
        assert req.path.name == "i_p01.txt"
        assert req.pcid == "i_p01"
        assert req.window == WINDOW
        assert req.text_type == "p"
        assert req.cfg_processing == {"nan_out": {"max": {"g_minus_1": 0.9}}}

    def test_coefficients_come_from_the_pipeline_resolver(self, _stub_coefs):
        """The lab must not resolve gains its own way — same input, same answer."""
        prepare = {"Ag": [[1.0, 0.0, 0.0]]}
        cfg = _cfg(coefficients=prepare)
        lab.request(_candidate(cfg), cfg, WINDOW)
        assert _stub_coefs == [(prepare, "i_p01")]

    def test_processed_probe_is_served_from_its_own_netcdf(self):
        """``raw.save.raw_db_path`` is the pipeline's fast path, not a second read."""
        cfg = _cfg(raw={"path": "D:/data/_raw/i_p01.txt", "save": {"raw_db_path": "D:/data/i_p01.raw.nc"}})
        req = lab.request(_candidate(cfg), cfg, WINDOW)
        assert req.raw_nc is not None and req.raw_nc.name == "i_p01.raw.nc"

    def test_unprocessed_probe_reads_the_raw_file(self):
        assert lab.request(_candidate(_cfg()), _cfg(), WINDOW).raw_nc is None

    def test_text_source_may_be_served_from_the_raw_netcdf(self):
        """``raw.save.raw_db_path`` is the pipeline's fast path for a *text* source."""
        cfg = _cfg(raw={"path": "D:/data/_raw/i_p01.txt", "save": {"raw_db_path": "D:/data/i_p01.raw.nc"}})
        assert lab.request(_candidate(cfg), cfg, WINDOW).raw_nc is not None

    def test_binary_source_is_the_data_and_never_the_out_fast_path(self):
        """``raw.path`` already being a ``.nc``/``.h5`` means the source *is* the data.

        ``tcm.processing`` skips the fast path for binary sources
        (``src_path.suffix not in _EXT_BINARY``); mirroring that is what keeps a
        preview and a Run reading the same file.  Without the guard the lab would
        serve ``raw.save.raw_db_path`` while Run reads the ``.nc`` the user
        pointed at.
        """
        cfg = _cfg(
            raw={"path": "D:/data/i_p01.nc", "save": {"raw_db_path": "D:/data/i_p01.raw.nc"}},
        )
        assert lab.request(_candidate(cfg), cfg, WINDOW).raw_nc is None

    @pytest.mark.parametrize("suffix", [".nc", ".h5", ".hdf5", ".mat"])
    def test_every_binary_extension_the_pipeline_treats_as_binary(self, suffix):
        """The set is ``tcm.processing``'s, not a local guess — a new one must follow."""
        cfg = _cfg(
            raw={"path": f"D:/data/i_p01{suffix}", "save": {"raw_db_path": "D:/data/i_p01.raw.nc"}},
        )
        assert lab.request(_candidate(cfg), cfg, WINDOW).raw_nc is None

    def test_corrections_are_forwarded_whole(self):
        """``coefficients.corrections`` reaches ``prepare_coefs``; the lab never edits it."""
        corrections = {"zeroing": {"g0xyz": [1.0, 2.0, 3.0]}}
        cfg = _cfg(coefficients={"corrections": corrections})
        assert lab.request(_candidate(cfg), cfg, WINDOW).corrections == corrections


class TestGeneration:
    def test_bump_is_monotonic(self):
        s = lab.LabSession()
        assert [s.bump() for _ in range(3)] == [1, 2, 3]

    def test_is_current_tracks_the_newest_generation(self):
        s = lab.LabSession()
        gen = s.bump()
        assert s.is_current(gen)
        s.bump()
        assert not s.is_current(gen)


class TestAdopt:
    def test_current_result_is_stored(self):
        s, res = lab.LabSession(), object()
        assert s.adopt(s.generation, res) is True
        assert s.result is res

    def test_stale_result_is_refused_and_the_kept_one_survives(self):
        """A slow wide window must not overwrite the narrow one the user now sees."""
        s = lab.LabSession()
        gen, kept, late = s.generation, object(), object()
        s.adopt(gen, kept)
        s.bump()
        assert s.adopt(gen, late) is False
        assert s.result is kept

    def test_adopt_carries_the_result_coefficients(self):
        s = lab.LabSession()

        class R:
            coefs: ClassVar[dict] = {"Ag": 1}

        s.adopt(s.generation, R())
        assert s.coefs == {"Ag": 1}

    def test_result_without_coefficients_keeps_the_current_ones(self):
        s = lab.LabSession(coefs={"Ag": 7})
        s.adopt(s.generation, object())  # no .coefs attribute at all
        assert s.coefs == {"Ag": 7}


class TestCoalescing:
    def test_want_keeps_only_the_newest_request(self):
        """Single-slot worker: a drag must not build a backlog of stale windows."""
        s = lab.LabSession()
        first, second = object(), object()
        s.want(first)
        s.want(second)
        assert s.take() is second

    def test_take_empties_the_slot(self):
        s = lab.LabSession()
        s.want(object())
        s.take()
        assert s.take() is None

    def test_take_on_a_fresh_session_is_none(self):
        assert lab.LabSession().take() is None


class TestClear:
    def test_clear_drops_the_window_and_the_result(self):
        s = lab.LabSession(ds_raw="ds", result="r", stem="i_p01")
        s.clear()
        assert s.ds_raw is None and s.result is None and s.stem == ""

    def test_clear_invalidates_an_in_flight_preview(self):
        """A scan must not let the previous probe's window land in the new one."""
        s = lab.LabSession()
        gen = s.generation
        s.clear()
        assert not s.is_current(gen)

    def test_clear_resets_the_regions(self):
        s = lab.LabSession()
        s.regions.set("main", [(0.0, 1000.0)])
        s.clear()
        assert s.regions.get("main") == []

    def test_clear_clears_a_pending_request(self):
        s = lab.LabSession()
        s.want(object())
        s.clear()
        assert s.take() is None


class TestPump:
    """pump → worker → tagged queue → adopt, driven against a real raw file."""

    def _req(self, tmp_path, tcm_csv):
        """A PreviewRequest over a real CSV, so the worker actually computes."""
        src = tcm_csv(tmp_path / "@i_p1.TXT", n=60, axes={"Ax": 100, "My": 200})
        cfg = _cfg(raw={"path": str(src), "text_type": "p"})
        return lab.request(_candidate(cfg), cfg, WINDOW)

    def test_pump_runs_it_and_the_result_arrives_tagged_and_adoptable(self, tmp_path, tcm_csv):
        sh, s = _Shell(), lab.LabSession()
        s.want(self._req(tmp_path, tcm_csv))
        assert lab.pump(sh, s) is True
        sh.await_idle(10)
        kind, (gen, res) = sh.result_queue.get_nowait()
        assert kind == lab.PREVIEW_TAG
        assert s.adopt(gen, res) is True
        assert s.result is res

    def test_pump_with_nothing_pending_does_not_start_the_worker(self):
        sh, s = _Shell(), lab.LabSession()
        assert lab.pump(sh, s) is False
        assert sh.busy is False

    def test_a_busy_worker_leaves_the_request_pending(self):
        """``take()`` empties the slot, so a refused submit must put it back.

        Dropping it here is the silent failure mode: the pane just stops updating
        and nothing says why.
        """
        sh, s = _Shell(), lab.LabSession()
        gate = threading.Event()
        s.want("FIRST")
        sh.submit(lambda: gate.wait(5) and "done")  # occupy the single worker
        try:
            assert lab.pump(sh, s) is False
            assert s.take() == "FIRST", "the request must survive a refused submit"
        finally:
            gate.set()
            sh.await_idle(5)

    def test_want_preview_bumps_the_generation_and_yields_a_result(self, tmp_path, tcm_csv):
        """The edit path end to end: invalidate, queue, run, adopt."""
        sh, s = _Shell(), lab.LabSession()
        src = tcm_csv(tmp_path / "@i_p1.TXT", n=60, axes={"Ax": 100, "My": 200})
        cfg = _cfg(raw={"path": str(src), "text_type": "p"})
        before = s.generation
        lab.want_preview(sh, s, _candidate(cfg), cfg, WINDOW)
        assert s.generation > before
        sh.await_idle(10)
        _kind, (gen, res) = sh.result_queue.get_nowait()
        assert s.adopt(gen, res) is True
        assert res.ds_raw is not None, "the adopted result carries the window"

    def test_a_newer_edit_supersedes_a_pending_request_while_the_worker_is_busy(self, tmp_path, tcm_csv):
        """Newest wins even on a refused submit — the point of the single slot.

        The older pending request is replaced, not queued behind and not revived.
        """
        sh, s = _Shell(), lab.LabSession()
        gate = threading.Event()
        s.want("OLDER")
        sh.submit(lambda: gate.wait(5) and "done")
        try:
            src = tcm_csv(tmp_path / "@i_p1.TXT", n=60)
            cfg = _cfg(raw={"path": str(src), "text_type": "p"})
            assert lab.want_preview(sh, s, _candidate(cfg), cfg, WINDOW) is False  # refused
            assert isinstance(s.take(), PreviewRequest), "the newer request replaced the older"
        finally:
            gate.set()
            sh.await_idle(5)


class TestCompute:
    def test_generation_is_read_before_the_compute(self, monkeypatch):
        """A state change *during* compute must make the result stale.

        Reading the generation after ``preview`` returns would hand back the new
        number and the slow result would paint as current — the exact race the
        tagging exists to prevent.
        """
        s = lab.LabSession()

        def _slow(_req):  # the user narrows the window while this is running
            s.bump()
            return "RESULT"

        monkeypatch.setattr("mult.preview.preview", _slow)
        gen, _res = lab.compute(s, object())
        assert not s.is_current(gen)
        assert s.adopt(gen, _res) is False

    def test_compute_returns_what_preview_returned(self, monkeypatch):
        s = lab.LabSession()
        monkeypatch.setattr("mult.preview.preview", lambda req: "RESULT")
        assert lab.compute(s, object()) == (s.generation, "RESULT")
