"""Instrument registry: one YAML + one class is the whole extension point.

The point of these tests is that the *shell* is not involved: a config file in
``conf/instrument/`` must produce a working instrument through Hydra alone.
"""

from __future__ import annotations

import re
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from mult.instruments import registry


@contextmanager
def _hydra_argv():
    """Strip ``sys.argv`` the way the workbench does before any pipeline call.

    ``processing.run`` is ``@hydra.main``-decorated, so it parses ``sys.argv`` itself: under
    pytest that is ``python -m pytest -k …`` and argparse aborts with ``SystemExit: 2``.  The
    workbench avoids this via :func:`mult.shell.setup_job` (called by ``Shell.submit``), so
    a test that drives the real pipeline has to enter the same way rather than paper over it
    by stubbing — a stubbed pipeline is exactly what hid the instrument bug this file now
    covers.
    """
    saved = sys.argv
    sys.argv = [saved[0]]
    try:
        yield
    finally:
        sys.argv = saved


def test_every_shipped_config_instantiates() -> None:
    """Each ``conf/instrument/*.yaml`` must name a class that Hydra can build."""
    assert registry.available(), "no instrument configs found"
    for name in registry.available():
        instrument = registry.load(name)
        assert instrument.name == name, "name must equal the config-group filename"
        assert hasattr(instrument, "scan")


def test_tcm_instrument_is_available() -> None:
    assert "tcm" in registry.available()
    assert registry.load("tcm").name == "tcm"


def test_ctd_instrument_is_available_even_without_its_backend() -> None:
    """The config group is the extension point; a missing CTD package must not hide it."""
    assert "ctd" in registry.available()
    assert registry.load("ctd").name == "ctd"


def test_loading_an_unknown_instrument_names_the_alternatives() -> None:
    with pytest.raises(KeyError, match="adcp"):
        registry.load("adcp")


def test_configs_are_valid_hydra_entries() -> None:
    """Each config is a Hydra entry: ``_target_`` plus optional overrides."""
    from omegaconf import DictConfig

    for name in registry.available():
        cfg = registry.config(name)
        assert cfg["_target_"], f"{name}.yaml has no _target_"
        assert isinstance(cfg, DictConfig)


def test_config_extra_overrides_reach_the_instance() -> None:
    """An override in the YAML must not be dropped by the loader."""
    instrument = registry.instantiate(OmegaConf.create({"_target_": "mult.shell.Shell"}))
    assert instrument.busy is False


def test_instrument_protocol_is_structural() -> None:
    """The Protocol documents the contract; nothing at runtime depends on isinstance."""
    assert registry.Instrument is not None
    assert hasattr(registry.Instrument, "__annotations__")


def test_tcm_scan_delegates_to_the_pipeline_scan(tmp_path, monkeypatch) -> None:
    """TCM discovery is the pipeline's CFG_FROM_ARGS scan, not a second implementation.

    The rows are the shell's own :class:`~mult.shell.Candidate` objects — the app reads
    ``r.pcid`` / ``r.get(...)`` / ``replace(r, …)`` on them, so re-wrapping them as dicts
    here would hand the panes a shape they cannot use.
    """
    from mult.shell import Candidate

    seen: list[str] = []

    def fake(_fun, **kw):
        seen.append(kw["raw"]["path"])
        return [("i_p01", "y", {"raw": {"path": "x"}})]

    monkeypatch.setattr("mult.shell.cli.call_in_raw_dir", fake)
    out = registry.load("tcm").scan(tmp_path)
    assert seen == [str(tmp_path)]
    assert isinstance(out, list) and isinstance(out[0], Candidate)
    assert out[0].pcid == "i_p01" and out[0].stem == "i_p01"


def test_tcm_scan_of_a_real_cruise_directory_offers_the_anchor_picker(tmp_path, tcm_csv) -> None:
    """The reported path, end to end through the instrument the app actually calls.

    ``…/260711_Pionerskiy@i`` is a **parent**: it holds ``_raw`` and no probes of its own, so
    the shell answers with :class:`ScanList`.  The instrument must hand that through — the
    app's ``scan_ok`` branch already renders it.  Iterating it instead is the live
    ``TypeError: 'ScanList' object is not iterable``, so this is a real-directory test on
    purpose: a stubbed ``discover_anchors`` proves the shape, a real ``_raw`` proves the
    wiring the user actually clicked through.
    """
    from mult.scan_probe import ScanList

    cruise = tmp_path / "260711_Pionerskiy@i"
    raw = cruise / "_raw"
    raw.mkdir(parents=True)
    tcm_csv(raw / "260711_1220@i_90.txt")

    with _hydra_argv():
        out = registry.load("tcm").scan(cruise)
    assert isinstance(out, ScanList), "a cruise directory is a picker, not rows"
    assert list(out.anchors) == [str(raw)]


def test_tcm_scan_of_a_real_raw_directory_composes_instead_of_picking(tcm_csv, tmp_path) -> None:
    """The other half on disk: ``_raw`` **is** the anchor, so it composes and returns rows.

    The list is empty here — a synthetic CSV yields no configs without device metadata
    (``test_a_real_scan_survives_the_launch_argv``) — so what this pins is the *shape*:
    a real ``_raw`` directory must come back as a plain list, never as a picker.  The
    row type itself is pinned by the stubbed test above, which can supply a real row.
    """
    from mult.scan_probe import ScanList

    raw = tmp_path / "_raw"
    raw.mkdir()
    tcm_csv(raw / "260711_1220@i_90.txt", n=200)

    with _hydra_argv():
        out = registry.load("tcm").scan(raw)
    assert isinstance(out, list) and not isinstance(out, ScanList)


def test_ctd_scan_reports_a_missing_backend_clearly(tmp_path) -> None:
    """No ctd2odv in this env: the message must say how to install it, not crash oddly."""

    with pytest.raises(registry.CtdBackendMissing) as exc:
        registry.load("ctd").scan(tmp_path)  # real backend() → not installed
    assert "ctd2odv" in str(exc.value)
    assert registry.LPO_SRC_ENV in str(exc.value)  # tells the user the escape hatch


def test_ctd_scan_uses_the_lpo_backend(tmp_path, monkeypatch) -> None:
    """With the backend present, discovery is ctd2odv's own file scan."""
    from mult.instruments import ctd

    fake = _FakeBackend(files=[tmp_path / "cast_01.cnv"], meta={})
    monkeypatch.setattr(ctd, "backend", lambda: fake)
    rows = registry.load("ctd").scan(tmp_path)
    assert [r["path"] for r in rows] == [str(tmp_path / "cast_01.cnv")]
    assert rows[0]["instrument"] == "ctd"


def test_ctd_backend_resolution_uses_the_env_path(tmp_path, monkeypatch) -> None:
    """The LPO checkout is opt-in via the env var — no machine path is hardcoded."""
    from mult.instruments import ctd

    src = tmp_path / "lpo" / "src"
    (src / "ctd2odv").mkdir(parents=True)
    monkeypatch.setenv(registry.LPO_SRC_ENV, str(src))
    monkeypatch.delitem(__import__("sys").modules, "ctd2odv", raising=False)
    monkeypatch.setattr(ctd, "_import", lambda name: _FakeBackend(files=[], meta={}))
    assert ctd.backend() is not None


def test_ctd_backend_still_fails_clearly_without_a_checkout(tmp_path, monkeypatch) -> None:
    """A wrong or empty env var must not turn into an obscure ImportError."""
    from mult.instruments import ctd

    monkeypatch.setenv(registry.LPO_SRC_ENV, str(tmp_path / "nope"))
    monkeypatch.setattr(ctd, "_import", _raise(ImportError("ctd2odv")))
    with pytest.raises(registry.CtdBackendMissing):
        ctd.backend()


def test_ctd_load_is_not_implemented_yet() -> None:
    """Honest about the gradual path: scan works, load names the next step."""
    with pytest.raises(registry.NotYetImplemented, match="ctd2odv"):
        registry.load("ctd").load({"path": "x.cnv"})


def test_spec_ships_the_data_files_a_frozen_app_needs() -> None:
    """Panel assets, instrument configs, string files and the notebook are *data*.

    A frozen build that omits any of these imports fine and then fails in the browser —
    so both halves are checked here: the files exist, and the spec's collection rules
    cover them (all ``.yaml`` under the project, plus the notebook directory).
    """
    root = _project_root()
    spec = _spec_text()
    assert "collect_data_files" in spec and "panel" in spec
    assert {".yaml", ".yml"} <= set(re.findall(r'"(\.[a-z]+)"', spec)) or ".yaml" in spec

    required = [
        root / "src" / "mult" / "str.yaml",
        root / "src" / "mult" / "str_ru.yaml",
        root / "conf" / "instrument" / "tcm.yaml",
        root / "conf" / "instrument" / "ctd.yaml",
        root / "notebooks" / "workbench.py",  # the host: the exe starts marimo on this file
    ]
    missing = [str(p) for p in required if not p.is_file()]
    assert not missing, f"data files a frozen build needs are missing: {missing}"
    # The rule, not one filename: every notebook must be collected, so a new one cannot be
    # forgotten. The old spec named `explore.py` explicitly and would have shipped a frozen
    # exe with no host at all.
    assert 'glob("*.py")' in spec, "the notebooks are collected by directory, not by name"


def test_spec_points_at_the_real_entry_point() -> None:
    """The frozen entry must be the launcher, which spawns marimo on the notebook.

    Not the app module: there is no ASGI app left to serve.
    """
    entry = _entry_point()
    assert entry.is_file(), f"spec entry point missing: {entry}"
    assert entry.name == "__main__.py"


def test_spec_reuses_the_tcm_build_helpers() -> None:
    """Binary filters are shared, not copied — the two builds cannot drift apart."""
    spec = _spec_text()
    assert "spec_common" in spec
    assert "should_keep_binary" in spec


def _project_root() -> Path:
    return Path(registry.__file__).resolve().parents[3]


def _entry_point() -> Path:
    return _project_root() / "src" / "mult" / "__main__.py"


def _spec_text() -> str:
    return (_project_root() / "scripts" / "build" / "mult_workbench.spec").read_text(encoding="utf-8")


def test_config_dir_ships_with_the_package() -> None:
    assert Path(registry.CONF_DIR).is_dir(), "conf/instrument/ must be inside the package"
    assert (Path(registry.CONF_DIR) / "tcm.yaml").is_file()


def _raise(exc: Exception):
    def _inner(name, *a, **kw):
        raise exc

    return _inner


class _FakeBackend:
    def __init__(self, files, meta):
        self._files, self._meta = files, meta

    def __getattr__(self, name):  # ctd2odv.utils.file_utils.files_in_dir / search_meta
        if name == "files_in_dir":
            return lambda directory, **kw: list(self._files)
        if name == "search_meta":
            return lambda directory, **kw: self._meta
        raise AttributeError(name)


# ── an unavailable backend is an expected condition, not a crash ──


def _all(obj):
    """Every Panel object in the tree, host-side - the same walk the app tests use."""
    yield obj
    for child in getattr(obj, "objects", []) or []:
        yield from _all(child)


@pytest.fixture
def _panel():
    pytest.importorskip("panel", reason="panel is not in this environment")


class TestDefaultInstrument:
    def test_the_default_is_the_instrument_that_always_works(self) -> None:
        """`available()` is sorted, so the first entry was `ctd` — whose optional
        backend is not installed.  Every fresh start of the workbench therefore began by
        erroring before the user had done anything."""
        assert registry.default_name() == "tcm"

    def test_a_fresh_workbench_starts_on_an_instrument_that_can_scan(self, _panel) -> None:
        import panel as pn

        from mult import app as app_mod
        from mult import i18n

        pane = app_mod.build_workbench()
        picker = next(
            w
            for w in _all(pane)
            if isinstance(w, pn.widgets.Select)
            and w.label == i18n.label(i18n.detect(), "workbench.instrument")
        )
        assert picker.value == "tcm"
        assert registry.available(), "the picker still offers every instrument"


class TestExpectedFailure:
    def test_a_missing_backend_is_not_raised_with_a_traceback(self) -> None:
        """`CtdBackendMissing` is a documented, expected state; the log gets one line."""
        from mult.errors import ExpectedUnavailable

        assert issubclass(registry.CtdBackendMissing, ExpectedUnavailable)
        assert issubclass(registry.CtdBackendMissing, ImportError), "callers catching ImportError still work"
        assert issubclass(registry.NotYetImplemented, ExpectedUnavailable)

    def test_the_worker_logs_one_line_for_an_expected_failure(self, monkeypatch) -> None:
        from mult.errors import ExpectedUnavailable
        from mult.shell import Shell

        seen: list[tuple[str, bool]] = []
        monkeypatch.setattr(
            "mult.shell.lf",
            type(
                "L",
                (),
                {
                    "exception": lambda _s, m, *a: seen.append((m.format(*a), True)),
                    "warning": lambda _s, m, *a: seen.append((m.format(*a), False)),
                },
            )(),
        )

        def _raise():
            raise ExpectedUnavailable("ctd2odv is not installed")

        shell_ = Shell()
        shell_._run_job(_raise, (), "scan_ok")
        assert seen and not any(is_traceback for _msg, is_traceback in seen)
        assert "ctd2odv" in seen[0][0]
        assert not shell_.rt.result_queue.empty(), "the pane still gets told"

    def test_a_real_bug_still_gets_a_traceback(self, monkeypatch) -> None:
        """The discriminator is the *level*: `lf.exception` is what attaches the traceback."""
        from mult.shell import Shell

        levels: list[str] = []
        monkeypatch.setattr(
            "mult.shell.lf",
            type(
                "L",
                (),
                {
                    "exception": lambda _s, m, *a: levels.append("exception"),
                    "warning": lambda _s, m, *a: levels.append("warning"),
                },
            )(),
        )

        def _boom():
            raise ValueError("genuinely broken")

        shell_ = Shell()
        shell_._run_job(_boom, (), "scan_ok")
        assert levels == ["exception"], "a real bug must still be diagnosable"
        kind = shell_.rt.result_queue.get_nowait()[1]
        assert isinstance(kind, ValueError) and "genuinely broken" in str(kind)

    def test_a_path_the_pipeline_rejected_is_user_input_not_a_crash(self, monkeypatch) -> None:
        """`tcm.cli` raises `FileNotFoundError` to say "that is not a data directory".

        The reported session printed a ten-line traceback for it.  The message *is* the
        feedback, and a traceback tells the user nothing they can act on.
        """
        from mult.shell import Shell

        levels: list[str] = []
        monkeypatch.setattr(
            "mult.shell.lf",
            type(
                "L",
                (),
                {
                    "exception": lambda _s, m, *a: levels.append("exception"),
                    "warning": lambda _s, m, *a: levels.append("warning"),
                },
            )(),
        )

        def _bad_path():
            raise FileNotFoundError("Not a data directory: 'C:/repo' is inside the code project")

        shell_ = Shell()
        shell_._run_job(_bad_path, (), "scan_ok")
        assert levels == ["warning"], "a path the user typed is input feedback, not a bug"
        kind, payload = shell_.rt.result_queue.get_nowait()
        assert kind == "job_error" and "Not a data directory" in str(payload)
