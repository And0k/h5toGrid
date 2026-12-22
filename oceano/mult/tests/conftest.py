"""Shared pytest fixtures — synthetic inclinometer data, budget constants, and a browser.

Synthetic sources live in ``tmp_path`` only (no committed ``.nc``/``.txt``
fixtures).  The CSV recipe mirrors the real device layout — three header rows
and integer ADC counts — because a single-header ``yyyy,…`` file mis-detects
and yields ``NaT`` (see ``tcm`` testing guide, "Data policy").

The browser fixtures at the bottom are the only tests that can see what the user
sees. Everything else here proves a *model* is right; a model can be perfect while
the screen shows a placeholder, an empty rail, or a hover line that never moves.
Three of those defects survived a fully green suite precisely because of that gap.

**Installed Google Chrome, not a downloaded chromium.** ``channel="chrome"`` makes
Playwright launch the browser the user already has, so no ``playwright install``
download is needed and the profile, extensions and codecs are the real ones.

Skipped unless ``MULT_E2E=1``, because a browser boot is seconds and the daily
loop is the headless suite. When set, ``MULT_CHROME_PATH`` overrides the channel
(for a non-standard install location).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

# The workbench persists its recent directories under the user's application-data
# directory. The suite must not write there: a passing test run would otherwise fill a
# real user's history with `pytest-of-…` temp paths, and the first option is what the
# recents Select would pre-select. Redirected for the whole session, before any import.
os.environ.setdefault("MULT_STATE_DIR", tempfile.mkdtemp(prefix="mult-tests-"))
# OpenBLAS reserves a per-thread buffer pool the first time numpy is imported, and on a 16 GB
# Windows box that reservation fails outright ("Memory allocation still failed after 10 retries",
# giving up) — which killed the E2E server mid-boot and read as an application bug. It has to be
# set *before* anything imports numpy, hence module scope here rather than in the server fixture
# (which is too late for pytest's own process) and `setdefault`, so an explicit caller wins.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# Real-layout CSV header: 3 rows, single-letter date columns, ADC counts.
CSV_HEADER = (
    "Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,T,Bat",
    "Inkl P01 Firmware 2560_V1.0b",
    "Y,M,D,H,M,S,Ax,Ay,Az,Mx,My,Mz,ADC,Tempr,TemprPress,Bat",
)
ADC_AXES = ("Ax", "Ay", "Az", "Mx", "My", "Mz")
BASE_YEAR = 2000


@pytest.fixture
def tcm_csv():
    """Write a raw inclinometer CSV with *n* seconds starting at *start_s*."""

    def _write(path: Path, start_s: int = 0, n: int = 100, axes: dict[str, int] | None = None) -> Path:
        axes = axes or {}
        lines = list(CSV_HEADER)
        for i in range(n):
            s = start_s + i
            counts = ",".join(str(axes.get(ax, 0)) for ax in ADC_AXES)
            lines.append(f"{BASE_YEAR},1,1,0,{s // 60},{s % 60},{counts},0,20.12,25.00,9.42")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    return _write


@pytest.fixture
def sensor_ds() -> xr.Dataset:
    """Constant-tilt/heading raw sensor dataset (unit vectors) over 10 samples."""
    tilt, heading = np.radians(20.0), np.radians(45.0)
    ones = np.ones(10)
    time = pd.date_range("2024-01-01", periods=10, freq="s")
    return xr.Dataset(
        {
            "Ax": ("time", np.sin(tilt) * ones),
            "Ay": ("time", np.zeros(10)),
            "Az": ("time", np.cos(tilt) * ones),
            "Mx": ("time", np.cos(heading) * np.cos(tilt) * ones),
            "My": ("time", np.sin(heading) * ones),
            "Mz": ("time", -np.cos(heading) * np.sin(tilt) * ones),
        },
        coords={"time": time},
    )


@pytest.fixture
def identity_coefs() -> dict:
    """Minimal coefficients making the unit-sensor fixture compute a velocity."""
    return {
        "Ag": np.eye(3) * 0.00173,
        "Cg": np.zeros(3),
        "Ah": np.eye(3),
        "Ch": np.zeros(3),
        "kVabs": np.array([10.0, -10.0, -10.0, -3.0, 3.0]),
        "kVabs_switch_to_linear": 70.0,  # Θ_last — schema default, required by trigonometric(incl)
        "azimuth_shift_deg": 180.0,
    }


# ----------------------------------------------------------------------------------------------------------------
# Browser: the real workbench in a real browser — the only tests that can see the screen.
# ----------------------------------------------------------------------------------------------------------------

# Imported *inside* the browser fixtures, not here: `playwright` exists only in the
# `mult-e2e` environment, and importing it at module level turns the whole conftest into a
# collection error in the default `mult` environment — which is where the daily loop runs.
# A fixture that skips is the honest mechanism; a broken import is not a skip.
import socket
import subprocess
import sys
import time

#: Seconds to wait for the marimo server to answer; the first cell does real work
#: (imports + `pn.extension`), so this is generous rather than tight.
BOOT_TIMEOUT = 90


def _free_port() -> int:
    """Bind port 0, read the port the OS chose, release it. Racy in theory, fine here:
    the only other claimant is another test in the same second."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill *proc* **and its children**, then reap it.

    ``python -m mult`` spawns ``marimo run --headless`` as a *child*, so ``terminate()`` on the
    parent left a marimo server alive after every E2E session. The leak compounds: orphaned
    ``marimo run --headless`` processes pile up run after run until the box thrashes and later tests
    time out at boot — which reads as "the app is slow", not "the fixture leaked". ``taskkill /T``
    takes the whole tree on Windows; the plain terminate/kill pair covers everywhere else.
    """
    if os.name == "nt":  # noqa: SIM108 - the else branch is the documented non-Windows fallback
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


@pytest.fixture(scope="session")
def e2e_enabled() -> bool:
    """Opt-in. A browser boot is slow enough to slow the default loop."""
    return os.environ.get("MULT_E2E") == "1"


@pytest.fixture(scope="session")
def internet() -> None:
    """Opt-in for tests that genuinely need the network — see :func:`pytest_collection_modifyitems`.

    The daily loop runs offline (a research network where the HoloViz CDN is not dependable is
    the deployment target, so a test that needs it proves nothing there).  Set ``MULT_INTERNET=1``
    to run them.
    """
    if os.environ.get("MULT_INTERNET") != "1":
        pytest.skip("needs the internet — set MULT_INTERNET=1 (the daily loop runs offline)")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "internet: needs network access; opt in with MULT_INTERNET=1")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip ``internet``-marked tests unless opted in — a deselect, so the reason is reported once.

    A marker rather than a fixture argument, because the requirement is a property of the *test*,
    not of what it is handed: the same assertion is offline-safe in every other test in the file,
    and only the off-origin check cannot be.
    """
    if os.environ.get("MULT_INTERNET") == "1":
        return
    skip = pytest.mark.skip(reason="needs the internet — set MULT_INTERNET=1 (the daily loop runs offline)")
    for item in items:
        if "internet" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def playwright_api(e2e_enabled):
    """The Playwright module, or a skip. Resolved per session, not at import: see the note
    above the `socket` import — a missing browser driver must not break conftest loading."""
    if not e2e_enabled:
        pytest.skip("set MULT_E2E=1 to run the browser suite (pixi run -e mult-e2e …)")
    return pytest.importorskip("playwright.sync_api", reason="playwright lives in the `mult-e2e` env")


@pytest.fixture(scope="session")
def server(e2e_enabled, tmp_path_factory):
    """``marimo run`` on the real notebook, waited for until it answers."""
    if not e2e_enabled:
        pytest.skip("set MULT_E2E=1 to run the browser suite (pixi run -e mult-e2e …)")

    port = _free_port()
    log = tmp_path_factory.mktemp("e2e-server") / "marimo.log"
    root = Path(__file__).resolve().parents[2]  # .../oceano
    with log.open("w", encoding="utf-8") as sink:
        # Through `python -m mult`, NOT `marimo run` directly. The launcher sets the env
        # overrides (autorun on startup, inlined Panel bundle) that the real app depends on;
        # invoking marimo by hand produced a page that mounted `marimo-panel` and then rendered
        # nothing, because no cell ever ran. Testing a different entry point than the user's
        # tests a different application.
        # `OPENBLAS_NUM_THREADS=1` for the child too (also set at module scope for pytest's own
        # process): the reservation happens on first numpy import in *each* process.
        proc = subprocess.Popen(
            [sys.executable, "-m", "mult", "--port", str(port)],
            stdout=sink,
            stderr=subprocess.STDOUT,
            cwd=str(root.parent),
            env={
                **os.environ,
                "MULT_STATE_DIR": str(log.parent / "state"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "1"),
            },
        )
        base = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + BOOT_TIMEOUT
        ready = False
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    ready = True
                    break
            except OSError:
                time.sleep(0.3)
        if not ready:  # the log is the whole point of failing this way, not a bare timeout
            _kill_tree(proc)
            pytest.fail(f"marimo did not bind {base} in {BOOT_TIMEOUT}s:\n{log.read_text(errors='replace')}")
    yield base
    _kill_tree(proc)


@pytest.fixture(scope="session")
def browser(playwright_api):
    """The installed Google Chrome, launched headless over CDP.

    ``channel="chrome"`` rather than a downloaded chromium: no ``playwright install`` step, and
    the engine is the one the user actually runs — which matters when the question is "does it
    work in *my* browser". ``MULT_CHROME_PATH`` points at a non-standard install.
    """
    custom = os.environ.get("MULT_CHROME_PATH")
    with playwright_api.sync_playwright() as pw:
        try:
            yield pw.chromium.launch(
                channel=None if custom else "chrome",
                executable_path=custom or None,
                args=["--no-first-run", "--no-default-browser-check"],
            )
        except playwright_api.Error as exc:
            pytest.skip(f"no usable Google Chrome ({exc}) — set MULT_CHROME_PATH to its exe")


@pytest.fixture
def page(server, browser):
    """A page on the running workbench, **once the workbench has actually rendered**.

    The readiness wait is in the fixture, not in each test, for two reasons. Physically:
    marimo mounts an empty ``<marimo-panel>`` within a second and fills it tens of seconds
    later, so a test that starts earlier sees a valid element containing nothing. And
    epistemically: a fixture that hands out a half-built page makes every later failure
    ambiguous — was the app broken, or was the test too early?

    The readiness signal is a visible ``input``: the path field is the first thing the
    workbench composes, and its absence means the Bokeh document never mounted (the
    blank-``bk-Row`` failure), which is a genuine defect rather than a slow start.

    The wait goes through **Playwright's locator**, not ``document.querySelectorAll``: the
    workbench is inside the ``<marimo-panel>`` *shadow root*, which the CSS engine pierces and
    the raw DOM API does not. An earlier version used ``wait_for_function`` and every test
    timed out at 90 s against a workbench that was rendering correctly all along.

    Console errors fail the test on teardown: a BokehJS exception is otherwise visible only
    as a pane that stopped updating, which reads exactly like "the feature is slow".
    """
    page = browser.new_page(viewport={"width": 1500, "height": 1050})
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(server, wait_until="domcontentloaded", timeout=BOOT_TIMEOUT * 1000)
    page.locator("input").first.wait_for(state="visible", timeout=BOOT_TIMEOUT * 1000)
    yield page
    page.close()
    assert not errors, f"browser console errors: {errors[:3]}"
