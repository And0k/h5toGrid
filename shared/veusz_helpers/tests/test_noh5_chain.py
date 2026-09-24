"""noh5 chain regression — tcm's entry into veusz_helpers must never touch h5py.

Scope (import analysis of ``oceano/tcm/src``): ``tcm/metadata.py`` is the **only**
tcm/tcm_gui import from veusz_helpers (``from veusz_helpers.common.metadata import …``).
Everything heavier (``vsz_load`` → loaders with ``import h5py``) is deliberately kept
lazy in ``common/__init__.py`` — those modules are Veusz-side and are **not** adapted
to run without h5py.
"""

import subprocess
import sys

#: Fresh interpreter: block h5py at the meta-path (records attempts) + import the tcm chain.
_CHAIN = """
import sys

attempted = []


class BlockH5py:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "h5py":
            attempted.append(name)
            raise ImportError(f"h5py blocked for noh5-chain test: {name}")
        return None


sys.meta_path.insert(0, BlockH5py())

# tcm.metadata's exact import
from veusz_helpers.common.metadata import extract_devices_info, get_path_in_parents, load_file_meta

# light siblings pulled by the eager alias list
from veusz_helpers.common import metadata, vsz_ctx, vsz_func, vsz_names

assert "h5py" not in sys.modules, "h5py was imported"
assert not attempted, f"h5py import attempted: {attempted}"
assert "vsz_load" not in sys.modules, "heavy vsz_load must stay lazy for tcm's chain"
print("NOH5-CHAIN-OK")
"""

#: Heavy module access in a noh5 env fails with an h5py ImportError (not adapted by design).
_HEAVY = """
import sys

class BlockH5py:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "h5py":
            raise ImportError(f"h5py unavailable: {name}")
        return None


sys.meta_path.insert(0, BlockH5py())
try:
    from veusz_helpers.common import vsz_load
except ImportError as e:
    assert "h5py" in str(e), f"expected h5py ImportError, got: {e}"
    print("HEAVY-FAIL-OK")
else:
    raise SystemExit("vsz_load imported despite blocked h5py")
"""


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)


def test_tcm_metadata_chain_never_touches_h5py():
    r = _run(_CHAIN)
    assert "NOH5-CHAIN-OK" in r.stdout, f"stdout={r.stdout!r}\nstderr={r.stderr!r}"


def test_heavy_vsz_load_fails_cleanly_without_h5py():
    r = _run(_HEAVY)
    assert "HEAVY-FAIL-OK" in r.stdout, f"stdout={r.stdout!r}\nstderr={r.stderr!r}"
