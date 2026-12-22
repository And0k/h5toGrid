"""Build the ``mult`` workbench distribution via PyInstaller.

Mirrors ``tcm/scripts/build/build_tcm_gui.py``: same version-metadata flow, same
``--build-root`` relocation (env-suffixed, so the heavy build/dist output can live off
the project drive).  The heavy lifting is in the spec; this only wires paths and runs it.
"""

import argparse
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tcm" / "scripts" / "build"))
from generate_version_info import main as generate_version_info
from generate_version_info import write_meta
from spec_common import build_layout

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # oceano/mult
SPEC_DIR = Path(__file__).resolve().parent
SPEC = SPEC_DIR / "mult_workbench.spec"

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument(
    "--build-root",
    type=Path,
    help="root for build/dist output; '<root>/mult-workbench-env=<pixi env>/' is added (default: in-repo)",
)
WORKPATH, DISTPATH = build_layout("mult-workbench", _ap.parse_args().build_root)

build_mode = os.environ.get("BUILD_MODE", "auto")
if build_mode == "manual":
    BASE_VERSION = datetime.now(tz=UTC).strftime("%Y.%m")
else:
    from generate_version_info import load_meta

    BASE_VERSION = load_meta(SPEC_DIR)["version"].split("+")[0]

print(f"BUILD_MODE: {build_mode},", f"BASE_VERSION: {BASE_VERSION}")

write_meta(
    BASE_VERSION,
    product="mult-workbench",
    description="AB SIO RAS' Instrument Workbench — instant feedback laboratory for TCM processing",
    internal_name="mult-workbench.exe",
    original_filename="mult\\src\\mult\\__main__.py",
    company_name=(
        "Atlantic Branch of Shirshov Institute of Oceanology, Russian Academy of Sciences (AB SIO RAS)"
    ),
    company_url="https://atlantic.ocean.ru/",
    legal_copyright="© Andrey Korzh <ao.korzh@gmail.com>",
    product_name="Instrument Workbench",
    project_root=PROJECT_ROOT,
    out_dir=SPEC_DIR,  # keep mult's metadata out of tcm's version_meta.json
)
generate_version_info(SPEC_DIR)

cmd = [
    sys.executable,
    "-m",
    "PyInstaller",
    "--noconfirm",
    "--workpath",
    str(WORKPATH),
    "--distpath",
    str(DISTPATH),
    str(SPEC),
]
print(f"Running: {' '.join(cmd)}")
result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
if result.returncode == 0:
    print(f"\nBuild complete: {DISTPATH / 'mult-workbench' / 'mult-workbench.exe'}")
sys.exit(result.returncode)
