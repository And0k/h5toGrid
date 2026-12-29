"""One-shot migration of a ``cfg_proc`` tree to the unified stage config model.

Rewrites ``cfg_proc/config.yaml`` and every ``cfg_proc/run/*.yaml`` through
:func:`tcm.config_migrate.migrate_mapping` using the round-trip YAML writer of
:mod:`tcm.config_yaml`: the ``# @package _global_`` header is kept, normal
``- backup`` files are produced and an unchanged file is a no-op.  Every file is
logged with its migrated/removed key counts; ``--dry-run`` never writes.

Usage::

    python oceano/tcm/scripts/migrate_configs.py <data_dir_or_cfg_proc> [--dry-run]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from utils import log_init

from tcm import config_migrate, config_yaml

lf = log_init.LoggingStyleAdapter(__name__)


def cfg_proc_root(path: Path) -> Path:
    """Resolve *path* (data dir, ``cfg_proc`` dir or any parent of one) to ``cfg_proc``."""
    path = path.resolve()
    if (nested := path / "cfg_proc").is_dir():
        return nested
    if path.name == "cfg_proc" or (path / "run").is_dir() or (path / "config.yaml").is_file():
        return path
    raise SystemExit(f"{path}: no cfg_proc directory found")


def yaml_files(cfg_proc: Path) -> list[Path]:
    """``config.yaml`` plus every run YAML (backup/original/explicit-only copies included)."""
    config = cfg_proc / "config.yaml"
    return ([config] if config.is_file() else []) + sorted((cfg_proc / "run").glob("*.yaml"))


def migrate_file(path: Path, *, dry_run: bool = False) -> bool:
    """Migrate one YAML in place and log a one-line summary.

    :returns: True when the file was written, False for dry-run or no-op.
    """
    with path.open(encoding="utf-8") as stream:
        document = config_yaml._ry(write=False).load(stream) or {}
    legacy = config_migrate.legacy_keys(document)
    new = config_migrate.migrate_mapping(document)
    removed = [key for key in legacy if key in config_migrate.REMOVED]
    summary = (
        f"migrated {sum(key in config_migrate.OLD_TO_NEW for key in legacy)} key(s), "
        f"removed {len(removed)}"
        + (f" [{', '.join(removed)}]" if removed else "")
        + f", override-only {sum(key in config_migrate.OVERRIDE_ONLY for key in legacy)}"
    )
    if dry_run:
        lf.info("{}: {} (dry-run, not written)", path.name, summary)
        return False
    written = config_yaml._write_run_yaml(path, new)
    lf.info("{}: {} ({})", path.name, summary, "written" if written else "unchanged")
    return written


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("path", type=Path, help="data directory, or its cfg_proc directory")
    parser.add_argument("--dry-run", action="store_true", help="report the migration without writing")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    cfg_proc = cfg_proc_root(args.path)
    files = yaml_files(cfg_proc)
    lf.info("{}: {} YAML file(s){}", cfg_proc, len(files), " (dry-run)" if args.dry_run else "")
    changed = sum(migrate_file(path, dry_run=args.dry_run) for path in files)
    if args.dry_run:
        lf.info("dry-run: {} file(s) inspected, nothing written", len(files))
    else:
        lf.info("done: {}/{} file(s) written", changed, len(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
