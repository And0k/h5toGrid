from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from time import sleep
from typing import Any

import pandas as pd
import xarray as xr
from utils import log_init

from tcm import _constants, csv_load, format

lf = log_init.LoggingStyleAdapter(__name__)


# --------------------------------------------------------------------------- #
# DataFrame ↔ Dataset conversion
# --------------------------------------------------------------------------- #


def dataframe_to_ds(df: pd.DataFrame, chunk_time: int | None = None) -> xr.Dataset:
    """Convert a time-indexed DataFrame to an (optionally chunked) xarray Dataset."""
    if df.index.name != "time":
        df = df.rename_axis("time")
    if df.index.has_duplicates:
        n_dup = df.index.size - df.index.unique().size
        first_dup = df.index[df.index.duplicated()][0]
        raise ValueError(
            f"dataframe_to_ds: {n_dup} duplicate time index value(s). First duplicate: {first_dup}"
        )
    ds = xr.Dataset.from_dataframe(df)
    if chunk_time is not None:
        ds = ds.chunk({"time": chunk_time})
    return ds


# --------------------------------------------------------------------------- #
# CSV file resolution — shared by open_csv / open_csv_chunks
# --------------------------------------------------------------------------- #


def _resolve_csv_files_dict(
    path: str | Path | Sequence[str | Path],
    text_type: str = "i",
) -> tuple[dict, str]:
    """Build ``csv_files_dict`` and ``text_type`` from *path* argument.

    :return: ``(csv_files_dict, text_type)`` ready for :func:`csv_load.load_from_csv_gen`.
    """
    if isinstance(path, (list, tuple)):
        csv_files_dict_raw: dict = {}
        for p in path:
            p = Path(p)
            if (identity := format.probe_from_name(p.stem.lower())) is None:
                identity = (text_type, 0)
            csv_files_dict_raw.setdefault(identity, []).append(p)
        return csv_files_dict_raw, text_type

    # Directory or glob/regex pattern → delegate to search_csv_files which handles all
    if (path := Path(path)).is_dir() or any(c in path.name for c in "*?"):
        return csv_load.search_csv_files(path), text_type
    # Single file
    if (identity := format.probe_from_name(Path(path).stem.lower())) is None:
        identity = (text_type, 0)
    return {identity: [Path(path)]}, text_type


# --------------------------------------------------------------------------- #
# CSV → Dataset (single-shot)
# --------------------------------------------------------------------------- #


def open_csv(
    path: str | Path | Sequence[str | Path],
    *,
    text_type: str = "i",
    cfg_raw: Mapping[str, Any] | None = None,
    chunk_time: int | None = None,
) -> xr.Dataset:
    """Load raw inclinometer CSV file(s) into a single :class:`xarray.Dataset`.

    Wraps :func:`tcm.csv_load.load_from_csv_gen` — handles file discovery,
    raw correction, headerless parsing, and time correction.

    Parameters
    ----------
    path
        Glob pattern (e.g. ``_raw/*i*.txt``) or explicit file path(s).
    text_type
        Probe model letter (``'i'``, ``'p'``, ``'b'``, ``'d'``, ``'w'``).
    cfg_raw
        The ``load`` section of the unified config (read + time correction).
    chunk_time
        If given, chunk the ``time`` dimension into blocks of this size.

    Returns
    -------
    xr.Dataset
    """
    csv_files_dict, text_type = _resolve_csv_files_dict(path, text_type)
    cfg = _load_cfg_with_text_type(cfg_raw, text_type)

    # Collect all chunks into one DataFrame, then convert
    frames: list[pd.DataFrame] = []
    for df, (_i1_pid, _pid, _path_csv) in csv_load.load_from_csv_gen(
        csv_files_dict=csv_files_dict,
        cfg_raw=cfg,
    ):
        if df is not None and len(df):
            frames.append(df)

    if not frames:
        lf.warning("No data loaded from {:s}", str(path))
        return xr.Dataset()

    df_all = pd.concat(frames)
    if df_all.index.name == "Time":
        df_all = df_all.rename_axis("time")
    return dataframe_to_ds(df_all, chunk_time=chunk_time)


def _load_cfg_with_text_type(cfg_raw: Mapping[str, Any] | None, text_type: str) -> dict[str, Any]:
    """Copy the raw section and pin ``text_type`` to the resolved probe letter."""
    return {**(cfg_raw or {}), "text_type": text_type}


# --------------------------------------------------------------------------- #
# CSV → Dataset (chunked generator)
# --------------------------------------------------------------------------- #


def open_csv_chunks(
    path: str | Path | Sequence[str | Path],
    *,
    text_type: str = "i",
    cfg_raw: Mapping[str, Any] | None = None,
    chunk_time: int | None = None,
) -> Iterator[tuple[xr.Dataset, tuple[int, str, Path]]]:
    """Yield ``(xr.Dataset, (i1_pid, pcid, path_csv))`` per CSV chunk.

    Wraps :func:`tcm.csv_load.load_from_csv_gen` but yields one
    :class:`xr.Dataset` per chunk instead of accumulating into a single
    Dataset.  Suitable for streaming processing of large files.

    Parameters
    ----------
    path
        Glob pattern or explicit file path(s).
    text_type
        Probe model letter.
    cfg_raw
        The ``load`` section of the unified config (read + time correction).
    chunk_time
        If given, chunk each yielded Dataset's ``time`` dimension.

    Yields
    ------
    tuple[xr.Dataset, tuple[int, str, Path]]
        ``(ds, (i1_pid, pcid, path_csv))`` — one per CSV chunk.
    """
    csv_files_dict, text_type = _resolve_csv_files_dict(path, text_type)
    cfg = _load_cfg_with_text_type(cfg_raw, text_type)

    for df, meta in csv_load.load_from_csv_gen(
        csv_files_dict=csv_files_dict,
        cfg_raw=cfg,
    ):
        if df is None or not len(df):
            continue
        if df.index.name == "Time":
            df = df.rename_axis("time")
        ds = dataframe_to_ds(df, chunk_time=chunk_time)
        ds.attrs["csv_n_rows"] = int(df.attrs.get("n_rows", len(df)))
        ds.attrs["csv_n_rows_chunk"] = int(df.attrs.get("n_rows_chunk", len(df)))
        yield ds, meta


# --------------------------------------------------------------------------- #
# NC file → Dataset + coefs
# --------------------------------------------------------------------------- #


def open_nc(
    path: str | Path,
    *,
    tbl: str = "",
    chunk_time: int | None = None,
    engine: str = _constants.nc_engine,
    with_coefs: bool = True,
) -> tuple[xr.Dataset, dict[str, Any] | None]:
    """Load data and coefs from a NetCDF4 file.

    Reads data variables from the ``/{tbl}/`` group (or root if *tbl* is
    empty) and, unless *with_coefs* is false, extracts coefs from
    ``/{tbl}/coef/``.

    :param path: Path to ``.nc`` file.
    :param tbl: Table group name (e.g. ``"incl_01"``).  If empty, reads root.
    :param chunk_time: If given, chunk the ``time`` dimension.
    :param engine: netCDF backend engine.
    :param with_coefs: Read the embedded coef group; callers that already hold
        prepared coefs pass ``False`` to avoid reopening it on every page.
    :return: ``(ds, coefs_dict)`` — coefs_dict is ``None`` when skipped or absent.
    """
    from tcm._xr.coefs import load_coefs_from_nc

    if not (path := Path(path)).is_file():
        lf.warning("{} does not exist", path)
        return None, None

    chunks = {"time": chunk_time} if chunk_time else None

    # xr.open_dataset with group= reads the NC4 group as a Dataset.  Opening
    # can fail transiently (AttributeError from h5netcdf internals, OSError
    # from a still-flushing/locked file right after a write) — retry briefly,
    # then fall back to the other NC engine before giving up.
    ds = None
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            ds = xr.open_dataset(path, engine=engine, chunks=chunks, group=tbl or None)
            break
        except (AttributeError, OSError) as exc:
            last_exc = exc
            lf.debug("open_nc attempt {} for {} failed: {}", attempt + 1, path, exc)
            sleep(0.2 * (attempt + 1))
    if ds is None:
        alt_engine = "netcdf4" if engine == "h5netcdf" else "h5netcdf"
        try:
            ds = xr.open_dataset(path, engine=alt_engine, chunks=chunks, group=tbl or None)
            lf.debug("open_nc fell back to engine {} for {}", alt_engine, path)
        except (AttributeError, OSError) as alt_exc:
            raise last_exc or alt_exc

    # Ensure time is a coordinate (may be stored as a variable)
    if "time" in ds and "time" not in ds.coords:
        ds = ds.set_coords("time")

    # Extract coefs from /{tbl}/coef/ if present (skipped when the caller has them)
    coefs = load_coefs_from_nc(path, tbl) if tbl and with_coefs else None

    lf.debug(
        "Loaded NC: {} group={}, {:d} vars, {:d} time steps, coefs={}",
        path,
        tbl or "(root)",
        len(ds.data_vars),
        ds.sizes.get("time", 0),
        "yes" if coefs else "no",
    )
    return ds, coefs


# --------------------------------------------------------------------------- #
# Merge probes
# --------------------------------------------------------------------------- #


def merge_probes(ds_dict: dict[str, xr.Dataset]) -> xr.Dataset:
    """Concatenate per-probe Datasets along a new ``probe`` dimension."""
    if not ds_dict:
        raise ValueError("merge_probes requires at least one probe Dataset")
    probes = list(ds_dict.keys())
    datasets = list(ds_dict.values())
    return xr.concat(datasets, dim="probe", join="outer").assign_coords(probe=probes)
