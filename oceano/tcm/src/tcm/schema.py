"""Schema — typed Hydra/OmegaConf config (``input``/``out``/``filter``/``program``/``proc``).

Full field tables: ``docs/reference/config_reference.md`` (``input``/``out``/``filter``/``program``,
``input.coefs``/``input.calib``/``metadata``); behavior: ``docs/reference/config_tuning.md``;
internals: ``docs/project_developer_guide/CLI.md``.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf

from tcm import _constants


class Return(StrEnum):
    """Phase-stop values for ``program.return_`` — see ``config_tuning.md#phase-stopping``."""

    CFG_FROM_ARGS = "<cfg_from_args>"  # config composition only (no I/O)
    # GEN_NAMES_AND_LOG = "<gen_names_and_log>"  # never matched in pipeline
    SAVED_COEFS = "<saved_coefs>"  # coef persistence (YAML+NC), stop
    SAVED_RAW = "<saved_raw>"  # coefs + raw NC save, stop
    SAVED_NOAVG = "<saved_noavg>"  # no-avg processed output, stop
    SAVED_ALL = "<saved_all>"  # all binned NC writes, stop
    PLOT = "<plot>"  # load + coefs + plot_bundle only, no writes
    END = "<end>"  # full pipeline (default)


class OverwriteDb(StrEnum):
    """NC overwrite strategies for ``out.overwrite_db``."""

    NONE = ""  # append-only (schema default is ``None``)
    SPLICE = "splice"
    TRIM = "trim"
    EXPORT = "export"


class Verbose(StrEnum):
    """Console log verbosity levels for ``program.verbose``."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class UseH5(StrEnum):
    """Binary-I/O policy for ``program.use_h5``.

    Field table: ``config_reference.md#program--runtime-flags``;
    resolution/behaviour: :class:`tcm.policy.IOPolicy`.
    """

    AUTO = "auto"
    OFF = "off"
    PREFER = "prefer"
    REQUIRE = "require"


class RunOverlay(StrEnum):
    """Persisted-output plot source mode (``program.plot.run_overlay``)."""

    OFF = "off"
    AUTO = "auto"
    ON = "on"


# ---------------------------------------------------------------------------
# Structured configs
# ---------------------------------------------------------------------------


@dataclass
class ConfigInCoefs_InclProc:
    """``input.coefs`` — full table: ``config_reference.md#inputcoefs--calibration-coefficients``."""

    path: Path | None = (
        Path(__file__).with_name("cfg")
        / "coef"
        / ("calibration.h5" if _constants.H5_AVAILABLE else "yaml_export")
    )
    Ag: list[list[float]] | None = field(
        default_factory=lambda: [[0.00173, 0, 0], [0, 0.00173, 0], [0, 0, 0.00173]],
    )
    Cg: Annotated[list[float], 3] | None = field(default_factory=lambda: [10, 10, 10])
    Ah: list[list[float]] | None = field(
        default_factory=lambda: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    )
    Ch: Annotated[list[float], 3] | None = field(default_factory=lambda: [10, 10, 10])
    Rz: list[list[float]] | None = field(
        default_factory=lambda: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    )
    azimuth_shift_deg: float | None = 180
    kVabs: list[float] | None = field(default_factory=lambda: [10, -10, -10, -3, 3])
    # Θ_last°: linear-tangent start; legacy kVabs[5] migrates here on load:
    kVabs_switch_to_linear: float | None = 70.0
    P_t: Annotated[list[list[float]], (3, 3)] | None = None  # override only (file-provided); see docs table
    # UNUSED — legacy scalar triple superseded by P_t:
    P: list[float] | None = field(default_factory=lambda: [0, 1])
    PBattery: list[float] | None = field(default_factory=lambda: [0, 1])  # UNUSED — legacy, see P
    PTemp: list[float] | None = field(default_factory=lambda: [0, 1])  # UNUSED — legacy, see P
    dates: dict[str, str] | None = field(
        default_factory=lambda: OmegaConf.create({}, flags={"struct": False})
    )  # struct=False to allow dynamic keys
    date: str | None = None
    calc_version: str = "trigonometric(incl)"


@dataclass
class ConfigInCalib_InclProc:
    """``input.calib`` — see ``config_reference.md#inputcalib--process-stage-calibration-correction``."""

    g0xyz: Annotated[list[float], 3] | None = None
    time_ranges_zeroing: list[str] | None = field(default_factory=list)
    time_ranges_azimuth: list[str] | None = field(default_factory=list)
    coordinates: Annotated[list[float], 2] | None = None
    azimuth_add: float = 0


@dataclass
class ConfigIn_InclProc:
    """``input`` — see ``config_reference.md#input--data-source--its-initial-processing-parameters``."""

    # ── source identification ──
    path: str | None = None
    tables: list[str] = field(default_factory=lambda: ["incl*"])
    ids: list[str] | None = None
    # prefix: str | None = "I*[_0]"  # legacy CSV discovery filter
    text_type: str | None = None
    text_line_regex: str | None = None

    # ── data windowing (load-stage DROP) ──
    time_ranges: list[str | None] | None = None  # source of truth for time window
    min: dict[str, float] | None = field(default_factory=dict)  # raw-column DROP lower bound
    max: dict[str, float] | None = field(default_factory=dict)  # raw-column DROP upper bound

    # ── sugar (NOT structured — merged at compose, accepted via +) ──
    # min_date, max_date → merged into time_ranges by update_cfg_time_ranges
    # M in min/max dicts → expanded to Mx/My/Mz by cli.sugar_expand_m

    # ── time correction ──
    dt_from_utc: int | None = 0  # timezone offset in seconds
    date_to_from: list[Any] | None = None  # sugar → dt_from_utc
    corr_time_mode: bool | str | None = (
        True  # moved from filter: True/'increase'=snap; 'delete_inversions'=cleanup, keep stamps; None/False=mask-only (no snap); 'interpolate_dup_time'=display: keep every row, spread equal stamps
    )
    corr_time_outlier_threshold_s: float | None = 0.6  # moved from filter; _s = seconds convention
    dt_interp_between: float | None = 1.5  # gap threshold for interpolation between bursts
    fs: float | None = None  # locked sampling frequency (Hz); overrides the estimate when set
    fs_rounding: float | None = 2  # allowed freq precision: >1 decimals, 0<x≤1 Hz step, 0/None exact
    dt_hole_warning: int | None = 600  # warn if max data gap > this seconds; None=skip

    # ── process-stage coefs ──
    coefs: ConfigInCoefs_InclProc | None = field(default_factory=ConfigInCoefs_InclProc)

    # ── process-stage calibration correction ──
    calib: ConfigInCalib_InclProc | None = field(default_factory=ConfigInCalib_InclProc)


@dataclass
class ConfigFilter_InclProc:
    """``filter`` — see ``config_reference.md#filter--process-stage-quality-thresholds``."""

    min: dict[str, float] | None = field(default_factory=dict)
    max: dict[str, float] | None = field(
        default_factory=lambda: {"g_minus_1": 1, "h_minus_1": 8},
    )
    bad_p_at_bursts_starts_period: str = ""


@dataclass
class VszTargets:
    """Veusz entry-point opt-ins — one bool per target; all ``False`` = disabled."""

    raw: bool = False
    proc: bool = False
    diagnostics: bool = False


@dataclass
class ConfigOut_InclProc:
    """``out`` — see ``config_reference.md#out--output-configuration``; tuning: ``config_tuning.md``."""

    # ── HDF5/NC output paths ──
    db_path: Path | None = None
    avg_db_path: Path | None = None
    not_joined_db_path: Path | None = None
    raw_db_path: Path | None = None
    table: str = ""  # overrides the pcid used when generating per-probe configs
    overwrite_db: Annotated[str, OverwriteDb] | None = None  # modes: config_tuning.md#overwrite_db-behavior

    # ── binning ──
    dt_bins: list[int] | None = field(default_factory=lambda: [0, 2, 600, 3600, 7200])
    dt_bins_min_save_text: int | None = 1

    # ── Veusz entry-points (stub *.vsz names auto-generation) ──
    vsz_targets: VszTargets = field(default_factory=VszTargets)  # bool group; all False=disabled

    # ── text output ──
    split_period: str = ""
    text_path: Path | None = Path("text_output")
    text_date_format: str = "%Y-%m-%d %H:%M:%S.%f"
    text_columns: list[str] = field(default_factory=list)
    b_split_by_time_ranges: bool = False  # UNUSED in xr-native (never read)
    b_all_to_one_col: bool = False  # UNUSED in xr-native (never read)
    b_del_temp_db: bool = False  # UNUSED in xr-native (legacy h5 temp-store removal)
    b_overwrite_text: bool = True


@dataclass
class ConfigPlot:
    """Plot-window request for ``program.plot`` — see ``config_tuning.md#phase-stopping``."""

    time_start: str | None = None
    time_end: str | None = None
    max_points: int = 0  # 0 = no decimation request / Run full view
    page_rows: int = 500_000  # CSV page / NC dask chunk
    anchor: str = "center"  # start | center | end
    # Persisted-output source after Write: off | auto (RAM guard) | on (forced).
    run_overlay: Annotated[str, RunOverlay] = RunOverlay.AUTO
    run_overlay_min_free_mb: int = 512  # reserve + estimated output window must fit


@dataclass
class ConfigProgram:
    """``program`` — see ``config_reference.md#program--runtime-flags``; tuning: ``config_tuning.md#phase-stopping``."""

    return_: Annotated[str, Return] = Return.END  # see config_tuning.md#phase-stopping
    b_interact: bool = False  # UNUSED in xr-native (legacy csv_load/post_proc only)
    log: str = ""  # post_proc log base only; xr-native log path derives from program.return_
    verbose: Annotated[str, Verbose] = Verbose.INFO  # Hydra verbosity only (cli.main_init)
    use_h5: Annotated[str, UseH5] = UseH5.AUTO
    plot: ConfigPlot | None = None


# ---------------------------------------------------------------------------
# Calibration filter — typed per-channel despike
# ---------------------------------------------------------------------------


@dataclass
class ConfigFilterComponent:
    """Despike apex — see ``config_reference.md#calibration-filter-extensions-filtercalib``."""

    blocks: list[int] | None = field(default_factory=lambda: [21, 7])
    offsets: list[float] | None = field(default_factory=lambda: [1.5, 2])
    std_smooth_sigma: float | None = 4


@dataclass
class ConfigFilterChannel:
    """Per-axis overrides — see ``config_reference.md#calibration-filter-extensions-filtercalib``."""

    x: ConfigFilterComponent | None = field(
        default_factory=lambda: ConfigFilterComponent(None, None, None),
    )
    y: ConfigFilterComponent | None = field(
        default_factory=lambda: ConfigFilterComponent(None, None, None),
    )
    z: ConfigFilterComponent | None = field(
        default_factory=lambda: ConfigFilterComponent(None, None, None),
    )


@dataclass
class ConfigFilterCalib(ConfigFilter_InclProc):
    """Calib filter — see ``config_reference.md#calibration-filter-extensions-filtercalib``."""

    blocks: list[int] | None = field(default_factory=lambda: [21, 7])
    offsets: list[float] | None = field(default_factory=lambda: [1.5, 2])
    std_smooth_sigma: float | None = 4
    A: ConfigFilterChannel | None = field(
        default_factory=lambda: ConfigFilterChannel(
            ConfigFilterComponent(None, None, None),
            ConfigFilterComponent(None, None, None),
            ConfigFilterComponent(None, None, None),
        ),
    )
    M: ConfigFilterChannel | None = field(
        default_factory=lambda: ConfigFilterChannel(
            ConfigFilterComponent(None, None, None),
            ConfigFilterComponent(None, None, None),
            ConfigFilterComponent(None, None, None),
        ),
    )
    no_works_noise: dict[str, float] = field(default_factory=lambda: {"M": 10, "A": 100})  # UNUSED (reserved)


# ---------------------------------------------------------------------------
# Per-entry-point ``proc`` group — optional processing parameters
# ---------------------------------------------------------------------------


# ConfigProcCalib is PipelineConfig — single source of truth lives in pipeline.py.
# Re-exported here so that Hydra ConfigStore registration and ``run.py`` imports
# both resolve from the same canonical location.
# Lazy: calibration requires scipy, absent in the noh5 (text-only) distribution.
try:
    from tcm.calibration.pipeline import PipelineConfig as ConfigProcCalib

    _HAS_CALIBRATION = True
except ImportError:
    _HAS_CALIBRATION = False
    ConfigProcCalib = None  # type: ignore[assignment,misc]


@dataclass
class ConfigProcSpectrum:
    """UNUSED schema-only placeholder — see ``config_reference.md#proc--per-entry-point-processing-parameters-optional``."""

    overlap: float = 0.5  # UNUSED (spectrum placeholder)
    time_intervals_center: list[str] | None = None  # UNUSED (spectrum placeholder)
    dt_interval: str | None = None  # UNUSED (spectrum placeholder)
    fmin: float | None = None  # UNUSED (spectrum placeholder)
    fmax: float | None = None  # UNUSED (spectrum placeholder)


# ---------------------------------------------------------------------------
# Top-level Config + ConfigStore registration
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """Top-level Hydra config — groups: ``config_reference.md#yaml-file-and-command-line-configuration-fields-typed-configuration-via-hydraomegaconf``."""

    defaults: list[Any] = field(
        default_factory=lambda: [
            {"input": "base"},
            {"out": "base"},
            {"filter": "base"},
            {"program": "base"},
            "_self_",
        ]
    )
    input: ConfigIn_InclProc = MISSING
    out: ConfigOut_InclProc = MISSING
    filter: ConfigFilter_InclProc = MISSING
    program: ConfigProgram = MISSING


if _HAS_CALIBRATION:

    @dataclass
    class ConfigCalib(Config):
        """Calib entry-point (adds ``proc``) — see ``config_reference.md#proc--per-entry-point-processing-parameters-optional``."""

        defaults: list[Any] = field(
            default_factory=lambda: [
                {"input": "base"},
                {"out": "base"},
                {"filter": "calib"},
                {"proc": "calib"},
                {"program": "base"},
                "_self_",
            ]
        )
        filter: ConfigFilterCalib = MISSING  # overrides Config.filter type
        proc: ConfigProcCalib = MISSING  # PipelineConfig (single source of truth)


cs = ConfigStore.instance()

# Processing entry-point groups (no ``proc``)
cs.store(group="input", name="base", node=ConfigIn_InclProc)
cs.store(group="out", name="base", node=ConfigOut_InclProc)
cs.store(group="filter", name="base", node=ConfigFilter_InclProc)
cs.store(group="program", name="base", node=ConfigProgram)

# Calibration entry-point filter (inherits base filter + adds despike)
cs.store(group="filter", name="calib", node=ConfigFilterCalib)

# ``proc`` group — optional per-entry-point processing parameters
if _HAS_CALIBRATION:
    cs.store(group="proc", name="calib", node=ConfigProcCalib)
cs.store(group="proc", name="spectrum", node=ConfigProcSpectrum)  # schema-only, port deferred

# Note: the top-level ``Config`` and ``ConfigCalib`` dataclasses are NOT registered
# with ConfigStore.  Hydra resolves them from config.yaml + defaults list + structured
# group configs.  The ``Config/ConfigCalib`` classes are used directly by
# ``to_omegaconf_merge_compatible()`` in ``config_yaml.save_config_to_yaml()``.
