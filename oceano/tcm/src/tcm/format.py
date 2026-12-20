import re
from datetime import datetime

import numpy as np
import utils.log_init
from meta_finder.instruments import tcm as tcm_instrument
from utils import init

lf = utils.log_init.LoggingStyleAdapter(__name__)

PROBE_WILDCARD = "*"

century = tcm_instrument.century
parse_name = tcm_instrument.parse_name
probe_from_name = tcm_instrument.probe_from_name


def pcid_to_raw_name(pcid: str):
    """Canonical pcid → raw / noAvg DB table name.

    Raw name = ``incl`` + model + number — the ``_`` between probe type and
    model is dropped; wave gauges keep their pcid unchanged. Only canonical
    pcids (from :func:`to_pcid_from_name` / :func:`pcid_from_parts`) are
    accepted: any file/corrected-name stem must be normalized first.

    :param pcid: canonical pcid: ``i{number}`` / ``i_{model}{number}`` /
      ``w{number}`` (model ∈ ``b``, ``d``, ``p``).
    :return: table name in **raw** or **not averaged** data DB
      (``i01`` → ``incl01``, ``i_p05`` → ``incl_p05``, ``w01`` → ``w01``).
    """
    return f"incl{pcid[1:]}" if pcid[0] == "i" else pcid


# def format_timedelta(dt: timedelta) -> str:
#     days = dt.days
#     str_parts = [f"{days} days"] if days else []

#     seconds_remainder = dt.seconds
#     if seconds_remainder:
#         hours, seconds_remainder = divmod(seconds_remainder, 3600)
#         minutes, seconds = divmod(seconds_remainder, 60)
#         str_parts += [f"{hours:02}:{minutes:02}:{seconds:02}"]

#     return ' '.join(str_parts) if str_parts else 'no'


def str_dt(dt_s: float, lang="en"):
    """
    Time interval to readable string
    :param dt_s: time, s
    """
    if isinstance(dt_s, float):
        s = np.array(int(dt_s * 1000000), "M8[us]")
        a = np.int16((s.item().timetuple())[:6]) - [1970, 1, 1, 0, 0, 0]
        if ~np.any(a):
            a = [0, 0, 0, 0, 0, np.round(s.microsecond * 1e-06, 3)]
    else:
        a = np.int16((datetime.min + dt_s).timetuple())[:6] - [1, 1, 1, 0, 0, 0]

    out = " ".join(
        [
            f"{d}{w}"
            for d, w in zip(
                a,
                ["лет", "месяцев", "дней", "ч", "мин", "с"]
                if lang == "ru"
                else ["years", "months", "days", "h", "min", "s"],
            )
            if d
        ]
    )
    return out.strip()


def pcid_from_parts(type: str | None = None, model: str = None, number: str | int = None, **kwargs):
    """
    Get Probe output Column ID (pcid)
    :param type: probe type, default: 'i' (inclinometers) or "" if model is "w" (wavegauges)
    :return: pcid string:
    If type, then place "_" between type and model, except return "i{number}" if type=model="i"
    """
    if type is None:  # model is text type
        type = "" if model == "w" else "i"

    if type == "i":
        if model:
            if model == "i":
                model = _ = ""  # not repeat "i"
            else:
                _ = "_"
        else:
            _ = ""
    elif type == "":
        _ = ""
    else:
        _ = "_"
    return f"{type}{_}{model}{number:0>2}"


def to_pcid_from_name(probe_name: str | int, probe_type: str | None = None):
    """
    Get Probe output Column ID (pcid). This normalized ID has type (optional if "i") and model parts joined
    with "_"
    :param probe_name: any of
    - output column name
    - raw table name
    - raw file stem search pattern/name
    - pid str of 3 chars probe id or just number
    :param probe_type: probe type ('i' for inclinometers), used if `probe_name` is digit
    :return: pcid: our standardized probe name, used in
    - output column name in Avg/noAvg db
    - column suffix in combined table
    - name in specific for this probe hydra config `ConfigInMany_InclProc`
    """
    if isinstance(probe_name, str):
        probe_name0 = probe_name[0]
        if probe_name0.isdigit():
            return f"{probe_type or 'i'}{probe_name:0>2}"
        if len(probe_name) == 3 and probe_name[1:].isdigit():  # pid to pcid
            if probe_name0 == probe_type or not probe_type and probe_name0 in ["i", "w"]:
                return probe_name
            if probe_name0.isalpha():
                return f"{probe_type or 'i'}_{probe_name}"
    else:  # isinstance(probe_name, int):
        return f"{probe_type or 'i'}{probe_name:0>2}"

    if pattern_name_parts := parse_name(probe_name.replace(".", "")):
        return init.call_with_valid_kwargs(pcid_from_parts, **pattern_name_parts)
    else:
        return "*"


def normalize_probes(ids: set[str]) -> set[str]:
    """Convert probe identifiers to canonical pcids via :func:`to_pcid_from_name`.

    Idempotent for 3-char pcids (e.g. ``"i01"`` → ``"i01"``).
    Non-standard prefixes like ``"p01"`` get normalized to ``"i_p01"``.
    The wildcard sentinel ``{"*"}`` is preserved as-is.

    :param ids: raw probe identifiers or ``{PROBE_WILDCARD}`` for "all".
    :raises ValueError: if any identifier normalizes to ``"*"`` (unresolvable name).
    :returns: set of normalized pcids (or ``{PROBE_WILDCARD}`` if input is wildcard).
    """
    if ids == {PROBE_WILDCARD}:
        return {PROBE_WILDCARD}
    result = set()
    for raw in ids:
        pcid = to_pcid_from_name(raw)
        if pcid == PROBE_WILDCARD:
            raise ValueError(
                f"probe identifier {raw!r} resolves to wildcard — provide explicit pcid like 'i01', 'i_p02'"
            )
        # Idempotency guard: double-application must not change the result
        if to_pcid_from_name(pcid) != pcid:
            raise ValueError(
                f"to_pcid_from_name is not idempotent for {raw!r} -> {pcid!r} -> {to_pcid_from_name(pcid)!r}"
            )
        result.add(pcid)
    return result


def track_probe_closure(b_input_is_h5, b_from_processed_db=False):
    """
    Initialize track_probe function: `track_probe = track_probe_closure()`
    b_input_is_h5: bool, show in message that raw data is from db
    """
    pcid_prev = None
    pcid_part = 1

    def track_probe(pcid):
        nonlocal pcid_part, pcid_prev
        probe_continues = pcid == pcid_prev
        if probe_continues:
            pcid_part += 1  # next part of same csv
        else:
            pcid_prev = pcid
            pcid_part = 1

        tbl_raw = pcid_to_raw_name(pcid)
        lf.warning(
            "{:s}{:s}{:s} data loaded. Processing...",
            tbl_raw,
            ""
            if b_input_is_h5 is None
            else (" proc noAvg db" if b_from_processed_db else " raw db")
            if b_input_is_h5
            else " csv",
            "" if not pcid_part else f" (part {pcid_part})",
        )
        # lf.warning(
        #     "{: 2d}. {:s} from {:s}{:s}",
        #     ipid,
        #     pcid,
        #     tbl_in,
        #     msg,
        # )
        return probe_continues


# ---------------------------------------------------------------------------
# Probe identity from filename — canonical parser lives in the instrument spec
# ---------------------------------------------------------------------------


def pcid_key(core: str) -> tuple[str, str]:
    """(canonical pcid, normalized comment) compare key for config ↔ input.path matching.

    Permissive on pcid formatting (``i90`` ≡ ``i_90`` ≡ ``i_1`` → ``i01``),
    strict on the comment suffix so backup copies (``i_90-backup….yaml`` /
    ``i_90-original….yaml``) stay distinguishable. Comment separators (``-``/``_``) and case are
    normalized (``parse_name`` lowercases): ``260624_1255@i_p05-маг`` matches
    source file ``INKL_P05_маг.TXT``. Unparseable cores compare as-is.

    :param core: config YAML stem or source file stem (any ``{prefix}@`` part is ignored).
    :return: ``(pcid, comment)`` identity pair.
    """
    core = core.rsplit("@", 1)[-1]
    parts = parse_name(core) or {}
    return (
        # probe_from_name idiom: model falls back to type ("w" keeps the
        # model-less wave-gauge form, "i" collapses to plain inclinometer)
        pcid_from_parts(model=parts.get("model") or parts.get("type"), number=parts["number"])
        if parts and parts.get("number")
        else core,
        (parts.get("comment") or "").lstrip("-_"),
    )


def ident_str(ident: tuple[str, str]) -> str:
    """Human-readable ``pcid[-comment]`` for a :func:`pcid_key` identity pair.

    :param ident: ``(pcid, comment)`` from :func:`pcid_key`.
    :return: ``i_p06`` for an empty comment, else ``i_p06-маг``.
    """
    pcid, comment = ident
    return f"{pcid}-{comment}" if comment else pcid


_EXPLICIT_ONLY_RE = re.compile(
    r"(?:^\s*|[-_]\s*)(?P<marker>calib|backup|original)(?:[\s_-]*\d[\d\s_-]*)?$",
    re.IGNORECASE,
)


def _explicit_marker(stem: str) -> str | None:
    """Return the explicit-only marker of *stem* (``calib``/``backup``/``original``), or ``None``.

    The marker is a suffix of the comment from :func:`pcid_key`, preceded by a
    separator (start, ``-`` or ``_``; whitespace around it is ignored), so
    ``-calib``, ``_calib``, ``-CALIB``, ``- backup 2`` and
    ``-backup260908_1502`` all resolve.  Backup/original suffixes appended to an
    existing comment (``press - backup261119_0147``) are recognized too.  Any
    suffix after the marker word must be numeric, so ``-calibrated`` /
    ``-backup-sensor`` stay ordinary comments.
    """
    match = _EXPLICIT_ONLY_RE.search(pcid_key(stem)[1])
    return match["marker"].lower() if match else None


def is_explicit_only_stem(stem: str) -> bool:
    """Whether *stem* is an explicit-only config (``-calib`` / ``-backup…`` / ``-original…``).

    An optional numeric/ordinal suffix is accepted for every marker, including
    ``-calib``, so ``-calib2024`` is recognized as calibration.
    """
    return _explicit_marker(stem) is not None


def is_calibration_stem(stem: str) -> bool:
    """Whether *stem* is a retired calibration config (``…-calib…``).

    Thin check on the shared marker parser, so ``-calib`` and ``-calib2024``
    are both recognized and never re-retired.
    """
    return _explicit_marker(stem) == "calib"


def stem_to_pcid(stem: str) -> str:
    """Strip non-significant prefix/suffix from a file stem → pcid-only stem.

    The ``@`` character is a delimiter: everything **before** it is metadata
    (date stamp, annotation, …) and ignored for probe identity.  Everything
    after (the pcid stem) is kept, then the ``-{comment}`` suffix is dropped.

    Forms accepted:
      ``{pcid}``             → ``{pcid}``
      ``@{pcid}``            → ``{pcid}``
      ``{datestamp}@{pcid}`` → ``{pcid}``
      ``@{pcid}-{comment}``  → ``{pcid}``

    :param stem: file stem (may carry ``{prefix}@`` and/or ``-{comment}``).
    :return: pcid-only stem — no prefix before ``@``, no ``-{comment}`` suffix.
    """
    s = stem.rsplit("@", 1)[-1]  # drop {anything}@ prefix; keep everything after last @
    return s.split("-", 1)[0] if "-" in s else s
