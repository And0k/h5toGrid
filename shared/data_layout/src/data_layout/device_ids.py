"""Device-ID normalization."""

from __future__ import annotations

import re

device_type_pattern = r"i(?:ncl|nkl|)?|wg?"
device_model_pattern = r"P(?:res)|[Dbpw]"
device_num_pattern = r"\d{1,5}"
default_device_id_pattern = (
    rf"(?P<type>{device_type_pattern}|)_?(?P<model>{device_model_pattern}|)"
    rf"_?(?P<zeros>0*)(?P<number>{device_num_pattern}|)"
)


def parse_device_id(
    device_id: str,
    *,
    pattern: str = default_device_id_pattern,
    fullmatch: bool = False,
) -> dict[str, str] | None:
    """Return named groups of *pattern* for *device_id*, or ``None``.

    Uses ``re.fullmatch`` when *fullmatch* is true, otherwise ``re.match``.
    """
    if not device_id:
        return None
    d = device_id.lower().strip()
    if not d:
        return None
    try:
        match = re.fullmatch(pattern, d, re.IGNORECASE) if fullmatch else re.match(pattern, d, re.IGNORECASE)
    except re.error:
        return None
    if match is None:
        return None
    return match.groupdict()


def normalize_device_id(
    device_id: str,
    *,
    pattern: str = default_device_id_pattern,
    prefix: str | None = None,
    validate: bool = False,
) -> str | None:
    """Normalize a ``{letters}{number}`` device ID.

    ``prefix=None`` derives the prefix from the matched type/model (or ``"i"``
    when neither is present). ``prefix=""`` returns the number only. ``validate``
    rejects IDs with neither type nor model.
    """
    parts = parse_device_id(device_id, pattern=pattern, fullmatch=True)
    if parts is None:
        return None

    if prefix is None:  # Explicit `prefix` wins; otherwise derive it from the matched type/model
        prefix = "".join(value[:1] for value in (parts.get("type"), parts.get("model")) if value)
        if not prefix:  # no type/model matched: default to inclinometer (or reject when validating)
            if validate:
                return None
            else:
                prefix = "i"
    elif validate and not (parts.get("type") or parts.get("model")):
        return None

    number = parts.get("number") or ("0" if parts.get("zeros") else "")
    return f"{prefix}{number}"
