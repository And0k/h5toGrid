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
    if not device_id:
        return None
    d = device_id.lower().strip()
    if not d:
        return None
    try:
        match = re.match(f"^{pattern}$", d, re.IGNORECASE)
    except re.error:
        return None
    if match is None:
        return None

    def _group(name: str) -> str:
        value = match.group(name)
        return value or ""

    prefix_found = "".join(
        (value[0] if value else "") for value in (_group("type"), _group("model"))
    )
    if prefix_found:
        if prefix is None:
            prefix = prefix_found
    elif validate:
        return None
    elif prefix is None:
        prefix = "i"

    number = _group("number") or ("0" if _group("zeros") else "")
    # If an explicit prefix was supplied, it wins; otherwise use the derived one.
    effective_prefix = "" if prefix is None else prefix
    return f"{effective_prefix}{number}"
