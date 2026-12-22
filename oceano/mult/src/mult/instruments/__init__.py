"""Instrument plugins.

An instrument is one ``conf/instrument/<name>.yaml`` (a Hydra ``_target_`` entry) plus one
class here. The shell asks :mod:`.registry` what is available; adding ADCP support means
adding two files and editing nothing else.
"""
