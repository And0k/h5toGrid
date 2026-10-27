"""Veusz data loaders — facade package (was vsz_add_data.py).

Bare Veusz builtins became ``ctx.*`` (vsz_ctx bridge); ``bool2ranges`` duplicate removed —
single source: ``vsz_func.filt.bool2ranges``.

"""

from .core import *
from .tcm import *
from .ctd import *
from .meteo import *
from .other import *
