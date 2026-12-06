import importlib.util

# for library code that doesn't have to set up consumer logging itself
# import logging
# logging.getLogger(__name__).addHandler(logging.NullHandler())


def __getattr__(name):
    fullname = f"{__name__}.{name}"
    if name.isidentifier() and importlib.util.find_spec(fullname) is not None:
        return importlib.import_module(fullname)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
