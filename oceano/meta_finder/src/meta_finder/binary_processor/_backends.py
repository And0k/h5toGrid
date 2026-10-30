"""Optional binary backends.

h5py is the primary reader for HDF5/MAT/NC. It is optional so that
``meta_finder`` remains importable in TSV-only (noh5) distributions;
callers simply skip binary metadata when it is unavailable.
"""

try:
    import h5py
except ImportError:  # pragma: no cover - exercised by noh5 builds
    h5py = None

H5PY_AVAILABLE = h5py is not None
