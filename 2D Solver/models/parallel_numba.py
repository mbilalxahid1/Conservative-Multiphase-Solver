"""Runtime configuration helpers for optional Numba CPU parallelization.

The numerical method is unchanged when Numba is enabled.  Only the hot loops
are compiled and, where safe, distributed over CPU threads.
"""

import os
import numpy as np

try:
    import numba
    NUMBA_AVAILABLE = True
    NUMBA_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - exercised only without numba
    numba = None
    NUMBA_AVAILABLE = False
    NUMBA_IMPORT_ERROR = exc


def _parallel_section(cfg_or_parallel):
    if cfg_or_parallel is None:
        return {}
    if not isinstance(cfg_or_parallel, dict):
        raise ValueError("parallel configuration must be a dictionary.")
    if "parallel" in cfg_or_parallel and isinstance(cfg_or_parallel["parallel"], dict):
        return cfg_or_parallel["parallel"]
    return cfg_or_parallel


def get_parallel_settings(cfg_or_parallel=None):
    p = _parallel_section(cfg_or_parallel)
    enabled = bool(p.get("enabled", False))
    backend = str(p.get("backend", "numba")).strip().lower()
    threads = int(p.get("threads", 0))
    min_cells = int(p.get("min_cells", 2000))
    if threads < 0:
        raise ValueError("parallel.threads must be >= 0 (0 means Numba default/all available threads).")
    if min_cells < 0:
        raise ValueError("parallel.min_cells must be >= 0.")
    return {
        "enabled": enabled,
        "backend": backend,
        "threads": threads,
        "min_cells": min_cells,
    }


def configure_numba(cfg_or_parallel=None):
    """Configure Numba's thread pool once near the beginning of a run."""
    settings = get_parallel_settings(cfg_or_parallel)
    if not settings["enabled"]:
        return {
            **settings,
            "available": NUMBA_AVAILABLE,
            "active": False,
            "num_threads": 1,
        }

    if settings["backend"] != "numba":
        raise NotImplementedError(
            "Only backend='numba' is implemented for shared-memory parallelization.")
    if not NUMBA_AVAILABLE:
        raise ImportError(
            "Numba parallelization was requested but numba could not be imported. "
            "Install it with `python -m pip install numba`."
        ) from NUMBA_IMPORT_ERROR

    if settings["threads"] > 0:
        numba.set_num_threads(settings["threads"])

    return {
        **settings,
        "available": True,
        "active": True,
        "num_threads": int(numba.get_num_threads()),
        "cpu_count": int(os.cpu_count() or 1),
    }


def numba_enabled_for_size(cfg_or_parallel, n_cells):
    settings = get_parallel_settings(cfg_or_parallel)
    return bool(
        settings["enabled"]
        and settings["backend"] == "numba"
        and NUMBA_AVAILABLE
        and int(n_cells) >= settings["min_cells"]
    )


def pack_nasg_materials(materials):
    """Pack the Python material dictionary into dense arrays for Numba kernels.

    Material IDs may be non-contiguous (for example 5 and 9).  Dense arrays are
    therefore indexed directly by material ID and accompanied by a valid mask.
    """
    if not isinstance(materials, dict) or not materials:
        raise ValueError("pack_nasg_materials: materials must be a non-empty dictionary.")

    ids = sorted(int(k) for k in materials.keys())
    if ids[0] < 0:
        raise ValueError("pack_nasg_materials: negative material IDs are not supported.")

    n = ids[-1] + 1
    gamma = np.full(n, np.nan, dtype=np.float64)
    p_c = np.full(n, np.nan, dtype=np.float64)
    b = np.full(n, np.nan, dtype=np.float64)
    q = np.full(n, np.nan, dtype=np.float64)
    cv = np.full(n, np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=np.uint8)

    for mid in ids:
        eos = materials[mid] if mid in materials else materials[str(mid)]
        params = eos["nasg"] if "nasg" in eos else eos
        gamma[mid] = float(params["gamma"])
        p_c[mid] = float(params["p_c"])
        b[mid] = float(params["b"])
        q[mid] = float(params["q"])
        cv[mid] = float(params["cv"])
        valid[mid] = 1

    return gamma, p_c, b, q, cv, valid
