"""Exact identity of Serpent's optional printed micro-group structure."""
import numpy as np


def microgroup_bounds(fields):
    """Return immutable boundaries, or None when both optional fields are absent.

    Lists/tuples are accepted as well as parser arrays. The micro-grid need
    not share the macro-grid's outer boundaries.
    """
    present = ('MICRO_NG' in fields, 'MICRO_E' in fields)
    if not any(present):
        return None
    if not all(present):
        raise ValueError('MICRO_NG/MICRO_E must both be present or both absent')
    ng = np.asarray(fields['MICRO_NG'])
    if (ng.dtype.kind not in 'iuf' or ng.shape != (1,)
            or not np.isfinite(ng[0]) or ng[0] < 1 or ng[0] != int(ng[0])):
        raise ValueError('MICRO_NG must contain one finite positive integer')
    bounds = np.asarray(fields['MICRO_E'])
    if (bounds.dtype.kind not in 'iuf' or bounds.shape != (int(ng[0]) + 1,)
            or not np.all(np.isfinite(bounds)) or np.any(bounds < 0)
            or not np.all(np.diff(bounds.astype(float)) < 0)):
        raise ValueError('MICRO_E must contain G+1 finite nonnegative strictly descending boundaries in MeV')
    return tuple(float(value) for value in bounds)
