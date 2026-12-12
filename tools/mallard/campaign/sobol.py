"""Sobol points, unscrambled, from the direction numbers of Joe and Kuo (2008, new-joe-kuo-6.21201), up to 10
dimensions: the first 2^m points put exactly one point in each of 2^m equal intervals of every axis."""
import numpy as np

# (s, a, m_1..m_s) of dimensions 2 to 10; dimension 1 is the van der Corput sequence
_JOE_KUO = [(1, 0, [1]), (2, 1, [1, 3]), (3, 1, [1, 3, 1]), (3, 2, [1, 1, 1]), (4, 1, [1, 1, 3, 3]),
            (4, 4, [1, 3, 5, 13]), (5, 2, [1, 1, 5, 5, 17]), (5, 4, [1, 1, 5, 5, 5]), (5, 7, [1, 1, 7, 11, 19])]
MAX_DIM = 1 + len(_JOE_KUO)
_BITS = 32


def _directions(d):
    v = np.zeros((d, _BITS), dtype=np.uint64)
    v[0] = [1 << (_BITS - 1 - i) for i in range(_BITS)]
    for j in range(1, d):
        s, a, m = _JOE_KUO[j - 1]
        for i in range(_BITS):
            if i < s:
                v[j, i] = m[i] << (_BITS - 1 - i)
            else:
                x = int(v[j, i - s]) ^ (int(v[j, i - s]) >> s)
                for k in range(1, s):
                    if (a >> (s - 1 - k)) & 1:
                        x ^= int(v[j, i - k])
                v[j, i] = x
    return v


def points(n, d):
    """The first n Sobol points in [0, 1)^d, the first being the origin."""
    if d > MAX_DIM:
        raise ValueError(f"Sobol designs go up to {MAX_DIM} sampled axes, not {d}")
    v = _directions(d)
    out = np.zeros((n, d))
    x = np.zeros(d, dtype=np.uint64)
    for i in range(1, n):
        c = (i & -i).bit_length() - 1  # the lowest zero bit of i - 1
        x ^= v[:, c]
        out[i] = x / float(1 << _BITS)
    return out
