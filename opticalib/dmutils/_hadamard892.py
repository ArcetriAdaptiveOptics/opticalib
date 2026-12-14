"""A balanced order-892 Hadamard basis for offline calibration planning.

The four seed strings are from Table A1 of the Hexagon record contributed by
Hasani, Nellore, and Ward, *Hadamard matrices of orders 668, 716, 892, ...*
(2026), hexagon:2611.00637v1. The CC0 record credits the construction to
Claude under human supervision. Its order-892 Goethals--Seidel construction
gives the exact signs below; this module does not discover a new matrix.
"""

import numpy as np


_SEEDS = (
    "F21836D8F9A888A220871DB0C1B8B7D01F8B2331448BCFED4ADAD52A",
    "C149E6165D35EFDAB70443A4D2E28AC5F2361286CE0EE13DA8110DD8",
    "D488E73CFDB08860A854C1F105D82E7E444E5B43445C39A597E85AE6",
    "A10B0E71B0902EF8CF7ABC0EB82759A44415722272B6D484C160B48E",
)
_BLOCK_ORDER = 223
_ORDER = 4 * _BLOCK_ORDER


def balanced_hadamard_892() -> np.ndarray:
    """Return an exact, balanced, binary contrast basis for 892 actuators.

    Returns
    -------
    basis : numpy.ndarray
        Shape ``(892, 891)`` with entries in ``{-1, 1}``. Columns are
        commands, each with 446 positive and 446 negative entries. Every
        pair of columns is orthogonal. The omitted 892nd column is uniform,
        so the returned commands span actuator contrasts but not piston.

    Notes
    -----
    This only constructs the mathematical basis. It does not set a safe
    amplitude, stroke, force limit, or any device command. Those constraints
    must be assessed separately for a particular instrument.

    The source construction and CC0 license are at
    https://hexagonmath.org/2611.00637v1 (Table A1, order 892).
    """
    rows = np.asarray(
        [
            np.unpackbits(np.frombuffer(bytes.fromhex(seed), dtype=np.uint8))[
                :_BLOCK_ORDER
            ].astype(np.int16)
            for seed in _SEEDS
        ]
    )
    signs = 1 - 2 * rows
    indices = np.arange(_BLOCK_ORDER)
    differences = (indices[None, :] - indices[:, None]) % _BLOCK_ORDER
    sums = (indices[:, None] + indices[None, :]) % _BLOCK_ORDER
    first = signs[0, differences]
    second, third, fourth = signs[1:, (-sums) % _BLOCK_ORDER]
    second_pos, third_pos, fourth_pos = signs[1:, sums]

    matrix = np.block(
        [
            [first, second, third, fourth],
            [-second, first, fourth_pos, -third_pos],
            [-third, -fourth_pos, first, second_pos],
            [-fourth, third_pos, -second_pos, first],
        ]
    )
    matrix *= matrix[:, :1]
    return matrix[:, 1:]
