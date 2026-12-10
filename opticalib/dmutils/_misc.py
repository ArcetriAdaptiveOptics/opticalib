import numpy as _np
from ..ground import modal_decomposer as _md
from ..core import _types as _ot


def make_modal_base(
    modes: int | list[int],
    pupil: _ot.MaskData,
    im: _ot.MatrixLike | None = None,
    rm: _ot.MatrixLike | None = None,
    basis: str = "zernike",
) -> _ot.MatrixLike:
    """
    Make a modal base from a reconstruction matrix.

    Parameters
    ----------
    modes : int or list of int
        The number of modes to compute, or the list of mode indices to compute.
    pupil : MaskData
        The pupil mask where to define the modal base.
    im : MatrixLike, optional
        The Interaction Matrix (nacts, npix).
    rm : MatrixLike, optional
        The reconstruction matrix (npix, nacts).
    basis : str, optional
        The type of modal base to compute. Options are:

        - 'zernike'
        - 'kl' for Karhunen-Loève modes.

        Default is 'zernike'.

    Returns
    -------
    m2c : MatrixLike
        The modal base.

    """
    if isinstance(modes, int):
        modes_list = list(range(1, modes + 1))
    else:
        modes_list = modes

    if not all([i != 0 for i in modes_list]):
        raise ValueError("Index 0 not permitted.")

    match basis:
        case "zernike":
            if isinstance(modes, int):
                modes_list = list(range(1, modes + 1))
            fit = _md.ZernikeFitter(pupil)
        case "kl":
            if not isinstance(modes, int):
                raise ValueError("For KL modes, modes must be an integer.")
            modes_list = list(range(0, modes))
            fit = _md.KLFitter(modes, pupil)
        case _:
            raise ValueError(f"Unknown basis: {basis}")

    validpix = _np.sum(pupil == 0)

    nmodes = len(modes_list)
    mat = _np.zeros((nmodes, validpix))
    for i in range(nmodes):
        surf = fit.make_surface([modes_list[i]])
        masked_data = surf[~pupil]
        mat[i, :] = masked_data

    if rm is not None:
        m2c = (mat @ rm).T
    elif im is not None:
        m2c = (mat @ im.T).T
    else:
        raise ValueError("Either `rm` or `im` must be provided.")
    return m2c


__all__ = ["make_modal_base"]
