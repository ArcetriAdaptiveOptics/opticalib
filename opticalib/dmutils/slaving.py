"""
Slaving — actuator-slaving command redistribution
==================================================

Functions for computing slaved command vectors and interaction matrices.
When a deformable mirror has mechanically slaved actuators (actuators
that are physically tied to another), these utilities redistribute a
command vector from the master actuators to the full actuator set while
respecting the slaving geometry (e.g. zero-force or rigid-body
mimicking).

"""

import xupy as _xp
import numpy as _np
from opticalib.core import _types as _ot
from opticalib.core import exceptions as _oe


def compute_slave_cmd(
    dm: _ot.DeformableMirrorDevice,
    cmd: _ot.ArrayLike,
    method: str = "zero-force",
) -> _ot.ArrayLike:
    """
    Compute the command vector including slaved actuators.

    Parameters
    ----------
    dm : opticalib.DeformableMirror
        Deformable mirror object with slaved actuators. Must have the properties:

        - slave_ids : List of indices of the slaved actuators.
        - ff : Feed-Forward matrix of the deformable mirror.
    cmd : opticalib.ArrayLike
        Command vector for master actuators.
    method : str, optional
        Method to compute the master-to-slave matrix. Options are:

        - 'zero-force' : zero-force slaving, in which the slave actuators are
            commanded a position which needs zero force to be used (may require
            nearby actuators to apply more force)
        - 'minimum-rms' : minimum-RMS-force slaving, in which the slave actuators
            are set to minimize the overall force of nearby actuators.

        Defaults to 'zero-force'.

    Returns
    -------
    slaved_cmd : opticalib.ArrayLike
        The recomputed command with slaved actuators following the specified method.

    Raises
    ------
    DeviceError
        If the deformable mirror does not have the `.ff` method, i.e. a feed-forward matrix.
    ValueError
        If an unknown slaving method is specified.
    """
    sid, bid, mid = _get_act_roles(dm)
    command = cmd.copy()

    if sid is None or len(sid) == 0:
        raise _oe.DeviceAttributeError(
            f"No slave actuators defined in {dm.__class__.__name__}."
        )

    if not hasattr(dm, "ff"):
        raise _oe.DeviceAttributeError(
            f"Feed-Forward matrix not available in {dm.__class__.__name__}."
        )

    if method == "zero-force":
        # zero-force: the masters are ALL non-slave actuators (border included)
        return _zero_force_slaving(sid, _np.setdiff1d(_np.arange(dm.n_acts), sid), dm.ff, command)
    elif method == "minimum-rms":
        return _minimum_rms_slaving(sid, bid, mid, dm.ff, command)

    else:
        raise ValueError(
            f"Unknown slaving method '{method}'. "
            "Available methods are 'zero-force' and 'minimum-rms'."
        )


def compute_slaved_command_matrix(
    dm: _ot.DeformableMirrorDevice, cmdmat: _ot.MatrixLike, method: str = "zero-force"
) -> _ot.MatrixLike:
    """
    Compute a new command matrix taking into account slaved actuators.

    Parameters
    ----------
    dm : DeformableMirrorDevice
        Deformable mirror object with slaved actuators.
    cmdmat : MatrixLike
        Original command matrix.
    method : str, optional
        Method to compute the master-to-slave matrix. Options are:

        - 'zero-force' : zero-force slaving, in which the slave actuators are
            commanded a position which needs zero force to be used (may require
            nearby actuators to apply more force)
        - 'minimum-rms' : minimum-RMS-force slaving, in which the slave actuators
            are set to minimize the overall force of nearby actuators.

    Returns
    -------
    ncmdmat : MatrixLike
        New command matrix with slaved actuators taken into account.
    """
    nCMDMAT = _np.zeros_like(cmdmat).T
    for jj, mode in enumerate(cmdmat.T):
        nCMDMAT[jj] = compute_slave_cmd(dm, mode, method=method)
    return _xp.asnumpy(nCMDMAT.T)


def compute_slaved_im(
    dm: _ot.DeformableMirrorDevice,
    im_zonal: _ot.MatrixLike = None,
    im_modal: _ot.MatrixLike = None,
    method: str = None,
) -> _ot.MatrixLike:
    """
    Compute a new interaction matrix taking into account slaved actuators.

    Parameters
    ----------
    dm : opticalib.DeformableMirror
        Deformable mirror object with slaved actuators.
    im_zonal : opticalib.MatrixLike, optional
        Original ZONAL interaction matrix.
    im_modal : opticalib.MatrixLike, optional
        Original MODAL interaction matrix. If this is passed instead of the zonal
        one, it gets projected into the zonal basis using the DM's Feed-Forward
        matrix.
    method : str, optional
        Method to compute the master-to-slave matrix. Options are:

        - None: Creates an IM with the same number of rows as the original one,
            controlling only the master actuators.
        - 'zero-force' : zero-force slaving, in which the slave actuators are
            commanded a position which needs zero force to be used (may require
            nearby actuators to apply more force)
        - 'minimum-rms' : minimum-RMS-force slaving, in which the slave actuators
            are set to minimize the overall force of nearby actuators.

    Returns
    -------
    nIM : opticalib.MatrixLike
        New interaction matrix with slaved actuators taken into account.
    """
    try:
        ffwd = _xp.asarray(dm.ff)
    except AttributeError:
        raise _oe.DeviceAttributeError(
            f"Feed-Forward matrix not available in {dm.__class__.__name__}."
        )

    if im_zonal is not None:
        zim = _xp.asarray(im_zonal)
    elif im_modal is not None:
        im = _xp.asarray(im_modal)
        _, _, vt = _xp.linalg.svd(ffwd)
        zim = vt.T @ im  # zonal interaction matrix
    else:
        raise ValueError("Either a zonal or modal interaction matrix must be provided.")

    if method is not None:
        return compute_slaved_mat(dm, zim, method=method)
    else:
        _, _, mid = _get_act_roles(dm)
        temp = vt.T[mid, :]  # mid
        nv = temp[:, mid]  # new Vt matrix slaved
        nIM = nv.T @ zim[mid, :]  # new interaction matrix

    return _xp.asnumpy(nIM)


def compute_slaved_mat(
    dm: _ot.DeformableMirrorDevice,
    M: _ot.MatrixLike,
    method: str = "zero-force",
) -> _ot.MatrixLike:
    """
    Compute a new interaction matrix taking into account slaved actuators.

    This matrix slaving method works for IFF matrices, FeedForward matrices and
    Interaction Matrix (zonal, not modal).

    Parameters
    ----------
    dm : opticalib.DeformableMirror
        Deformable mirror object with slaved actuators.
    M : opticalib.MatrixLike
        Original matrix to be slaved.

        Works on:

        - `FeedForward` (nactuators, nactuators)
        - `IFF` (nactuators, npixels)
    method : str, optional
        Method to compute the master-to-slave matrix. Options are:

        - 'zero-force' : zero-force slaving, in which the slave actuators are
            commanded a position which needs zero force to be used (may require
            nearby actuators to apply more force)
        - 'minimum-rms' : minimum-RMS-force slaving, in which the slave actuators
            are set to minimize the overall force of nearby actuators.

    Returns
    -------
    nM : opticalib.MatrixLike
        New matrix with slaved actuators taken into account.
    """
    m = _xp.asarray(M)

    sid, bid, mid = _get_act_roles(dm)
    # Both methods express the slave commands as a function of ALL non-slave actuators
    # (interior masters AND border), so the slaved matrix keeps one row per non-slave actuator
    mid = _np.setdiff1d(_np.arange(dm.n_acts), sid)

    try:
        ffwd = _xp.asarray(dm.ff)
    except AttributeError:
        raise _oe.DeviceAttributeError(
            f"Feed-Forward matrix not available in {dm.__class__.__name__}."
        )

    Q = _get_slaving_matrix(method, ffwd, sid, mid, bid)

    nM = m[mid, :] + Q.T @ m[sid, :]
    return _xp.asnumpy(nM)


def project_im_into_zonal_im(
    im: _ot.MatrixLike,
    FFWD: _ot.MatrixLike,
) -> _ot.MatrixLike:
    """
    Project a modal interaction matrix into a zonal one using the deformable mirror
    Feed-Forward matrix.

    Parameters
    ----------
    IM : MatrixLike
        General Interaction matrix to project into a Zonal IM.
    FFWD : MatrixLike
        Feed-Forward matrix of the deformable mirror.

    Returns
    -------
    ZIM : MatrixLike
        Zonal interaction matrix.
    """
    im, ff = _xp.asarray(im), _xp.asarray(FFWD)
    _, _, vt = _xp.linalg.svd(ff)
    ZIM = vt.T @ im
    return _xp.asnumpy(ZIM)


def _get_act_roles(
    dm: _ot.DeformableMirrorDevice,
) -> tuple[_np.ndarray, _np.ndarray, _np.ndarray]:
    """
    Get the roles of actuators in the deformable mirror.

    Parameters
    ----------
    dm : opticalib.DeformableMirrorDevice
        Deformable mirror device.

    Returns
    -------
    sid : ndarray
        Indices of the slave actuators.
    bid : ndarray
        Indices of the border actuators.
    mid : ndarray
        Indices of the master actuators.
    """
    sid = _np.array(sorted(dm.slave_ids), dtype=int)  # slave ids
    bid = getattr(dm, "border_ids", None)

    if bid is None:
        mid = _np.array(
            [_i for _i in range(dm.n_acts) if _i not in sid], dtype=int
        )  # master ids
        bid = mid.copy()  # border ids
    else:
        bid = _np.array(sorted(bid), dtype=int)  # border ids
        mid = _np.array(  # Master ids
            [_i for _i in range(dm.n_acts) if _i not in sid and _i not in bid],
            dtype=int,
        )

    return sid, bid, mid


def _zero_force_slaving(
    slave_ids: _ot.ArrayLike,
    masterIds: _ot.ArrayLike,
    ffwd: _ot.MatrixLike,
    cmd: _ot.ArrayLike,
) -> _ot.ArrayLike:
    """
    Computes the slave-to-master matrix using the zero-force method,
    and updates the command vector accordingly.

    The zero-force methode sets the slave actuators to positions that require
    zero force. Given the sub-matrices of the feed-forward matrix:

    .. math::
        K = \\begin{pmatrix} K_{mm} & K_{ms} \\\\ K_{sm} & K_{ss} \\end{pmatrix}

    the slaved command is computed as:

    .. math::
        c_s = -K_{ss}^{-1} K_{sm} c_m

    Parameters
    ----------
    slave_ids : ArrayLike
        Indices of the slave actuators.
    masterIds : ArrayLike
        Indices of the master actuators.
    ffwd : MatrixLike
        Feed-Forward matrix of the deformable mirror.
    cmd : ArrayLike
        Command vector for master actuators.

    Returns
    -------
    slaved_cmd : ArrayLike
        Command vector including slaved actuators.

    Acknowledgements
    ----------------
    Method from <a href="https://arxiv.org/abs/2101.04801"> Riccardi,A.; 2021 (arXiv:2101.04801)</a>
    """
    cmd = _xp.asarray(cmd)

    K = _get_decomposed_ffwd(slave_ids, masterIds, ffwd, method="zero-force")
    Kss = K["ss"]
    Ksm = K["sm"]

    # slave 2 master matrix
    Q = -_xp.linalg.pinv(Kss) @ Ksm

    cmd[slave_ids] = Q @ cmd[masterIds]
    return _xp.asnumpy(cmd)


def _minimum_rms_slaving(
    slave_ids: _ot.ArrayLike,
    border_ids: _ot.ArrayLike,
    masterIds: _ot.ArrayLike,
    ffwd: _ot.MatrixLike,
    cmd: _ot.ArrayLike,
) -> _ot.ArrayLike:
    """
    Computes the slave-to-master matrix using the minimum-RMS-force method,
    and updates the command vector accordingly.

    With this method, the actuators are deviden in three groups:

    - slave actuators: actuators that are slaved (`s`)
    - border actuators: master actuators in a given area surrounding the border between master and slaved actuators (`b`)
    - master actuators: The rest of the master actuator (`m`)

    The minimum-RMS-force method sets the slave actuators to positions that minimize
    the overall force applied by the joint set of slaved and border actuators.
    In this way the slaved actuators can drive forces helping the border actuators in keeping
    their commanded positions, but reducing their peak force.

    The feed-forward matrix can be rewritten as:

    .. math::
        K = \\begin{pmatrix} K_{mm} & K_{mb} & K_{ms} \\\\ K_{bm} & K_{bb} & K_{bs} \\\\ K_{sm} & K_{sb} & K_{ss} \\end{pmatrix}

    and the slaved command is computed as:

    .. math::
        c_s = - (K^T_{bs}K_{bs} + K_{ss}K_{ss})^{-1} \\big[(K^T_{bs}K_{bi} + K^T_{ss}K_{si})c_i + (K^T_{bs}K_{bb} + K^T_{ss}K_{sb})c_b\\big]


    Parameters
    ----------
    slave_ids : ArrayLike
        Indices of the slave actuators.
    border_ids : ArrayLike
        Indices of the border actuators.
    masterIds : ArrayLike
        Indices of the master actuators.
    ffwd : MatrixLike
        Feed-Forward matrix of the deformable mirror.
    cmd : ArrayLike
        Command vector to recompute.

    Returns
    -------
    slaved_cmd : ArrayLike
        Command vector including slaved actuators.

    Acknowledgements
    ----------------
    Method from <a href="https://arxiv.org/abs/2101.04801"> Riccardi,A.; 2021 (arXiv:2101.04801)</a>
    """
    cmd = _xp.asarray(cmd)
    K = _get_decomposed_ffwd(
        slave_ids, masterIds, ffwd, border_ids, method="minimum-rms"
    )

    Q0 = -_xp.linalg.pinv(K["bs"].T @ K["bs"] + K["ss"].T @ K["ss"])

    ci = (K["bs"].T @ K["bi"] + K["ss"].T @ K["si"]) @ cmd[masterIds]
    cb = (K["bs"].T @ K["bb"] + K["ss"].T @ K["sb"]) @ cmd[border_ids]

    if len(border_ids) == len(masterIds):
        if all(border_ids == masterIds):
            n = 2
        else:
            n = 1
    else:
        n = 1

    cmd[slave_ids] = Q0 @ (ci + cb) / n
    return _xp.asnumpy(cmd)


def _get_slaving_matrix(
    method: str,
    FF: _ot.MatrixLike,
    slave_ids: _ot.ArrayLike,
    masterIds: _ot.ArrayLike,
    border_ids: _ot.ArrayLike,
) -> _ot.MatrixLike:
    """
    Computes the slave-to-master matrix according to the specified method.

    Parameters
    ----------
    method : str
        Method to compute the master-to-slave matrix. Options are:

        - 'zero-force' : zero-force slaving
        - 'minimum-rms' : minimum-RMS-force slaving.
    FF : MatrixLike
        Feed-Forward matrix of the deformable mirror.
    slave_ids : ArrayLike
        Indices of the slave actuators.
    masterIds : ArrayLike
        Indices of ALL the non-slave actuators (interior masters AND border
        actuators). For minimum-RMS-force slaving this makes ``Q`` include the
        border term, i.e. ``c_s = Q @ cmd[masterIds]`` with
        ``Q = -(K_bs^T K_bs + K_ss^T K_ss)^-1 (K_bs^T K_b,m + K_ss^T K_s,m)``.
    border_ids : ArrayLike, optional
        Indices of the border actuators. Required for minimum-RMS-force slaving.

    Returns
    -------
    Q : MatrixLike
        Slave-to-master matrix, of shape (n_slave, n_masterIds).
    """
    K = _get_decomposed_ffwd(slave_ids, masterIds, FF, border_ids, method=method)

    if method == "zero-force":
        Kss = K["ss"]
        Ksm = K["sm"]
        Q = -_xp.linalg.pinv(Kss) @ Ksm
    elif method == "minimum-rms":
        Q0 = -_xp.linalg.pinv(K["bs"].T @ K["bs"] + K["ss"].T @ K["ss"])
        Q = Q0 @ (K["bs"].T @ K["bi"] + K["ss"].T @ K["si"])
    else:
        raise _oe.ValueError(
            f"Unknown slaving method '{method}'. Available methods are 'zero-force' and 'minimum-rms'."
        )

    return Q


def _get_decomposed_ffwd(
    slave_ids: _ot.ArrayLike,
    masterIds: _ot.ArrayLike,
    ffwd: _ot.MatrixLike,
    border_ids: _ot.ArrayLike = None,
    method: str = "zero-force",
) -> dict[str, _ot.MatrixLike]:
    """
    Decomposes the feed-forward matrix into its sub-matrices
    according to the slave, border and master actuator indices.

    Parameters
    ----------
    slave_ids : ArrayLike
        Indices of the slave actuators.
    masterIds : ArrayLike
        Indices of the master actuators.
    ffwd : MatrixLike
        Feed-Forward matrix of the deformable mirror.
    border_ids : ArrayLike, optional
        Indices of the border actuators.
    method : str, optional
        Method to compute the master-to-slave matrix. Options are:

        - 'zero-force' : zero-force slaving
        - 'minimum-rms' : minimum-RMS-force slaving.

        Defaults to 'zero-force'.

    Returns
    -------
    K : dict[str, MatrixLike]
        Sub-matrix K_mm.
    """
    # float64: minimum-rms inverts K_bs^T K_bs + K_ss^T K_ss, whose condition number is the square
    # of K's one; with a float32 feed-forward matrix the slave commands lose up to a few % accuracy
    K = _xp.asarray(ffwd, dtype=_np.float64)

    if method == "zero-force":
        nK = {
            "mm": K[_xp.ix_(masterIds, masterIds)],
            "ms": K[_xp.ix_(masterIds, slave_ids)],
            "sm": K[_xp.ix_(slave_ids, masterIds)],
            "ss": K[_xp.ix_(slave_ids, slave_ids)],
        }
    elif method == "minimum-rms":
        nK = {
            "ii": K[_xp.ix_(masterIds, masterIds)],
            "ib": K[_xp.ix_(masterIds, border_ids)],
            "is": K[_xp.ix_(masterIds, slave_ids)],
            "bi": K[_xp.ix_(border_ids, masterIds)],
            "bb": K[_xp.ix_(border_ids, border_ids)],
            "bs": K[_xp.ix_(border_ids, slave_ids)],
            "si": K[_xp.ix_(slave_ids, masterIds)],
            "sb": K[_xp.ix_(slave_ids, border_ids)],
            "ss": K[_xp.ix_(slave_ids, slave_ids)],
        }

    return nK
