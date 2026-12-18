"""
Slaving — actuator-slaving command redistribution
==================================================

Functions for computing slaved command vectors and interaction matrices.
When a deformable mirror has slaved actuators (actuators that are not
driven independently), these utilities redistribute a command from the
non-slave actuators to the full actuator set, following either the
zero-force or the minimum-RMS-force rule.

Actuator roles
--------------
- slaves ``s`` (``slave_ids``): the slaved actuators.
- border ``b`` (``border_ids``): non-slave actuators next to the slaves. They
  are used only by the minimum-RMS-force method.
- interior ``i`` (``interior_ids``): non-slave, non-border actuators.
- masters ``m`` (``master_ids``): ALL the non-slave actuators, i.e. interior
  and border. With ``n_acts`` actuators, ``n_m = n_acts - n_s``.

The slaving rule is the matrix ``Q`` of shape ``(n_s, n_m)``, always
master-to-slave: ``c[s] = Q @ c[m]``. The expansion matrix ``E``, of shape
``(n_m, n_acts)``, maps master commands to full commands: ``c = c_m @ E``.
Command matrices have one command per COLUMN, shape ``(n_acts, n_cmds)``.

"""

import xupy as _xp
import numpy as _np
from opticalib.core import _types as _ot
from opticalib.core import exceptions as _oe

_METHODS = ("zero-force", "minimum-rms")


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

        - n_acts : Total number of actuators.
        - slave_ids : List of indices of the slaved actuators.
        - ff : Feed-Forward matrix of the deformable mirror (``None`` is rejected).

        Optionally ``border_ids``, used by the minimum-RMS-force method.
    cmd : opticalib.ArrayLike
        Command vector, of shape (n_acts,). The slave entries are overwritten.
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
    slaved_cmd : numpy.ndarray
        The recomputed command with slaved actuators following the specified method.

    Raises
    ------
    DeviceAttributeError
        If the deformable mirror has no slave actuators, or its `.ff` attribute
        is missing or None (no feed-forward matrix).
    ValueError
        If an unknown slaving method is specified, or the actuator ids are invalid.
    """
    _check_method(method)
    sid, bid, iid, mid = _get_act_roles(dm)
    _require_slaves(dm, sid)
    ff = _get_ff(dm)

    command = _xp.asarray(cmd, dtype=_np.float64)

    if method == "zero-force":
        return zero_force_slaving(command, ff, sid, mid)
    else:
        return minimum_rms_slaving(command, ff, sid, bid, iid)


def compute_slaved_command_matrix(
    dm: _ot.DeformableMirrorDevice,
    CM: _ot.MatrixLike, 
    method: str = "zero-force"
) -> _ot.MatrixLike:
    """
    Compute a new command matrix taking into account slaved actuators.

    The slave rows of every command are overwritten as ``c[s] = Q @ c[m]``.
    This is fine for open-loop command sequences; for modal/KL control build
    the modes on the slaved interaction matrix instead.

    Parameters
    ----------
    dm : DeformableMirrorDevice
        Deformable mirror object with slaved actuators.
    CM : MatrixLike
        Original command matrix, of shape (n_acts, n_cmds), one command per column.
    method : str, optional
        Method to compute the master-to-slave matrix. Options are:

        - 'zero-force' : zero-force slaving, in which the slave actuators are
            commanded a position which needs zero force to be used (may require
            nearby actuators to apply more force)
        - 'minimum-rms' : minimum-RMS-force slaving, in which the slave actuators
            are set to minimize the overall force of nearby actuators.

    Returns
    -------
    CMs : MatrixLike
        New command matrix with slaved actuators taken into account, same shape
        as the input.

    Raises
    ------
    DeviceAttributeError
        If the deformable mirror has no slave actuators, or its `.ff` attribute
        is missing or None.
    ValueError
        If an unknown slaving method is specified, or the actuator ids are invalid.
    """
    _check_method(method)
    sid, bid, _, mid = _get_act_roles(dm)
    _require_slaves(dm, sid)
    Q = get_slaving_matrix(method, _get_ff(dm), sid, mid, bid)
    C = _xp.asarray(CM, dtype=_np.float64)
    C[sid, :] = Q @ C[mid, :]
    return _xp.asnumpy(C)


def compute_slaved_iff(
    dm: _ot.DeformableMirrorDevice,
    method: str,
    *,
    im_zonal: _ot.IMData = None,
    im_modal: _ot.IMData = None,
    cmd_mat: _ot.MatrixLike = None,
    full_matrix: bool = False,
) -> _ot.MatrixLike:
    """
    Compute a new influence function matrix taking into account slaved actuators.

    Parameters
    ----------
    dm : opticalib.DeformableMirror
        Deformable mirror object with slaved actuators.
    method : str, optional
        Method to compute the master-to-slave matrix. Options are:

        - None: no slaving; returns only the rows of the master (non-slave)
            actuators of the zonal IM.
        - 'zero-force' : zero-force slaving, in which the slave actuators are
            commanded a position which needs zero force to be used (may require
            nearby actuators to apply more force)
        - 'minimum-rms' : minimum-RMS-force slaving, in which the slave actuators
            are set to minimize the overall force of nearby actuators.
    im_zonal : opticalib.MatrixLike, optional
        Original ZONAL interaction matrix, of shape (n_acts, n_valid).
    im_modal : opticalib.MatrixLike, optional
        Original MODAL interaction matrix. If passed instead of the zonal one, it
        is projected into the zonal basis with `project_im_into_zonal_im`, using
        `cmd_mat` if given, otherwise the DM's Feed-Forward matrix. The latter
        is valid only if exactly the feed-forward eigenmodes, in SVD order and
        sign, were calibrated.
    cmd_mat : opticalib.MatrixLike, optional
        Command matrix, shape (n_acts, n_modes), used to convert the input modal
        iffs into zonal one.
    full_matrix : bool, optional
        If True, returns the full matrix including slave actuators, using the 
        expansion matrix though ``get_expansion_matrix``. Otherwise, only the 
        master actuators are returned.

    Returns
    -------
    IM : opticalib.MatrixLike
        New interaction matrix, of shape ``(n_masters, n_valid)``, or 
        ``(n_acts, n_valid)`` if `full_matrix` is True.

    Raises
    ------
    ValueError
        If neither a zonal nor a modal interaction matrix is provided, if the
        zonal IM does not have one row per actuator, or if the method is unknown.
    DeviceAttributeError
        If the IM is modal, `cmd_mat` is not given and the DM has no feed-forward
        matrix; or if slaving is requested and the DM has no slave actuators.
    """
    if im_zonal is not None:
        zim = _xp.asnumpy(_xp.asarray(im_zonal))
    elif im_modal is not None:
        if cmd_mat is not None:
            zim = project_im_into_zonal_im(im_modal, CM=cmd_mat)
        else:
            print(
                "WARNING: no command matrix provided for the `im_modal`. Using "
                "DM feed-forward matrix, which is valid only for IFFs calibrated"
                "on mirror modes."
            )
            zim = project_im_into_zonal_im(im_modal, FFWD=_get_ff(dm))
    else:
        raise ValueError("Either a zonal or modal interaction matrix must be provided.")

    nIM = _compute_slaved_matrix(dm, zim, method=method)

    if full_matrix:
        E = _xp.asarray(get_expansion_matrix(dm, method=method), dtype=_xp.float64)
        EEt = E @ E.T
        Ep = _xp.linalg.solve(EEt, E).T
        nIM = Ep @ nIM

    return _xp.asnumpy(nIM)


def compute_slaved_rm(
    dm: _ot.DeformableMirrorDevice,
    method: str,
    rm: _ot.RMData,
    *,
    full_matrix: bool = False,
) -> _ot.MatrixLike:
    """
    Compute a new influence function matrix taking into account slaved actuators.

    Parameters
    ----------
    dm : opticalib.DeformableMirror
        Deformable mirror object with slaved actuators.
    method : str, optional
        Method to compute the master-to-slave matrix. Options are:

        - None: no slaving; returns only the rows of the master (non-slave)
            actuators of the zonal IM.
        - 'zero-force' : zero-force slaving, in which the slave actuators are
            commanded a position which needs zero force to be used (may require
            nearby actuators to apply more force)
        - 'minimum-rms' : minimum-RMS-force slaving, in which the slave actuators
            are set to minimize the overall force of nearby actuators.
    rm : RMData
        Original ZONAL interaction matrix, of shape (n_valid, n_acts).
    full_matrix : bool, optional
        If True, returns the full matrix including slave actuators, using the 
        expansion matrix though ``get_expansion_matrix``. Otherwise, only the 
        master actuators are returned.

    Returns
    -------
    RM : RMData
        New interaction matrix, of shape ``(n_valid, n_master)``, or 
        ``(n_valid, n_acts)`` if `full_matrix` is True.

    Raises
    ------
    ValueError
        If neither a zonal nor a modal interaction matrix is provided, if the
        zonal IM does not have one row per actuator, or if the method is unknown.
    DeviceAttributeError
        If the IM is modal, `cmd_mat` is not given and the DM has no feed-forward
        matrix; or if slaving is requested and the DM has no slave actuators.
    """
    nRM = _compute_slaved_matrix(dm, rm.T, method=method).T

    if full_matrix:
        E = _xp.asarray(get_expansion_matrix(dm, method=method), dtype=_xp.float64)
        nRM = nRM @ E

    return _xp.asnumpy(nRM)


def project_im_into_zonal_im(
    im: _ot.MatrixLike,
    *,
    CM: _ot.MatrixLike | None = None,
    FFWD: _ot.MatrixLike | None = None,
) -> _ot.MatrixLike:
    """
    Project a modal interaction matrix into a zonal one, using either the
    command matrix CM used for the calibration, or the DM's Feed-Forward matrix.

    Parameters
    ----------
    im : MatrixLike
        Interaction matrix produced by the command matrix CM or by the
        Feed-Forward eigenmodes, to project into a Zonal IM.
    CM : MatrixLike, optional
        Command matrix used for the calibration, of shape (n_acts, n_modes),
        one command per column, so that ``im = CM.T @ ZIM`` and
        ``ZIM = pinv(CM.T) @ im``. The result is exact only for a full-rank
        square CM; with ``n_modes < n_acts`` it is the minimum-norm estimate.
    FFWD : MatrixLike, optional
        Feed-Forward matrix of the deformable mirror. The modes are taken as the
        SVD eigenmodes of FFWD: valid only if exactly those modes, with the same
        order and sign, were calibrated (this may differ across numpy/GPU or
        float32/float64).

    Returns
    -------
    ZIM : MatrixLike
        Zonal interaction matrix.

    Raises
    ------
    ValueError
        If neither CM nor FFWD is provided, or if CM and im are not compatible.
    """
    im = _xp.asarray(im, dtype=_xp.float64)

    if CM is not None:
        cm = _xp.asarray(CM, dtype=_xp.float64)
        if cm.shape[1] != im.shape[0]:
            raise ValueError(
                f"CM has {cm.shape[1]} modes (columns) but im has {im.shape[0]} rows."
            )
        return _xp.asnumpy(_xp.linalg.pinv(cm.T) @ im)

    if FFWD is None:
        raise ValueError("Either CM or FFWD must be provided.")

    ff = _xp.asarray(FFWD, dtype=_xp.float64)
    _, _, vt = _xp.linalg.svd(ff)
    return _xp.asnumpy(vt.T @ im)


def get_slaving_matrix(
    method: str,
    FF: _ot.MatrixLike,
    slave_ids: _ot.ArrayLike,
    master_ids: _ot.ArrayLike,
    border_ids: _ot.ArrayLike | None = None,
) -> _ot.MatrixLike:
    """
    Compute the master-to-slave matrix ``Q`` according to the specified method,
    such that ``c[s] = Q @ c[m]``.

    With the feed-forward (stiffness) matrix ``K`` split in blocks by slaves
    ``s``, masters ``m`` and border ``b`` (a subset of the masters):

    - zero-force: the slaves are set to the positions requiring zero force,
      :math:`K_{ss} c_s + K_{sm} c_m = 0`, so

      .. math::
          Q = -K_{ss}^{-1} K_{sm}

    - minimum-rms: the slaves are set to minimize the overall force applied by
      the joint set of border and slave actuators, so that the slaves help the
      border actuators in holding their positions, reducing their peak force:

      .. math::
          Q = -(K_{bs}^T K_{bs} + K_{ss}^T K_{ss})^{-1}
          (K_{bs}^T K_{bi} + K_{ss}^T K_{si} \\quad K_{bs}^T K_{bb} + K_{ss}^T K_{sb})

      This is computed as the least-squares solution on the stacked blocks
      :math:`[K_{bs}; K_{ss}]`, :math:`[K_{bm}; K_{sm}]`, which avoids squaring
      the condition number. With an empty border it reduces to zero-force.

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
    master_ids : ArrayLike
        Indices of ALL the non-slave actuators (interior and border).
    border_ids : ArrayLike, optional
        Indices of the border actuators, used only by minimum-RMS-force slaving.
        If None, all the masters are used as border.

    Returns
    -------
    Qs : MatrixLike
        Master-to-slave matrix, of shape (n_slave, n_master).
    Qi : MatrixLike, optional
        Interior master-to-slave matrix, of shape (n_slave, n_interior),
        only for minimum-RMS-force slaving.
    Qb : MatrixLike, optional
        Border master-to-slave matrix, of shape (n_slave, n_border), only for
        minimum-RMS-force slaving.

    Raises
    ------
    ValueError
        If an unknown slaving method is specified.

    Notes
    -----
    For minimum-RMS-force slaving, the returned Q0, Qi, Qb satisfy
    :math:`p_s = Q_s p_m \\equiv Q_0 (Q_i c_i + Q_b c_b)`.

    Acknowledgements
    ----------------
    Method from <a href="https://arxiv.org/abs/2101.04801"> Riccardi,A.; 2021 (arXiv:2101.04801)</a>
    """
    _check_method(method)

    ss = _np.asarray(slave_ids, dtype=int)
    ii = _np.asarray(master_ids, dtype=int)
    bb = ii if border_ids is None else _np.asarray(border_ids, dtype=int)

    K = _get_decomposed_ffwd(FF, ss, bb, ii, method)

    if method == "zero-force":
        return -_xp.linalg.solve(K["ss"], K["sm"])

    Qs = -_xp.linalg.pinv(K["bs"].T @ K["bs"] + K["ss"].T @ K["ss"])

    Qi = K["bs"].T @ K["bi"] + K["ss"].T @ K["si"]
    Qb = K["bs"].T @ K["bb"] + K["ss"].T @ K["sb"]

    return Qs, Qi, Qb


def get_expansion_matrix(
    dm: _ot.DeformableMirrorDevice,
    method: str | None = None,
) -> _ot.MatrixLike:
    """
    Compute the expansion matrix ``E``, such that the full command is
    ``c = c_m @ E``, in the original actuator order.

    Parameters
    ----------
    dm : DeformableMirrorDevice
        Deformable mirror device.
    Q : MatrixLike, optional
        Master-to-slave matrix, of shape (n_s, n_m). If not provided, it is
        computed using `method`.
    method : str, optional
        Method to compute Q if it is not provided. Options are 'zero-force'
        and 'minimum-rms'.

    Returns
    -------
    E : MatrixLike
        Expansion matrix, of shape (n_m, n_acts), where n_m is the number of
        master (non-slave) actuators and n_acts the total number of actuators.

    Raises
    ------
    ValueError
        If Q is not given and `method` is missing or unknown, if Q has the
        wrong shape, or if the actuator ids are invalid.
    DeviceAttributeError
        If the deformable mirror has no slave actuators, or if Q is not given and
        its `.ff` attribute is missing or None.
    """
    ss, bb, ii, mm = _get_act_roles(dm)
    _require_slaves(dm, ss)

    if method == "zero-force":
        Q = get_slaving_matrix(method, _get_ff(dm), ss, mm)
    elif method == "minimum-rms":
        Qs, Qi, Qb = get_slaving_matrix(method, _get_ff(dm), ss, ii, bb)
        Q = Qs @ _xp.concat([Qi, Qb], axis=1)
    else:
        raise ValueError(f"Unknown method: {method}")

    Q = _xp.asnumpy(Q)
    if Q.shape != (len(ss), len(mm)):
        raise ValueError(
            f"Q has shape {Q.shape}, expected (n_s, n_m) = {(len(ss), len(mm))}."
        )

    E = _np.zeros((len(mm), dm.n_acts))
    E[:, mm] = _np.eye(len(mm))
    E[:, ss] = Q.T

    return E


def zero_force_slaving(
    cmd: _ot.ArrayLike,
    ffwd: _ot.MatrixLike,
    slave_ids: _ot.ArrayLike,
    master_ids: _ot.ArrayLike,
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
    cmd : ArrayLike
        Command vector for master actuators.
    ffwd : MatrixLike
        Feed-Forward matrix of the deformable mirror.
    slave_ids : ArrayLike
        Indices of the slave actuators.
    master_ids : ArrayLike
        Indices of the master actuators.

    Returns
    -------
    slaved_cmd : ArrayLike
        Command vector including slaved actuators.

    Acknowledgements
    ----------------
    Method from <a href="https://arxiv.org/abs/2101.04801"> Riccardi,A.; 2021 (arXiv:2101.04801)</a>
    """
    cmd = _xp.asarray(cmd)

    Qs = get_slaving_matrix("zero-force", ffwd, slave_ids, master_ids)

    cmd[slave_ids] = Qs @ cmd[master_ids]
    return _xp.asnumpy(cmd)


def minimum_rms_slaving(
    cmd: _ot.ArrayLike,
    ffwd: _ot.MatrixLike,
    slave_ids: _ot.ArrayLike,
    border_ids: _ot.ArrayLike,
    master_ids: _ot.ArrayLike,
) -> _ot.ArrayLike:
    """
    Computes the slave-to-master matrix using the minimum-RMS-force method,
    and updates the command vector accordingly.

    With this method, the actuators are deviden in three groups:

    - slave actuators: actuators that are slaved (`s`)
    - border actuators: master actuators in a given area surrounding the border between master and slaved actuators (`b`)
    - master actuators: The rest of the interior-master actuator (`i`)

    The minimum-RMS-force method sets the slave actuators to positions that minimize
    the overall force applied by the joint set of slaved and border actuators.
    In this way the slaved actuators can drive forces helping the border actuators in keeping
    their commanded positions, but reducing their peak force.

    The feed-forward matrix can be rewritten as:

    .. math::
        K = \\begin{pmatrix} K_{ii} & K_{ib} & K_{is} \\\\ K_{bi} & K_{bb} & K_{bs} \\\\ K_{si} & K_{sb} & K_{ss} \\end{pmatrix}

    and the slaved command is computed as:

    .. math::
        c_s = Q_0 (Q_i c_i + Q_b c_b)

    that is

    .. math::
        c_s = - (K^T_{bs}K_{bs} + K_{ss}K_{ss})^{-1} \\big[(K^T_{bs}K_{bi} + K^T_{ss}K_{si})c_i + (K^T_{bs}K_{bb} + K^T_{ss}K_{sb})c_b\\big]

    cmd : ArrayLike
        Command vector to recompute.
    ffwd : MatrixLike
        Feed-Forward matrix of the deformable mirror.
    slave_ids : ArrayLike
        Indices of the slave actuators.
    border_ids : ArrayLike
        Indices of the border actuators.
    master_ids : ArrayLike
        Indices of the master actuators.

    Returns
    -------
    slaved_cmd : ArrayLike
        Command vector including slaved actuators.

    Acknowledgements
    ----------------
    Method from <a href="https://arxiv.org/abs/2101.04801"> Riccardi,A.; 2021 (arXiv:2101.04801)</a>
    """
    cmd = _xp.asarray(cmd)

    Qs, Qi, Qb = get_slaving_matrix(
        "minimum-rms", ffwd, slave_ids, master_ids, border_ids
    )

    ci = Qi @ cmd[master_ids]
    cb = Qb @ cmd[border_ids]
    n = 2 if _np.all(master_ids == border_ids) else 1

    cmd[slave_ids] = Qs @ (ci + cb) / n

    return _xp.asnumpy(cmd)


def _check_method(method: str) -> None:
    """
    Validate the slaving method name.

    Parameters
    ----------
    method : str
        Slaving method.

    Raises
    ------
    ValueError
        If the method is unknown.
    """
    if method not in _METHODS:
        raise ValueError(
            f"Unknown slaving method '{method}'. "
            "Available methods are 'zero-force' and 'minimum-rms'."
        )


def _get_ff(dm: _ot.DeformableMirrorDevice) -> _ot.MatrixLike:
    """
    Get the feed-forward matrix of the deformable mirror as float64.

    Parameters
    ----------
    dm : opticalib.DeformableMirrorDevice
        Deformable mirror device.

    Returns
    -------
    ff : MatrixLike
        Feed-forward matrix, of shape (n_acts, n_acts).

    Raises
    ------
    DeviceAttributeError
        If the DM has no ``ff`` attribute, or it is None.
    """
    if getattr(dm, "ff", None) is None:
        raise _oe.DeviceAttributeError(
            f"Feed-Forward matrix not available in {dm.__class__.__name__}."
        )
    return _xp.asarray(dm.ff, dtype=_xp.float64)


def _require_slaves(dm: _ot.DeformableMirrorDevice, sid: _np.ndarray) -> None:
    """
    Check that the deformable mirror has at least one slave actuator.

    Parameters
    ----------
    dm : opticalib.DeformableMirrorDevice
        Deformable mirror device.
    sid : ndarray
        Indices of the slave actuators.

    Raises
    ------
    DeviceAttributeError
        If there are no slave actuators.
    """
    if len(sid) == 0:
        raise _oe.DeviceAttributeError(
            f"No slave actuators defined in {dm.__class__.__name__}."
        )


def _check_ids(ids: _np.ndarray, n_acts: int, name: str) -> None:
    """
    Validate a set of actuator indices.

    Parameters
    ----------
    ids : ndarray
        Actuator indices.
    n_acts : int
        Total number of actuators.
    name : str
        Name of the id set, used in error messages.

    Raises
    ------
    ValueError
        If an index is outside ``[0, n_acts)`` or an index is repeated.
    """
    if ids.size and (ids.min() < 0 or ids.max() >= n_acts):
        raise ValueError(f"{name} must be within [0, {n_acts}), got {ids.tolist()}.")
    if _np.unique(ids).size != ids.size:
        raise ValueError(f"{name} contains duplicate indices: {ids.tolist()}.")


def _get_act_roles(
    dm: _ot.DeformableMirrorDevice,
) -> tuple[_np.ndarray, _np.ndarray, _np.ndarray, _np.ndarray]:
    """
    Get the roles of actuators in the deformable mirror.

    Parameters
    ----------
    dm : opticalib.DeformableMirrorDevice
        Deformable mirror device. Must have ``n_acts`` and ``slave_ids``; the
        optional ``border_ids`` defaults to None.

    Returns
    -------
    sid : ndarray
        Indices of the slave actuators.
    bid : ndarray
        Indices of the border actuators. If the DM has ``border_ids`` equal to
        None, all the masters are used as border.
    iid : ndarray
        Indices of the interior actuators (non-slave, non-border).
    mid : ndarray
        Indices of all the master (non-slave) actuators.

    Raises
    ------
    ValueError
        If the slave or border ids are outside ``[0, n_acts)`` or repeated, or
        if some actuators are both border and slaves.
    """
    sid = _np.array(sorted(dm.slave_ids), dtype=int)
    _check_ids(sid, dm.n_acts, "slave_ids")
    mid = _np.setdiff1d(_np.arange(dm.n_acts), sid)

    border = getattr(dm, "border_ids", None)
    if border is None:
        bid = mid.copy()
    else:
        bid = _np.array(sorted(border), dtype=int)
        _check_ids(bid, dm.n_acts, "border_ids")
        if _np.intersect1d(bid, sid).size:
            raise ValueError("Border actuators cannot also be slave actuators.")

    iid = _np.setdiff1d(mid, bid)
    return sid, bid, iid, mid


def _compute_slaved_matrix(
    dm: _ot.DeformableMirrorDevice,
    M: _ot.MatrixLike,
    method: str = "zero-force",
) -> _ot.MatrixLike:
    """
    Compute a new matrix taking into account slaved actuators.

    Computes ``M[m] + Q.T @ M[s]``, i.e. ``E @ M``. It works on 2D matrices with
    one row per actuator: the zonal interaction matrix (n_acts, n_valid) and
    the IFF flattened to (n_acts, n_pix). It is NOT the slaved stiffness of the
    feed-forward matrix, which would be ``E K E.T``.

    Parameters
    ----------
    dm : opticalib.DeformableMirror
        Deformable mirror object with slaved actuators. Must have ``n_acts``,
        ``slave_ids`` and ``ff`` (feed-forward matrix, not None); ``border_ids``
        is optional and used by the minimum-RMS-force method.
    M : opticalib.MatrixLike
        Original matrix to be slaved, of shape (n_acts, ncols).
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
        New matrix with slaved actuators taken into account, of shape (n_m, ncols).

    Raises
    ------
    ValueError
        If an unknown slaving method is specified, or the actuator ids are invalid.
    DeviceAttributeError
        If the deformable mirror has no slave actuators, or its `.ff` attribute
        is missing or None.
    """
    _check_method(method)
    m = _xp.asarray(M)
    ss, bb, ii, mm = _get_act_roles(dm)
    _require_slaves(dm, SystemError)

    Q = get_slaving_matrix(method, _get_ff(dm), ss, ii, bb)
    if method == "minimum-rms":
        Qs, Qi, Qb = Q
        Q = Qs @ _xp.concat([Qi, Qb], axis=1)

    nM = m[mm, :] + Q.T @ m[ss, :]

    return nM


def _get_decomposed_ffwd(
    ffwd: _ot.MatrixLike,
    ss: _ot.ArrayLike,
    bb: _ot.ArrayLike,
    ii: _ot.ArrayLike = None,
    method: str = "zero-force",
) -> dict[str, _ot.MatrixLike]:
    """
    Decomposes the feed-forward matrix into its sub-matrices
    according to the slave, border and master actuator indices.

    Parameters
    ----------
    ffwd : MatrixLike
        Feed-Forward matrix of the deformable mirror.
    ss : ArrayLike
        Indices of the slave actuators.
    bb : ArrayLike
        Indices of the border actuators.
    ii : ArrayLike, optional
        Indices of the interior-master actuators.
    method : str, optional
        Method to compute the master-to-slave matrix. Options are:

        - 'zero-force' : zero-force slaving
        - 'minimum-rms' : minimum-RMS-force slaving.

        Defaults to 'zero-force'.

    Return
    ------
    K : dict[str, MatrixLike]
        Sub-matrix K_mm.
    """
    # float64: minimum-rms inverts K_bs^T K_bs + K_ss^T K_ss, whose condition
    # number is the square of K's one; with a float32 feed-forward matrix the
    # slave commands lose up to a few % accuracy
    K = _xp.asarray(ffwd, dtype=_np.float64)

    if method == "zero-force":
        mm = _np.unique(_np.concat([ii, bb]))
        nK = {
            "mm": K[_xp.ix_(mm, mm)],
            "ms": K[_xp.ix_(mm, ss)],
            "sm": K[_xp.ix_(ss, mm)],
            "ss": K[_xp.ix_(ss, ss)],
        }

    elif method == "minimum-rms":
        nK = {
            "ii": K[_xp.ix_(ii, ii)],
            "ib": K[_xp.ix_(ii, bb)],
            "is": K[_xp.ix_(ii, ss)],
            "bi": K[_xp.ix_(bb, ii)],
            "bb": K[_xp.ix_(bb, bb)],
            "bs": K[_xp.ix_(bb, ss)],
            "si": K[_xp.ix_(ss, ii)],
            "sb": K[_xp.ix_(ss, bb)],
            "ss": K[_xp.ix_(ss, ss)],
        }

    return nK
