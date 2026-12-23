"""
Influence-function processing — push-pull reduction and cube assembly
=====================================================================

Processes the raw frames acquired during an influence-function
calibration: push-pull subtraction, piston removal, modal filtering,
amplitude extraction, and cube assembly.  The main entry point is
:func:`process`, keyed by tracking number.

"""

import os as _os
import numpy as _np
import shutil as _sh
import configparser as _cp
from tqdm import tqdm as _tqdm
from ..core import config as _rif
from ..core import fitsarray as _fa
from ..core.root import folders as _fn
from opticalib.core import _types as _ot
from ..analyzer import image_processing as _ip
from concurrent.futures import ThreadPoolExecutor as _tpe
from ..ground import modal_decomposer as _zern, osutils as _osu, roi as _roi
from ..core.decorators import expand_list_arguments as _expand_list_arguments

_config = _cp.ConfigParser()
_IFFOLD = _fn.IFFUNCTIONS_ROOT_FOLDER
_IMFOLD = _fn.INTMAT_ROOT_FOLDER
_frameCenter = [200, 200]

_MODES_FILE = "modes_list.fits"
_MATRIX_FILE = "cmd_matrix.fits"
_AMP_FILE = "amplitude.fits"
_TEMPLATE_FILE = "template.fits"
_REGACTS_FILE = "registration_modes.fits"
_INDEXLIST_FILE = "index_list.fits"
_CUBE_FILE = "IMCube.fits"
_COORD_FILE = ""  # TODO


@_expand_list_arguments(["tn"])
def process(
    tn: str | list[str],
    register: bool = False,
    save: bool = False,
    rebin: int = 1,
    *,
    normalization: _ot.Number | bool = True,
    trigger_roi: int | None = None,
    nworkers: int = 2,
    nmode_prefetch: int = 1,
) -> None:
    """
    High level function with processes the data contained in the given tracking
    number OPDimages folder, performing the differential algorithm and saving
    the final cube.

    Parameters
    ----------
    tn : str | list of str
        (List of) Tracking number of the data in the OPDImages folder.
    register : bool, optional
        Parameter which enables the registration option. The default is False.
    save : bool, optional
        If True, the final cube is saved into the INTMatrices/tn folder. The
        default is False.
    rebin : int, optional
        Rebinning factor to apply to the images before stacking them into the
        cube. The default is 1, which means no rebinning.
    normalization : number or bool or str, optional
        Normalization to apply to the processed final images.
        - If a number is provided, it is used as a scaling factor.
        - If True, automatic normalization is applied.
        - If False, no normalization is applied.

        The default is True, which defaults to the normalization factor:

        ..math::
            \text{norm_{i}} = 2\\,max(T-1,1) \\cdot A_i

        where
        - T is the number of frames in the push-pull template sequence.
        - A_i is the amplitude of the i-th mode.
        - norm_i is the corresponding normalization factor for the i-th mode.
    trigger_roi : int, optional
        If not None, it defines the roi to which the trigger mode is applied
        at the start of the sequence. The default is None.
    nworkers : int, optional
        Number of workers (threads) to use for the processing. A higher value
        will assign more threads for the parallel modes prefetching.

        The default is 2.
    nmode_prefetch : int, optional
        Number of modes to prefetch during the processing.

        The default is 1.
    """
    info = _get_acq_par(tn)
    if not info["FILES"]["modes_list"].dtype.type is _np.int_:
        info["FILES"]["modes_list"] = info["FILES"]["modes_list"].astype(int)

    info.update(_get_acq_info(tn))

    new_fold = _os.path.join(_IMFOLD, tn)
    if not _os.path.exists(new_fold):
        _os.mkdir(new_fold)

    trigFrame = get_trigger_frame(tn, roi=trigger_roi)
    info["trigFrame"] = trigFrame

    _check_information_consistency(info)

    regMat = get_reg_file_matrix(tn, info)
    modesMat = get_iff_file_matrix(tn, info)

    modesMat = _modes_matrix_reorganization(modesMat, info)
    # At this point, the ``modesMat`` is reordered as 0,1,..,M-1, where M is
    # the number of modes, and is of shape (N, M, T), where: N is the number of
    # template realizations, and T is the push-pull template sequence.

    iff_redux(
        tn=tn,
        fileMat=modesMat,
        ampVect=info["IFFUNC"]["amplitude"],
        modeList=info["IFFUNC"]["modes_list"],
        template=info["FILES"]["template"],
        n_repetitions=info["FILES"]["n_repetitions"],
        normalization=normalization,
        io_workers=nworkers,
        prefetch=nmode_prefetch,
    )
    if register and not len(regMat) == 0:
        actImgList = registration_redux(tn, regMat)
        dx = find_frame_offset(tn, actImgList, info["FILES"]["registration_modes"])
    else:
        dx = register
    if save:
        save_cube(tn, rebin=rebin, register=dx)


@_expand_list_arguments(["tn", "active_roi", "reference_roi"])
def piston_process(
    tn: str | list[str],
    active_roi: int | list[int],
    reference_roi: int | list[int],
    *,
    pist_algorithm: str = "zernike",
    tilt_detrend: bool = True,
    roinull: bool = True,
    unwrap_args: dict[str, _ot.Any] | None = None,
    smart_unwrap: float = 0.,
    register: bool = False,
    rebin: int = 1,
    trigger_roi: int | None = None,
    save: bool = False,
) -> None:
    """
    Process the data for a given tracking number using a piston-based
    algorithm to unwrap the influence functions from phase ambiguity.

    Parameters
    ----------
    tn : str | list of str
        Tracking number(s) of the data to be processed.
    active_roi : int | list of int
        The index or ID of the active ROI (the area being acted upon).
    reference_roi : int | list of int
        The index or ID of the reference ROI used for calculation.
    pist_algorithm : str, optional
        The algorithm used for piston calculation ('average' or 'zernike').
        Default is 'zernike'.
    tilt_detrend : bool, optional
        Whether to perform tilt detrending on the active ROI. Default is True.
    roinull : bool, optional
        If True, sets the pixels outside the active ROI to zero.
        Default is True.
    unwrap_args : dict of str to any, optional
        Additional arguments for the unwrapping process, such as 'expected_piston',
        'wavelength', and 'period'. Default is None.
    smart_unwrap : float, optional
        If a value different from 0 is passed, enables smart unwrapping using the
        passed value as the scaling factor for the amplitude for smart unwrapping.

        Example:

        ```python
        smart_unwrap = 0.5
        smart_unwrap_amplitude = ampVect[j] * 0.5
        ```

        Default is 0.
    register : bool, optional
        Whether to perform registration on the data. Default is False.
    rebin : int, optional
        The factor by which to rebin the images before saving. Default is 1.
    trigger_roi : int, optional
        The size of the square ROI used for the registration algorithm.
        Default is None.
    save : bool, optional
        If True, saves the processed results to the INTMatrices folder.
        Default is False.

    Returns
    -------
    None
    """
    unwrap_args = unwrap_args or {}

    exp_pist = unwrap_args.get("expected_piston", None)
    wvl = unwrap_args.get("wavelength", 632.8e-9 / 2)
    period = unwrap_args.get("period", 2)

    info = _get_acq_par(tn)
    if not info["FILES"]["modes_list"].dtype.type is _np.int_:
        info["FILES"]["modes_list"] = info["FILES"]["modes_list"].astype(int)

    info.update(_get_acq_info(tn))

    fold = _os.path.join(_IFFOLD, tn)
    if not _os.path.exists(fold):
        _os.mkdir(fold)

    trigFrame = get_trigger_frame(tn, roi=trigger_roi)
    info["trigFrame"] = trigFrame

    _check_information_consistency(info)

    modesMat = _modes_matrix_reorganization(get_iff_file_matrix(tn, info), info)[
        0
    ]  # (M, T)

    M = len(info["IFFUNC"]["modes_list"])
    T = len(info["FILES"]["template"])
    modeList = info["FILES"]["modes_list"]
    ampVect = info["FILES"]["amplitude"]

    img0 = _osu.read_phasemap(modesMat[0, 0])
    zfit = _zern.ZernikeFitter(img0)

    for j in _tqdm(
        range(M), desc="Processing...", total=M, unit="piston modes", ncols=97
    ):
        runnimglist = []
        suamp = ampVect[j] * smart_unwrap

        for i in range(1, T):
            img1 = _osu.read_phasemap(modesMat[j, i])
            master_mask = _np.logical_or(img0.mask, img1.mask)
            dimg = _np.power(-1, i + 1) * (img0 - img1)
            rois = _roi.roi_generator(dimg)

            match pist_algorithm:
                case "average":
                    r1 = _np.mean(dimg[rois[reference_roi] == 0])

                case "zernike":
                    r1 = zfit.fit_on_roi(dimg, [1, 2, 3], "local")[reference_roi, 0]

                case _:
                    raise ValueError(
                        f"Unknown piston estimation algorithm: {pist_algorithm}"
                    )

            if tilt_detrend == True:
                dimg = _ip.image_tilt_detrend(dimg, active_roi=active_roi)

            dimg0 = _ip.unwrap_image(
                _np.ma.masked_array(dimg.data, mask=rois[active_roi]) - r1,
                expected_piston=exp_pist,
                wavelength=wvl,
                period=period,
            )
            dimg0 = _np.ma.masked_array(dimg0.data, mask=master_mask)

            if roinull:
                dimg0.data[rois[active_roi] == 1] = 0

            runnimglist.append(dimg0)
            img0 = img1

        avgimg = _np.ma.average(runnimglist, axis=0)
        avgimg += suamp
        iffimg = _ip.unwrap_image(
            image=avgimg,
            expected_piston=exp_pist,
            wavelength=wvl,
            period=period,
        )
        iffimg -= suamp
        iffimg /= ampVect[j]*2

        img_name = _os.path.join(fold, f"mode_{int(modeList[j]):05d}.fits")
        header = {
            "MODEID": (int(modeList[j]), "mode id"),
            "AMP": (float(ampVect[j]), "mode amplitude"),
            "TEMPLATE": (T, "push-pull length"),
            "UNWRAP": (True, "flag for unwrapped image"),
            "SMART": (smart_unwrap, "flag for smart unwrap"),
        }
        _osu.save_fits(img_name, iffimg, overwrite=True, header=header)

    if save:
        save_cube(tn, rebin=rebin, register=register)


@_expand_list_arguments(["tn", "activeRoiID"])
def cube_roi_processing(
    tn: str | list[str],
    activeRoiID: int | list[int],
    fitting_mask: _ot.MaskData = None,
    tt_detrend: bool = False,
    mean_subtraction: bool = False,
    median_subtraction: bool = False,
    roinull: bool = False,
) -> str:
    """
    This function groups together some image manipulations in presence of
    Region Of Interest (ROI). We assume that we have in the image an
    activeRoi, with given I, corresponding to the region of the actuated
    segment; and one or more auxiliaryRois, corresponding to the regions
    of the non-actuated segments, to be used as an optical reference.

    Parameters
    ----------
    tn: str | list of str
        The tracking number of the dataset to be processed.
    activeRoiID: int | list of int
        The ID of the active ROI, corresponding to the actuated segment.
    fitting_mask: MaskData, optional
        Mask to be used for the fitting of the detrend surface. Default is None.
    tt_detrend: bool, optional
        If True, perform a tilt detrend over the activeRoi, using the other detected
        rois as reference.
    mean_subtraction: bool, optional
        If True, perform a mean subtraction over the activeRoi.
    median_subtraction: bool, optional
        If True, removes the median of the active roi from it.
    roinull: bool, optional
        If True, set to zero the pixels outside the activeRoi.

    Returns
    -------
    newtn: str
        The tracking number of the new processed dataset. If a list of TN and
        activeRoiID is passed, then the TN of the stacked cube will be returned.
    """
    save_path, newtn = _osu.create_data_folder(
        basepath=_fn.INTMAT_ROOT_FOLDER, get_tn=True
    )
    load_path = _os.path.join(_fn.INTMAT_ROOT_FOLDER, tn)

    cube = _osu.load_fits(_os.path.join(load_path, _CUBE_FILE)).transpose(2, 0, 1)
    cmdmat = _osu.load_fits(_os.path.join(load_path, _MATRIX_FILE))
    modesvec = _osu.load_fits(_os.path.join(load_path, _MODES_FILE))
    ampvec = _osu.load_fits(_os.path.join(load_path, _AMP_FILE))

    zfitter = _zern.ZernikeFitter(fitting_mask)

    # Main Loop over cube images
    newcube = []
    for v in _tqdm(cube, desc=f"tn: {newtn}", unit="modes", ncols=80):
        activeRoi = _roi.roi_generator(v).pop(activeRoiID)  # type: ignore

        # We do Global ROI Fitting here:
        # Doing Local ROI fitting is equivalent (then right) only when there are
        # two ROIs, which is not the case in general.
        if tt_detrend:
            r2rImage = v.copy()
            r2rImage.mask[activeRoi == 0] = True

            coeffs = zfitter.fit_on_roi(r2rImage, [1, 2, 3], mode="global")
            _, matrix = zfitter.fit(v, [1, 2, 3])
            surf2remove = zfitter.make_surface(
                [1, 2, 3], v, coeffs=coeffs, mat=matrix, mode="full-aperture"
            )

            v -= surf2remove

        # Equivalent to removing own's segment piston.
        if mean_subtraction:
            activeShellImg = v[activeRoi == 0].copy()
            mean2remove = activeShellImg.mean()

            v -= mean2remove

        if median_subtraction:
            activeShellImg = v[activeRoi == 0].copy()
            med2remove = _np.median(activeShellImg)

            v -= med2remove

        # Setting to zero the non active ROIs
        if roinull:
            v.data[activeRoi == 1] = 0

        newcube.append(v)

    newcube = _fa.fits_array(_np.ma.dstack(newcube), header=cube.header.copy())
    newcube.header["STARTTN"] = (tn, "starting tracking number for this cube")
    newcube.header["ROIPROCS"] = (True, "flag for roi processing")
    newcube.header["TTDETRND"] = (tt_detrend, "was detrended from tt")
    newcube.header["MEANSUB"] = (mean_subtraction, "was mean subtracted")
    newcube.header["MEDSUB"] = (median_subtraction, "was median subtracted")
    newcube.header["ROINULL"] = (roinull, "was roi nulled")

    if not _os.path.exists(save_path):
        _os.makedirs(save_path)

    _osu.save_fits(_os.path.join(save_path, _CUBE_FILE), newcube, overwrite=True)
    _osu.save_fits(_os.path.join(save_path, _MATRIX_FILE), cmdmat, overwrite=True)
    _osu.save_fits(_os.path.join(save_path, _MODES_FILE), modesvec, overwrite=True)
    _osu.save_fits(_os.path.join(save_path, _AMP_FILE), ampvec, overwrite=True)

    return newtn


def save_cube(
    tn: str,
    rebin: int = 1,
    register: bool = False,
) -> _ot.CubeData:
    """
    Creates and save a cube from the fits files contained in the tn folder,
    along with the command matrix and the modes vector fits.

    Parameters
    ----------
    tn : str
        Tracking number of the IFFunctions data folder from which create the cu
        be.
    rebin : int
        Rebinning factor to apply to the images before stacking them into the
        cube.
    register : int or tuple, optional
        If not False, an int or a tuple of int must be passed as value, and
        the registration algorithm is performed on the images before stacking them
        into the cube. Default is False.
    cube_header : dict | astropy.io.fits.Header, optional
        Header to be used for the cube. If None, a default header is created.

    Returns
    -------
    cube : masked_array
        Data cube of the images, with shape (npx, npx, nmodes).
    """
    cube = _osu.load_cube_from_filelist(tn_or_fl=tn, fold=_IFFOLD, key="mode_")
    new_fold = _os.path.join(_IMFOLD, tn)
    _os.makedirs(new_fold, exist_ok=True)

    ## TODO ??
    # if register is not False:
    #     print(f"Applying registration with offset {register}...")
    #     for i in _tqdm(range(cube.shape[-1]), desc="Registering cube...", unit='modes'):
    #         cube[:, :, i] = _osu.shiftImage(cube[:, :, i], register)

    # Rebinning the cube
    header = {}
    header["REBIN"] = (rebin, "Rebinning factor applied")
    if rebin > 1:
        cube = _ip.cube_rebinner(cube, rebin)
    cube.header.update(header)
    if cube.header.get("CAMTYPE", "") == "wfs":
        from ..ground.reconstructor import compute_interaction_matrix as cim

        header = cube.header.copy()
        cube = cim(cube)
        cube_path = _os.path.join(new_fold, _CUBE_FILE.replace("Cube", ""))
    else:
        cube_path = _os.path.join(new_fold, _CUBE_FILE)
    # Saving the cube
    _osu.save_fits(cube_path, cube, overwrite=True)
    # Copying the cmdMatrix and the modes_vector into the INTMAT Folder
    _copy_from_iff_to_im(name=_MATRIX_FILE, tn=tn)
    _copy_from_iff_to_im(name=_MODES_FILE, tn=tn)
    _copy_from_iff_to_im(name=_AMP_FILE, tn=tn)
    print(
        f"Cube of shape {cube.shape} saved in "
        f"'.../{_os.sep.join(_os.path.normpath(cube_path).split(_os.sep)[-2:])}'"
    )
    return cube


def stack_cubes(tnlist: list[str], cube_names: _ot.Optional[list[str]] = None) -> str:
    """
    Stack the cubes contained in the corresponding tracking number folder, creating
    a new cube, along with stacked command matrix and modes vector.

    Parameters
    ----------
    tnlist : list of str
        List containing the tracking numbers of the cubes to stack.
    cube_names : list of str, optional
        List containing the names of the cube files, corresponding to the tn, to stack.
        If not provided, the default names `IMCube.fits` will be used.

    Returns
    -------
    tn : str
        New tracking number of the stacked cube.
    """
    new_tn = _osu.newtn()
    stacked_cube_fold = _os.path.join(_IMFOLD, new_tn)
    _os.mkdir(stacked_cube_fold)

    # Get cube parameters and validation info
    cubes, cmats, mvecs, avecs, rebin = _get_cube_list(tnlist, cube_names)
    # cube_type = _check_stacked_cubes(tnlist)["Flag"]["Cube type"]

    # Convert FitsMaskedArrayGpu to regular masked arrays for dstack
    cube_list = [
        cube.asmarray() if hasattr(cube, "asmarray") else cube for cube in cubes
    ]

    # Stack all components
    stacked_cube = _np.ma.dstack(cube_list)
    stacked_cmat = _np.hstack(cmats)
    stacked_mvec = (
        _np.dstack(mvecs) if all(_np.ndim(m) <= 2 for m in mvecs) else _np.hstack(mvecs)
    )
    stacked_avec = _np.hstack(avecs)
    # Build header with metadata
    header = {
        # "FLAG": (cube_type, "stacking mode"),
        "NSTACK": (len(tnlist), "number of stacked cubes"),
        "REBIN": (rebin, "common rebinning factor"),
    }
    header.update(
        {f"TN{i+1}": (tn, f"TN of stacked cube {i+1}") for i, tn in enumerate(tnlist)}
    )

    # Save stacked components
    for filename, data in [
        (_CUBE_FILE, stacked_cube),
        (_MATRIX_FILE, stacked_cmat),
        (_MODES_FILE, stacked_mvec),
        (_AMP_FILE, stacked_avec),
    ]:
        save_path = _os.path.join(stacked_cube_fold, filename)
        fits_header = header if filename == _CUBE_FILE else None
        _osu.save_fits(save_path, data, header=fits_header)

    print(f"Stacked cube and matrices saved in {new_tn}")
    return new_tn


def add_mode_to_cube(
    tn: str, mode_id: int, mode_vect: _ot.ArrayLike, mode_img: _ot.ImageData
) -> None:
    """
    Add a new mode to the cube contained in the tn folder, along with its command
    vector and modes vector.

    Parameters
    ----------
    tn : str
        Tracking number of the cube to which add the mode.
    mode_id : int
        ID of the mode to add.
    mode_vect : ArrayLike
        Command vector of the mode to add.
    mode_img : ImageData
        Image of the mode to add.

    """
    cube_path = _os.path.join(_IMFOLD, tn, _CUBE_FILE)
    cmdmat_path = _os.path.join(_IMFOLD, tn, _MATRIX_FILE)
    modesvec_path = _os.path.join(_IMFOLD, tn, _MODES_FILE)

    # memmap=False: the files are overwritten below (Windows forbids it otherwise)
    cube = _osu.load_fits(cube_path, memmap=False)
    cmdmat = _osu.load_fits(cmdmat_path, memmap=False)
    modesvec = _osu.load_fits(modesvec_path, memmap=False)

    # Add the new mode to the cube, cmdmat and modesvec
    new_cube = _add_vect_to_mat(mode_img, cube, mode_id, axis=2)
    new_cmdmat = _add_vect_to_mat(mode_vect, cmdmat, mode_id, axis=1)
    new_modesvec = _add_vect_to_mat(mode_id, modesvec, mode_id, axis=0)

    # Save the updated cube, cmdmat and modesvec
    _osu.save_fits(cube_path, new_cube, overwrite=True)
    _osu.save_fits(cmdmat_path, new_cmdmat, overwrite=True)
    _osu.save_fits(modesvec_path, new_modesvec, overwrite=True)


def remove_zernike_from_iff(
    tn: str,
    zern_modes: _ot.Optional[list[int]] = None,
    mode: str = "global",
    save: bool = True,
) -> tuple[_ot.CubeData, str]:
    """
    Function which filters out the desired zernike modes from a cube.

    Parameters
    ----------
    tn : str
        Tracking number of the cube to filter.
    zern_modes : list, optional
        List of zernike modes to filter out. The default is [1,2,3]
        (piston, tip and tilt).
    save : bool, optional
        If True, the filtered cube will be saved to disk. The default is True.
    mode : str, optional
        Mode for Zernike removal. The default is 'global'.

    Returns
    -------
    ffcube : masked array
        Filtered cube.
    new_tn : str
        Tracking Number of the new folder where the filtered cube is saved.
    """
    new_tn = _os.path.join(_IMFOLD, _osu.newtn())
    CmdMat = _os.path.join(_IMFOLD, tn, _MATRIX_FILE)
    ModesVec = _os.path.join(_IMFOLD, tn, _MODES_FILE)
    cube = _fa.FitsMaskedArray.from_fits(_os.path.join(_IMFOLD, tn, _CUBE_FILE))
    zern_modes = zern_modes if zern_modes is not None else [1, 2, 3]
    from opticalib.analyzer import remove_zernike_from_cube

    ffcube = remove_zernike_from_cube(cube, zern_modes, mode=mode)
    # TODO: Problem with master mask... is it the data?
    # ffcube.mask = _roi.cube_master_mask(ffcube)

    if save:
        _os.mkdir(new_tn)
        ffcube.writeto(_os.path.join(new_tn, _CUBE_FILE), overwrite=True)
        _sh.copyfile(CmdMat, _os.path.join(new_tn, _MATRIX_FILE))
        _sh.copyfile(ModesVec, _os.path.join(new_tn, _MODES_FILE))
        print(f"Filtered cube saved at {new_tn}")

    return ffcube, _os.path.basename(_os.path.normpath(new_tn))


def iff_redux(
    tn: str,
    fileMat: _ot.MatrixLike,
    ampVect: _ot.ArrayLike,
    modeList: _ot.ArrayLike,
    template: _ot.ArrayLike,
    n_repetitions: int = 1,
    normalization: _ot.Number | bool = True,
    *,
    io_workers: int = 1,
    prefetch: int = 0,
) -> None:
    """
    Reduction function that performs the push-pull analysis on each mode, saving
    out the final processed image for each mode.<br>
    The differential algorithm for each mode is the sum over the push-pull
    realizations of the images, and it is performed as follows:

    :math::
        \\sum_i \\dfrac{I_i \\cdot t_i - I_{i-1}\\cdot t_{i-1}}{A\\cdot(n-1)}

    Parameters
    ----------
    tn : str
        Tracking number of the data in the OPDImages folder.
    fileMat : MatrixLike
        A matrix of images in string format, in which each row is a mode and the
        columns are its template realization.
    ampVect : float | ArrayLike
        Vector containing the amplitude for each commanded mode.
    modeList : int | ArrayLike
        Vector containing the list of commanded modes.
    template : int | ArrayLike
        Template for the push-pull command actuation.
    n_repetitions : int, optional
        Number of repetitions for each mode. The default is 1.
    normalization : number or bool, optional
        Normalization factor or method to be used for the push-pull analysis.
        - If a number is provided, it is used as a flat scaling factor.
        - If True, the default normalization is applied provided by the differential
            algorithm formula, which scales by 2 * max(T - 1, 1) * A.
        - If False, no normalization is applied and a flat scaling factor of 1
        is used.

        The default is True.
    io_workers : int, optional
        Number of threads to use for I/O prefetching. The default is 1.
    prefetch : int, optional
        Number of future modes to keep in-flight. The default is 0.

    Notes on performance
    --------------------
    - I/O is overlapped with computation via a small prefetch window.
    - io_workers controls the number of threads used to prefetch mode blocks.
    - prefetch controls how many future modes to keep in-flight.
    """
    from opticalib.analyzer import push_pull_reduction_algorithm

    fold = _os.path.join(_IFFOLD, tn)

    N, M, T = fileMat.shape

    if len(template) != T:
        raise ValueError(
            "Template length must match the third dimension of ``fileMat`` for push-pull analysis."
        )
    if int(n_repetitions) != N:
        raise ValueError(
            "Number of repetitions must match the first dimention of ``fileMat``."
        )

    if _np.size(ampVect) == 1:
        ampVect = _np.full(M, ampVect, dtype=_np.float32)

    base_header = _osu.read_fits_header(fileMat[0, 0, 0])
    base_header.update(
        {
            "TEMPLATE": (T, "push-pull length"),
            "NREP": (N, "averaged repetitions"),
        }
    )

    # Updated helper: now follows tensor logic:
    def _read_block(rep_idx: int, mode_idx: int) -> list[_ot.ImageData]:
        return [_osu.read_phasemap(p) for p in fileMat[rep_idx, mode_idx, :]]

    ## NEW METHOD: THREADING I/O WORKERS WITH PREFETCHING ##
    # ---------------------------------------------------- #

    # just to be sure...
    io_workers = max(1, int(io_workers))
    prefetch = max(0, int(prefetch))

    with _tpe(max_workers=io_workers) as ex:
        futures: dict[int, _ot.Any] = {}

        # New helper for scheduling a mode within the repetitions.
        def _schedule_mode(mode_idx: int) -> None:
            if mode_idx >= M:
                return
            for rep_idx in range(N):
                key = (rep_idx, mode_idx)
                if key not in futures:
                    futures[key] = ex.submit(_read_block, rep_idx, mode_idx)

        for mode_idx in range(min(M, prefetch + 1)):
            _schedule_mode(mode_idx)

        for mode_idx in _tqdm(
            range(M), desc="Processing...", total=M, unit="modes", ncols=90
        ):
            _schedule_mode(mode_idx + prefetch + 1)

            sum_data: _ot.ImageData = None
            union_mask = None
            normfact = _resolve_normalization_factor(
                normalization, T=T, A=ampVect[mode_idx]
            )

            for rep_idx in range(N):
                imgs = futures.pop((rep_idx, mode_idx)).result()
                red = push_pull_reduction_algorithm(
                    imgs,
                    template,
                    normalization=normfact,
                )

                if sum_data is None:
                    sum_data = red.data.astype(_np.float32, copy=True)
                    union_mask = red.mask.copy()
                else:
                    sum_data += red.data
                    union_mask |= red.mask

            mode_img = _np.ma.masked_array(sum_data / n_repetitions, mask=union_mask)

            base_header.update(
                {
                    "MODEID": (int(modeList[mode_idx]), "mode id"),
                    "AMP": (float(ampVect[mode_idx]), "mode amplitude"),
                }
            )

            _osu.save_fits(
                _os.path.join(fold, f"mode_{int(modeList[mode_idx]):05d}.fits"),
                mode_img,
                overwrite=True,
                header=base_header,
            )


def registration_redux(tn: str, fileMat: list[str]) -> list[_ot.ImageData]:
    """
    Reduction function that performs the push-pull analysis on the registration
    data.

    Parameters
    ----------
    fileMat : ndarray
        A matrix of images in string format, in which each row is a mode and the
        columns are its template realization.

    Returns
    -------
    imgList : ArrayLike
        List of the processed registration images.
    """
    from opticalib.analyzer import push_pull_reduction_algorithm

    infoR = _get_acq_info(tn)["REGISTRATION"]
    template = infoR["template"]
    if _np.array_equal(fileMat, _np.array([])) and len(infoR["modesid"]) == 0:
        print("No registration data found")
        return []
    n_acts = fileMat.shape[0]
    imglist = []
    for i in range(0, n_acts - 1):
        imgs = [_osu.read_phasemap(x) for x in fileMat[i, :]]
        img = push_pull_reduction_algorithm(imgs, template)
        imglist.append(img)
    # cube = _np.ma.masked_array(imglist)
    # _osu.save_fits(_os.path.join(_IMFOLD, tn, "regActCube.fits"), cube)
    return imglist


def find_frame_offset(
    tn: str, imglist: list[_ot.ImageData], actlist: _ot.ArrayLike
) -> float:
    """
    This function computes the position difference between the current frame and
    a reference one.

    Parameters
    ----------
    tn : str
        Tracking number
    imglist : list | masked arrays
        List of the actuator images to be used
    actlist: int | array
        List of actuators (index)

    Returns
    -------
    dp: float
        Position difference
    """
    actCoordFile = _os.path.join(_IFFOLD, tn, _COORD_FILE)
    act_coord = _osu.load_fits(actCoordFile)
    xy = _fa.find_frame_coord(imglist, actlist, act_coord)  # type: ignore
    dp = xy - _frameCenter
    return dp


def get_trigger_frame(
    tn: str, amplitude: _ot.Optional[int | float] = None, roi: _ot.Optional[int] = None
) -> int:
    """
    Analyze the tracking number's images list and search for the trigger frame.

    Parameters
    ----------
    tn : str
        Tracking number of the data in the OPDImages folder.
    amplitude : int or float, optional
        Amplitude of the commanded trigger mode, which serves as the check value
        for finding the frame. If no value is passed it is loaded from the iffConfig.ini
        file.
    roi : int, optional
        Region of interest to be used for the analysis. If no value is passed,
        the entire image is used.

    Returns
    -------
    trigFrame : int
        Index which identifies the trigger frame in the images folder file list.

    Raises
    ------
    RuntimeError
        Error raised if the file iteration goes beyon the expected trigger frame
        wich can be inferred through the number of trigger zeros in the iffConfig.ini
        file.
    """
    zfit = _zern.ZernikeFitter()
    infoT = _get_acq_info(tn)["TRIGGER"]
    if amplitude is not None:
        infoT["amplitude"] = amplitude
    fileList = _osu.get_file_list(tn, fold="OPDImages")
    img0 = _osu.read_phasemap(fileList[0])
    go = i = 1
    thresh = infoT["amplitude"] / _np.sqrt(3)
    print(f"Trigger threshold: {thresh:.2e}")
    if infoT["trailing_zeros"] == 0 and len(infoT["modes_list"]) == 0:
        trigFrame = 0
        return trigFrame
    # listout = [] # ??
    while go != 0:
        img1 = _osu.read_phasemap(fileList[i])
        if not roi is None:
            rois = _roi.roi_generator(img0)
            _ = rois.pop(roi)
            for r in rois:
                img1.mask[r == 0] = True
                img0.mask[r == 0] = True
        rr2check = _np.nanstd(zfit.remove_zernike(img1 - img0, [1, 2, 3]))
        print(f"Frame {i-1}: std = {rr2check:.2e}")
        if go > infoT["trailing_zeros"] + 1:
            raise RuntimeError(
                f"Frame {go}. Heading Zeros exceeded: std = "
                f"{rr2check:.2e} < {thresh:.2e} (Amp/sqrt(3))"
            )
        if rr2check > thresh:
            print(f"↑ Trigger Frame found!")
            go = 0
        else:
            i += 1
            go += 1
            img0 = img1
    trigFrame = i
    return trigFrame


def get_reg_frames(tn: str, info: dict[str, _ot.Any]) -> tuple[int, _ot.ArrayLike]:
    """
    Search for the registration frames in the images file list.

    Parameters
    ----------
    tn : str
        Tracking number of the data in the OPDImages folder.
    info : dict
        Dictionary containing the information read from the IFFunctions folder.

    Returns
    -------
    regStart : int
        Index which identifies the first registration frame in the images file
        list.
    regEnd : int
        Index which identifies the last registration frame in the images file
        list.
    """
    infoR = info["REGISTRATION"]
    trigFrame = info["trigFrame"]
    timing = info["timing"]
    if infoR["trailing_zeros"] == 0 and len(infoR["modes_list"]) == 0:
        regStart = regEnd = (trigFrame + 1) if trigFrame != 0 else 0
    else:
        regStart = (
            trigFrame + infoR["trailing_zeros"] * timing + (1 if trigFrame != 0 else 0)
        )
        regEnd = regStart + len(infoR["modes_list"]) * len(infoR["template"]) * timing
    return regStart, regEnd


def get_reg_file_matrix(tn: str, info: dict[str, _ot.Any]) -> tuple[int, _ot.ArrayLike]:
    """
    Search for the registration frames in the images file list, and creates the
    registration file matrix.

    Parameters
    ----------
    tn : str
        Tracking number of the data in the OPDImages folder.

    Returns
    -------
    regMat : ndarray
        A matrix of images in string format, containing the registration frames.
        It has shape (registration_modes, n_push_pull).
    """
    if not _osu.is_tn(tn):
        fold = tn[:-15]
        _os.path.isdir(fold)
    else:
        fold = None
    fileList = _osu.get_file_list(tn, fold="OPDImages" if fold is None else fold)
    infoR = info["REGISTRATION"]
    regStart, regEnd = get_reg_frames(tn, info)
    regList = fileList[regStart:regEnd]
    regMat = _np.reshape(regList, (len(infoR["modes_list"]), len(infoR["template"])))
    return regMat


def get_iff_file_matrix(tn: str, info: dict[str, _ot.Any]) -> _ot.ArrayLike:
    """
    Creates the iffMat

    Parameters
    ----------
    tn : str
        Tracking number of the data in the OPDImages folder.

    Returns
    -------
    iffMat : ndarray
        A matrix of images in string format, conatining all the images for the
        IFF acquisition, that is all the modes with each push-pull realization.
        It has shape ``(n_repetitions, n_modes, n_push_pull)``
    """
    if not _osu.is_tn(tn):
        fold = tn[:-15]
        _os.path.isdir(fold)
    else:
        fold = None
    try:
        fileList = _osu.get_file_list(
            tn, fold="OPDImages" if fold is None else fold, key="image_"
        )
        if len(fileList) == 0:
            raise KeyError(f"No image files found with key `image_`")
    except KeyError as ke:
        fileList = _osu.get_file_list(
            tn, fold="OPDImages" if fold is None else fold, key=".4D"
        )
        if len(fileList) == 0:
            raise KeyError(f"No image files found with key `.4D`") from ke

    infoIF = info["IFFUNC"]
    _, regEnd = get_reg_frames(tn, info)
    k = regEnd + infoIF["trailing_zeros"]
    # `k` is the starting point in the file list for the IFF frames

    n_useful_frames = len(info["FILES"]["modes_list"]) * len(
        info["FILES"]["template"]
    )  # [M x N x T]
    iffList = fileList[k : k + n_useful_frames]
    iffMat = _np.reshape(
        iffList,
        (
            info["FILES"]["n_repetitions"],
            len(infoIF["modes_list"]),
            len(infoIF["template"]),
        ),
    )  # [N, M, T]
    return iffMat


def _resolve_normalization_factor(
    normalization: _ot.Number | bool,
    T: int,
    A: float,
) -> _ot.Number | callable:
    """
    Resolve the normalization factor based on the input type.

    Parameters
    ----------
    normalization : number or bool
        The normalization parameter to resolve.
    T : int
        The template length, used for default normalization.
    A : float
        The amplitude, used for default normalization.

    Returns
    -------
    norm : float
        The resolved normalization factor or function.
    """
    # Default normalization method based on the push-pull template sequence length
    if isinstance(normalization, bool):
        if not normalization:
            return 1.0
        return 2 * max(T - 1, 1) * A
    # Flat scaling factor applied to the data
    if _ot.isinstance_(normalization, "RealNumber"):
        return normalization

    raise ValueError(f"Unsupported normalization type: {type(normalization)}")


def _modes_matrix_reorganization(
    modesMat: _ot.MatrixLike, info: dict[str, _ot.Any]
) -> _ot.MatrixLike:
    """
    Reorganizes the modes matrix according to the mode list in the info dictionary.

    Parameters
    ----------
    modesMat : MatrixLike
        The original modes matrix, with shape (n_repetitions, modes, n_push_pull).
    info : dict
        Dictionary containing the information read from the IFFunctions folder.

    Returns
    -------
    new_modesMat : MatrixLike
        The reorganized modes matrix, with shape ``(n_repetitions, modes, n_push_pull)``,
        where the modes are re-ordered as 0,1,..,M-1.
    """
    # Not shuffled case
    if not info["FILES"]["shuffle"]:
        return modesMat

    # Shuffled case
    N, M, T = modesMat.shape

    # indexList[i, j] stores the original position (in the requested modeslist) of the
    # mode that was placed at position j during repetition i of the shuffled acquisition
    shuffled_modes = _np.asarray(
        info["FILES"]["modes_list"].reshape((N, M)), dtype=int
    )  # [N, M]

    NM = len(info["FILES"]["modes_list"])

    ## --- Checks --- ##
    if N != info["FILES"]["n_repetitions"]:
        raise ValueError(
            "the IFF file matrix has mismatching ``n_repetitions``: "
            f"{N} != {info['FILES']['n_repetitions']}"
        )

    if NM != N * M:
        raise ValueError(
            "the IFF file matrix has mismatching (total) number of modes: "
            f"{NM} != {N*M}"
        )
    ## -------------- ##

    new_modesMat = _np.zeros_like(modesMat)

    # the `modes_to_pos` dictionary, indexed at the higest level by the repetition
    # index, has the mapping {shuffled_position_id: target_position_id}
    modes_to_pos = {
        i: dict(enumerate(_np.argsort(_np.argsort(shuffled_modes[i]))))
        for i in range(shuffled_modes.shape[0])
    }

    for i in range(N):
        mapping = modes_to_pos[i]
        for shuffle_idx in mapping.keys():
            target_idx = mapping[shuffle_idx]
            new_modesMat[i, target_idx, :] = modesMat[i, shuffle_idx, :]

    return new_modesMat  # [N, M, T]


def _add_vect_to_mat(
    vector: _ot.ArrayLike,
    matrix: _ot.ArrayLike,
    position_id: int,
    axis: _ot.Optional[int] = None,
) -> _ot.ArrayLike:
    """
    Add a vector to a matrix in the specified position.

    Parameters
    ----------
    vector : array-like
        The vector to add to the matrix.
    matrix : array-like
        The matrix to which the vector will be added.
    position_id : int
        The index of the column in the matrix where the vector will be added.
    axis : int, optional
        The axis along which the vector will be added. The default is 1, which means
        that the vector will be added as a new column.

    Returns
    -------
    new_matrix : array-like
        The new matrix with the vector added in the specified position.
    """
    if axis is None:
        if matrix.ndim == 3:
            axis = 2
        else:
            axis = 1

    new_matrix = _np.insert(matrix, position_id, vector, axis=axis)
    return new_matrix


def _copy_from_iff_to_im(name: str, tn: str) -> None:
    """
    Copies an IFFunctions file from the IFFunctions folder to the IntMatrices folder.

    Parameters
    ----------
    name : str
        Name of the file to copy.
    tn : str
        Tracking number of the data.
    """
    opd_path = _os.path.join(_IFFOLD, tn, name)
    iff_path = _os.path.join(_IMFOLD, tn, name)
    _os.makedirs(_os.path.dirname(iff_path), exist_ok=True)
    _sh.copy2(opd_path, iff_path)


def _get_cube_list(
    tnlist: str, cubeNames: _ot.Optional[list[str]] = None
) -> tuple[
    list[_ot.ImageData], list[_ot.MatrixLike], _ot.ArrayLike, list[_ot.ArrayLike], int
]:
    """
    Retireves the cubes from each tn in the tnlist.

    Parameters
    ----------
    tnlist : list of str
        List containing the tracking number of the cubes to stack.
    cubeNames : list of str, optional
        List containing the names of the cube files, corresponding to the tn, to stack.
        If not provided, the default names `IMCube.fits` will be used.

    Returns
    -------
    cubeList : list of masked_array
        List containing the cubes to stack.
    matrixList : list of ndarray
        List containing the command matrices for each cube.
    modesVectList : list of ndarray
        List containing the modes vectors for each cube.
    """
    cubeList = []
    matrixList = []
    modesVectList = []
    ampvecs = []
    rebins = []
    if cubeNames is None:
        cubeNames = [_CUBE_FILE] * len(tnlist)
    for tn, cname in zip(tnlist, cubeNames):
        fold = _os.path.join(_IMFOLD, tn)
        cube_name = _os.path.join(fold, cname)
        matrix_name = _os.path.join(fold, _MATRIX_FILE)
        modesVec_name = _os.path.join(fold, _MODES_FILE)
        ampvec_name = _os.path.join(fold, _AMP_FILE)
        cube = _osu.load_fits(cube_name)
        cubeList.append(cube)
        matrixList.append(_osu.load_fits(matrix_name))
        modesVectList.append(_osu.load_fits(modesVec_name))
        ampvecs.append(_osu.load_fits(ampvec_name))
        rebins.append(int(cube.header.get("REBIN", 1)))
    if not all([rebin == rebins[0] for rebin in rebins]):
        raise ValueError("Can't stack cubes with different rebinning factors.")
    rebin = rebins[0]
    return cubeList, matrixList, modesVectList, ampvecs, rebin


def _get_acq_par(tn: str) -> dict[str, _ot.ArrayLike | bool | int]:
    """
    Reads ad returns the acquisition parameters from fits files.

    Parameters
    ----------
    tn : str
        Tracking number of the data in the OPDImages folder.

    Returns
    -------
    dictionary containing the acquisition parameters:

    - amp_vector : float | ArrayLike
        Vector containg the amplitude of each commanded mode.
    - modes_vector : int | ArrayLike
        Vector containing the list of commanded modes.
    - template : int | ArrayLike
        Sampling template ampplied on each mode.
    - index_list : int | ArrayLike
        Indexing of the modes inside the commanded matrix.
    - registration_acts : int | ArrayLike
        Vector containing the commanded actuators for the registration.
    - shuffle : bool
        Shuffle information.
    - n_repetitions : int
        Number of repetitions for each mode's push-pull packet.
    """
    base = _os.path.join(_IFFOLD, tn)
    modes_vector = _osu.load_fits(_os.path.join(base, _MODES_FILE))
    indexList = _osu.load_fits(_os.path.join(base, _INDEXLIST_FILE))
    ampVector = _osu.load_fits(_os.path.join(base, _AMP_FILE))
    template = _osu.load_fits(_os.path.join(base, _TEMPLATE_FILE))
    registration_acts = _osu.load_fits(_os.path.join(base, _REGACTS_FILE))
    shuffle = modes_vector.header.get("SHUFFLE", False)
    n_repetitions = modes_vector.header.get("N_REP", 1)
    return {
        "FILES": {
            "amplitude": ampVector,
            "modes_list": modes_vector,
            "template": template,
            "index_list": indexList,
            "registration_modes": registration_acts,
            "shuffle": shuffle,
            "n_repetitions": n_repetitions,
        }
    }


def _get_acq_info(
    tn: _ot.Optional[str] = None,
) -> dict[str, _ot.Any]:
    """
    Returns the information read from the iffConfig.ini file.

    Parameters
    ----------
    tn : str, optional
        Tracking number of the data in the IFFunctions folder. The default is None,
        which points to configuration root folder.

    Returns
    -------
    info : dict
        Information read from the iffConfig.ini file.
    """
    path = _os.path.join(_IFFOLD, tn) if tn is not None else _fn.CONFIGURATION_FOLDER
    info = _rif.get_iff_config(None, bpath=path)
    return info


# def _check_stacked_cubes(tnlist: str) -> dict[str, _ot.Any]:
#     """
#     Inspect the cubes to stack, to check whether there are shared modes, or not.

#     Parameters
#     ----------
#     tnlist : list of str
#         List containing the tracking number of the cubes to stack.

#     Returns
#     -------
#     flag : dict
#         Dictionary containing the flagging information about the stacked cube.
#     """
#     _, _, modesVectList, _, rebin = _get_cube_list(tnlist)
#     nmodes = len(modesVectList[0])
#     nvects = len(modesVectList)
#     for i in range(nvects):
#         for j in range(i + 1, nvects):
#             common_modes = set(modesVectList[i]).intersection(modesVectList[j])
#     c_nmodes = len(common_modes)
#     if c_nmodes in range(1, nmodes):
#         flag = __flag(tnlist, modesVectList, rebin, 2)
#     elif c_nmodes == nmodes:
#         flag = __flag(tnlist, modesVectList, rebin, 1)
#     else:
#         flag = __flag(tnlist, modesVectList, rebin, 0)
#     return flag


def _check_information_consistency(info: dict[str, _ot.Any]) -> None:
    """
    Check consistency between folder metadata and configuration metadata.

    Parameters
    ----------
    info : dict[str, _ot.Any]
        Dictionary containing acquisition metadata gathered from the
        IFFunctions folder and the related configuration.

    Raises
    ------
    ValueError
        Raised when the number of modes or template lengths do not match
        the expected values from the configuration.
    """
    expected_modes_count = (
        len(info["IFFUNC"]["modes_list"]) * info["FILES"]["n_repetitions"]
    )
    actual_modes_count = len(info["FILES"]["modes_list"])
    if expected_modes_count != actual_modes_count:
        raise ValueError(
            "Expected number of modes does not match the number of "
            "entries in the modes vector: "
            f"{expected_modes_count} != {actual_modes_count}"
        )

    folder_template_length = len(info["FILES"]["template"])
    config_template_length = len(info["IFFUNC"]["template"])
    if folder_template_length != config_template_length:
        raise ValueError(
            "Template length mismatch: "
            f"{folder_template_length} != {config_template_length}"
        )


# def __flag(
#     tnlist: list[str],
#     modesVectList: list[int] | list[_ot.ArrayLike],
#     rebin: int,
# type: int,
# ) -> dict[str, _ot.Any]:
#     """
#     Creates the dictionary to dump into the 'flag.txt' file accordingly to
#     sequentially stacked cubes with no repeated modes.

#     Parameters
#     ----------
#     tnlist : list of str
#         List containing the tracking number of the cubes to stack.
#     modesVectList : list of ndarray
#         A list containing the modes vectors for each cube.
#     type : int
#         Type of stacked cube created.
#         0 for sequential, 1 for mean, 2 for shared modes.

#     Returns
#     -------
#     config : dict
#         Dictionary containing the flagging information about the stacked cube.
#     """
#     c_type = [
#         "sequential stack",
#         "mean stack",
#         "(WARN)repeated modes",
#     ]
#     text = ""
#     for i, tn in enumerate(tnlist):
#         if _np.array_equal(
#             modesVectList[i],
#             _np.arange(modesVectList[i][0], modesVectList[i][-1] + 1, 1),
#         ):
#             text += f"""
# {tn}, modes {modesVectList[i][0]} to {modesVectList[i][-1]}"""
#         else:
#             text += f"""
# {tn}, modes {list(modesVectList[i])}"""
#     flag = {
#         "Flag": {
#             "Rebin": str(rebin),
#             "Cube type": c_type[type],
#             "Source cubes": text,
#         }
#     }
#     _config["Flag"] = {}
#     for key, value in flag["Flag"].items():
#         _config["Flag"][key] = value
#     return _config
