"""
OS and file utilities — tracking numbers, FITS/HDF5 I/O and data management
===========================================================================

Helpers for file-system operations used throughout the library:
tracking-number generation and discovery, FITS and HDF5 read/write,
file listing, folder synchronisation, and data archiving.

"""

import os as _os
import h5py as _h5
import numpy as _np
import time as _time
import h5py as _h5py
from numpy import uint8 as _uint8
from astropy.io import fits as _fits
from opticalib.core import (
    _types as _ot,
    fitsarray as _fa,
    root as _fn,
    exceptions as _oe
)
from numpy.ma import masked_array as _masked_array

_OPTDATA = _fn.OPT_DATA_ROOT_FOLDER


def is_tn(string: str) -> bool:
    """
    Check if a given string is a valid tracking number or the full path
    of a tracking number.

    Parameters
    ----------
    string : str
        The string to check.

    Returns
    -------
    bool
        True if the string is a valid tracking number, False otherwise.
    """
    if len(string) != 15:
        return False
    date_part = string[:8]
    time_part = string[9:]
    if string[8] != "_":
        return False
    if not (date_part.isdigit() and time_part.isdigit()):
        return False
    try:
        _time.strptime(date_part + time_part, "%Y%m%d%H%M%S")
        return True
    except ValueError:
        return False


def newtn() -> str:
    """
    Returns a timestamp in a string of the format `YYYYMMDD_HHMMSS`.

    Returns
    -------
    str
        Current time in a string format.
    """
    return _time.strftime("%Y%m%d_%H%M%S")


def list_tn(folder: str) -> list[str]:
    """
    List tracking numbers available in a folder.

    Parameters
    ----------
    folder : str
        Folder name inside OPTData or an absolute folder path.

    Returns
    -------
    list[str]
        Sorted list of tracking numbers found in the folder.
    """
    if _os.path.isabs(folder):
        path = folder
    else:
        path = _os.path.join(_OPTDATA, folder)

    if not _os.path.isdir(path):
        raise FileNotFoundError(f"Folder not found: {path}")

    return sorted(
        [
            entry
            for entry in _os.listdir(path)
            if is_tn(entry) and _os.path.isdir(_os.path.join(path, entry))
        ]
    )


def create_data_folder(
    basepath: str = _fn.OPD_IMAGES_ROOT_FOLDER, get_tn: bool = False
) -> str | list[str]:
    """
    Creates a new data folder with a unique tracking number in the specified base
    path.

    Parameters
    ----------
    basepath : str, optional
        The base directory where the new tracking number folder will be created.
        Default is the OPTImages root folder.

    Returns
    -------
    tn_path : str | list[str]
        The path to the newly created tracking number folder, or a list containing
        the path and the tracking number if `get_tn` is True.
    """
    ex = True
    while ex:
        tn = newtn()
        tn_path = _os.path.join(basepath, tn)
        if not _os.path.exists(tn_path):
            try:
                _os.makedirs(tn_path, exist_ok=True)
                ex = False
            except OSError:
                _time.sleep(0.01)
        else:
            _time.sleep(0.01)
    out = [tn_path]
    if get_tn:
        out.append(tn)
    return out if len(out) > 1 else out[0]


def find_tracknum(tn: str, complete_path: bool = False) -> str | list[str]:
    """
    Search for the tracking number given in input within all the data path subfolders.

    Parameters
    ----------
    tn : str
        Tracking number to be searched.
    complete_path : bool, optional
        Option for wheter to return the list of full paths to the folders which
        contain the tracking number or only their names.

    Returns
    -------
    tn_path : list of str
        List containing all the folders (within the OPTData path) in which the
        tracking number is present, sorted in alphabetical order.
    """
    # Fast path for the common OPTData layout, avoiding deep recursion.
    parent_paths = _find_tracknum_parents(tn)

    # Fallback for uncommon deeper structures.
    if not parent_paths:
        for root, dirs, _ in _os.walk(_OPTDATA, topdown=True):
            if tn in dirs:
                parent_paths.append(root)

            # Tracking-number folders are leaves for this search: pruning them
            # avoids descending into potentially huge trees of files.
            dirs[:] = [dir_name for dir_name in dirs if not is_tn(dir_name)]

        parent_paths = sorted(set(parent_paths))

    tn_path: list[str] = []
    for parent in parent_paths:
        if complete_path:
            tn_path.append(_os.path.join(parent, tn))
        else:
            tn_path.append(_os.path.relpath(parent, _OPTDATA))

    path_list = sorted(tn_path)
    if len(path_list) == 1:
        path_list = path_list[0]
    return path_list


def get_file_list(
    tn: _ot.Optional[str] = None,
    fold: _ot.Optional[str] = None,
    key: _ot.Optional[str] = None,
) -> str | list[str] | list[list[str]]:
    """
    Search for files in a given tracking number or complete path, sorts them and
    puts them into a list.

    Parameters
    ----------
    tn : str
        Tracking number of the data in the OPDImages folder.
    fold : str, optional
        Folder in which searching for the tracking number. If None, the default
        folder is the OPD_IMAGES_ROOT_FOLDER.
    key : str, optional
        A key which identify specific files to return

    Returns
    -------
    fl : list of str
        List of sorted files inside the folder.

    How to Use it
    -------------
    If the complete path for the files to retrieve is available, then this function
    should be called with the 'fold' argument set with the path, while 'tn' is
    defaulted to None.

    In any other case, the tn must be given: it will search for the tracking
    number into the OPDImages folder, but if the search has to point another
    folder, then the fold argument comes into play again. By passing both the
    tn (with a tracking number) and the fold argument (with only the name of the
    folder) then the search for files will be done for the tn found in the
    specified folder. Hereafter there is an example, with the correct use of the
    key argument too.

    Examples
    --------

    Here are some examples regarding the use of the 'key' argument. Let's say we
    need a list of files inside ``tn = '20160516_114916'`` in the IFFunctions
    folder.

    .. code-block:: python

        iffold = 'IFFunctions'
        tn = '20160516_114916'
        get_file_list(tn, fold=iffold)
        ['.../OPTData/IFFunctions/20160516_114916/cmdMatrix.fits',
         '.../OPTData/IFFunctions/20160516_114916/mode_0000.fits',
         '.../OPTData/IFFunctions/20160516_114916/mode_0001.fits',
         '.../OPTData/IFFunctions/20160516_114916/mode_0002.fits',
         '.../OPTData/IFFunctions/20160516_114916/mode_0003.fits',
         '.../OPTData/IFFunctions/20160516_114916/modes_vector.fits']

    Let's suppose we want only the list of 'mode_000x.fits' files:

    .. code-block:: python

        get_file_list(tn, fold=iffold, key='mode_')
        ['.../OPTData/IFFunctions/20160516_114916/mode_0000.fits',
         '.../OPTData/IFFunctions/20160516_114916/mode_0001.fits',
         '.../OPTData/IFFunctions/20160516_114916/mode_0002.fits',
         '.../OPTData/IFFunctions/20160516_114916/mode_0003.fits']

    Notice that, in this specific case, it was necessary to include the underscore
    after 'mode' to exclude the 'modes_vector.fits' file from the list.
    """
    if key is not None and not isinstance(key, str):
        raise TypeError("'key' argument must be a string")

    def _sorted_files(path: str) -> list[str]:
        return sorted([_os.path.join(path, file) for file in _os.listdir(path)])

    if tn is None:
        if fold is None:
            raise ValueError("Either 'tn' or 'fold' must be provided")
        paths = [fold]

    else:
        if fold is not None:
            fold_name = _os.path.normpath(fold)
            if _os.path.isabs(fold_name) and not _os.path.exists(fold_name):
                raise _oe.PathError(
                    f"Invalid Path: could not find folder '{fold_name}'"
                )
            elif not _os.path.isabs(fold_name):
                fold_name = _os.path.join(_OPTDATA, fold_name)
                if not _os.path.exists(fold_name):
                    raise _oe.PathError(
                        f"Invalid Path: could not find fallback folder '{fold_name}'"
                    )

            paths = [_os.path.join(fold_name, tn)]

        else:
            try:
                found_paths = find_tracknum(tn, complete_path=True)
            except Exception as exc:
                raise FileNotFoundError(
                    f"Invalid Path: no data found for tn '{tn}'"
                ) from exc

            if isinstance(found_paths, str):
                found_paths = [found_paths]

            if not found_paths:
                raise FileNotFoundError(f"Invalid Path: no data found for tn '{tn}'")
            
            paths = found_paths

    grouped_files = [_sorted_files(path) for path in paths]

    if tn is None or fold is not None:
        file_list: list[str] | list[list[str]] = [
            file for group in grouped_files for file in group
        ]
    else:
        file_list = grouped_files

    if key is not None:
        if file_list and isinstance(file_list[0], list):
            filtered_groups = [
                [file for file in group if key in _os.path.basename(file)]
                for group in file_list
            ]
            filtered_groups = [group for group in filtered_groups if len(group) > 0]
            file_list = (
                filtered_groups[0] if len(filtered_groups) == 1 else filtered_groups
            )
        else:
            file_list = [file for file in file_list if key in _os.path.basename(file)]

    if isinstance(file_list, list) and len(file_list) == 1:
        file_list = file_list[0]

    if isinstance(file_list, list):
        if file_list and not isinstance(file_list[0], list) and len(file_list) == 1:
            return file_list[0]
        if file_list and isinstance(file_list[0], list) and len(file_list[0]) == 1:
            return file_list[0][0]

    return file_list


def tn_range(tn0: str, tn1: str, complete_paths: bool = False) -> list[str]:
    """
    Returns the list of tracking numbers between tn0 and tn1, within the same
    folder, if they both exist in it.

    Parameters
    ----------
    tn0 : str
        Starting tracking number.
    tn1 : str
        Finish tracking number.
    complete_paths : bool, optional
        Whether to return the full path of the tracking numbers or only their names.

    Returns
    -------
    tnMat : list of str
        A list or a matrix of tracking number in between the start and finish ones.

    Raises
    ------
    FileNotFoundError
        An exception is raised if the two tracking numbers are not found in the same folder
    """
    tn0_fold = find_tracknum(tn0)
    tn1_fold = find_tracknum(tn1)
    if isinstance(tn0_fold, str):
        tn0_fold = [tn0_fold]
    if isinstance(tn1_fold, str):
        tn1_fold = [tn1_fold]
    if len(tn0_fold) == 1 and len(tn1_fold) == 1:
        if tn0_fold[0] == tn1_fold[0]:
            fold_path = _os.path.join(_OPTDATA, tn0_fold[0])
            tn_folds = sorted(_os.listdir(fold_path))
            id0 = tn_folds.index(tn0)
            id1 = tn_folds.index(tn1)
            if complete_paths:
                tnMat = [_os.path.join(fold_path, tn) for tn in tn_folds[id0 : id1 + 1]]
            else:
                tnMat = tn_folds[id0 : id1 + 1]
        else:
            raise FileNotFoundError("The tracking numbers are in different foldes")
    else:
        tnMat = []
        for ff in tn0_fold:
            if ff in tn1_fold:
                fold_path = _os.path.join(_OPTDATA, ff)
                tn_folds = sorted(_os.listdir(fold_path))
                id0 = tn_folds.index(tn0)
                id1 = tn_folds.index(tn1)
                if not complete_paths:
                    tnMat.append(tn_folds[id0 : id1 + 1])
                else:
                    tnMat.append(
                        [_os.path.join(fold_path, tn) for tn in tn_folds[id0 : id1 + 1]]
                    )
    return tnMat


def get_kwargs(
    possible_keys: tuple[str],
    default: _ot.Any,
    pop: bool = False,
    kwargs: dict[str, _ot.Any] = None,
) -> _ot.Any:
    """
    Gets a tuple of possible kwargs names for a variable and checks if it was
    passed, and in case returns it.

    Parameters
    ----------
    possible_keys : tuple[str]
        Tuple containing all the possible names of a variable which can be passed
        as a ``**kwargs`` argument.
    default : _ot.Any
        The default value to assign the requested key if it doesn't exist.
    kwargs : dict[str,_ot.Any]
        The dictionary of variables passed as 'Other Parameters'.

    Returns
    -------
    key : value of the key
        The value of the searched key if it exists. If not, the default value will
        be returned.
    """
    for key in possible_keys:
        if key in kwargs:
            if pop:
                return kwargs.pop(key)
            return kwargs[key]
    return default


def load_cube_from_filelist(
    tn_or_fl: str, fold: _ot.Optional[str] = None, key: _ot.Optional[str] = None
) -> _ot.CubeData:
    """
    Loads a cube from a list of files obtained from a tracking number or a folder.

    Parameters
    ----------
    tn_or_fl : str
        Either the filelist of the data to be put into the cube, or the tracking
        number. In the second case, the filelist is obtained searching for the
        tracking number, for which the additional parameters `fold` and `key` can
        be used (see the `get_file_list` function).
    fold : str, optional
        Folder in which searching for the tracking number.
    key : str, optional
        A key which identify specific files to load.

    Returns
    -------
    cube : CubeData
        Cube containing all the images loaded from the files.
    """
    from ..analyzer import create_cube

    if is_tn(tn_or_fl):
        if fold is None:
            raise ValueError(
                "When passing a tracking number, the 'fold' argument must be specified"
            )
        path = find_tracknum(tn_or_fl, complete_path=True)
        if isinstance(path, str):
            path = [path]
        for p in path:
            if fold in p:
                fold = p
                break
        fl = get_file_list(fold=fold, key=key)
    else:
        fl = tn_or_fl

    if isinstance(fl, str):
        fl = [fl]

    cube = create_cube(fl)
    return cube


def read_phasemap(file_path: str, **kwargs: dict[str, _ot.Any]) -> _ot.ImageData:
    """
    Function to read interferometric data, in the three possible formats
    (FITS, 4D, H5)

    Parameters
    ----------
    file_path: str
        Complete filepath of the file to load.

    Returns
    -------
    image: ImageData
        Image as a masked array.
    """
    ext = file_path.split(".")[-1]
    if ext in ["fits", "4Ds"]:
        image = load_fits(file_path, **kwargs)
    elif ext in ["4D", "h5"]:
        image = _InterferometerConverter.from_phase_cam6110(file_path)
    return image


def load_fits(
    filepath: str, on_gpu: bool = False, **kwargs: dict[str, _ot.Any]
) -> _ot.FitsData | list[_ot.FitsData]:
    """
    Loads a FITS file.

    Parameters
    ----------
    filepath : str
        Path to the FITS file.
    on_gpu : bool, optional
        Whether to load the data on GPU as a `cupy.ndarray` or a
        `xupy.ma.MaskedArray` (if masked). Default is False.

    Returns
    -------
    data : ArrayLike | list[ArrayLike]
        The loaded FITS file data (masked) array, on CPU or GPU, with attached header
        (as Fits<...>Array).

        If the FITS file has multiple HDUs, a list of FitsArray objects is returned,
        one for each HDU.
    """
    if not filepath.endswith(".fits"):
        filepath += ".fits"

    multi_hdu = False
    # memmap=False: with memory mapping (astropy's default) the returned arrays
    # are views on the mmap, which keeps a file descriptor open for as long as
    # the data is alive, even after the `with` block exits. Loading many files
    # (e.g. in `load_cube_from_filelist`) would then hit "Too many open files".
    memmap = kwargs.pop("memmap", True)
    with _fits.open(filepath, memmap=memmap, **kwargs) as hdul:
        H = len(hdul)

        # Simple HDU case
        if H == 1:
            data = hdul[0].data
            header = hdul[0].header

        # Double HDU case: first is data, second is mask
        elif H == 2:
            data = hdul[0].data
            header = hdul[0].header
            mask = hdul[1].data.astype(bool)
            data = _masked_array(data, mask=mask)

        # Multiple HDU case
        elif H > 2:
            on_gpu = False
            multi_hdu = True
            data = [hdu.data for hdu in hdul if hasattr(hdu, "data")]
            header = [hdu.header for hdu in hdul if hasattr(hdu, "header")]

    if not multi_hdu:
        if on_gpu:
            import xupy as _xu

            if isinstance(data, _masked_array):
                data = _xu.ma.MaskedArray(data)
            else:
                data = _xu.asarray(data)

        out = _fa.fits_array(data, header=header)
    else:
        out = [_fa.fits_array(fit, header=head) for fit, head in zip(data, header)]
        print(f"HDUList(n_data={H})")
    return out


def save_fits(
    filepath: str,
    data: _ot.ImageData | _ot.CubeData | _ot.MatrixLike | _ot.ArrayLike | _ot.Any,
    overwrite: bool = True,
    header: dict[str, _ot.Any] | _fits.Header = None,
    append: dict[str, _ot.Any] = None
) -> None:
    """
    Saves a FITS file.

    Parameters
    ----------
    filepath : str
        Path to the FITS file.
    data : ArrayLike
        Data to be saved.
    overwrite : bool, optional
        Whether to overwrite an existing file. Default is True.
    header : dict[str, any] | fits.Header, optional
        Header information to include in the FITS file. Can be a dictionary or
        a fits.Header object.
    """
    if not filepath.endswith(".fits"):
        filepath += ".fits"

    data = _ensure_on_cpu(data)

    # Check if lowering precision is safe
    if data.dtype == _np.float64:
        data = _reduce_dtype_safely(data, preserve_float64=False)
    elif any([data.dtype == _np.int64, data.dtype == _np.int32]):
        data = _reduce_dtype_safely(data)

    if hasattr(data, "writeto"):
        try:
            header = _header_from_dict(data.header.copy())
            data.header = header.copy()
        except Exception:
            pass
        data.writeto(filepath, overwrite=overwrite)
        return

    # Prepare the header
    if header is not None:
        header = _header_from_dict(header)

    # Save the FITS file
    if isinstance(data, _masked_array):
        _fits.writeto(filepath, data.data, header=header, overwrite=overwrite)
        if not data.mask is _np.ma.nomask:
            _fits.append(filepath, data.mask.astype(_uint8))
    else:
        _fits.writeto(filepath, data, header=header, overwrite=overwrite)
    if append is not None:
        header = header or {}
        for name,data in append.items():
            _fits.append(filepath, data, header=header.update({'NAME':name}))


def update_fits_header(
    file: str | _ot.FitsData,
    header_updates: dict[str, _ot.Any],
    updated_filepath: _ot.Optional[str] = None,
) -> None:
    """
    Updates the header of an existing FITS file with new key-value pairs.

    Parameters
    ----------
    file : str | FitsArray
        Path to the existing FITS file or a loaded `FitsArray` object.
    header_updates : dict[str, any]
        Dictionary containing the header keys and their new values to be updated.
    updated_filepath : str, optional
        Path to save the updated FITS file. If None, the original file updated
        must have been passed as a string, and it will be overwritten.

    Raises
    ------
    FileNotFoundError
        If the specified FITS file does not exist.
    """
    if isinstance(file, str):
        try:
            data = load_fits(file)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"File {file} not found") from exc

    data.header.update(header_updates)
    try:
        save_fits(updated_filepath or file, data)
    except Exception as exc:
        raise IOError(
            f"Failed to save updated FITS file. Either `file` is given as string or `updated_filepath` is provided."
        ) from exc


def read_fits_header(filepath: str, out: bool = True) -> _fits.Header:
    """
    Reads the header of a FITS file.

    Parameters
    ----------
    filepath : str
        Path to the FITS file.
    out : bool, optional
        If True, returns the header. If False, prints the header. Default is True.

    Returns
    -------
    header : astropy.io.fits.Header
        The header of the FITS file.

    Raises
    ------
    FileNotFoundError
        If the specified FITS file does not exist.
    """
    header = _fits.getheader(filepath)
    if out:
        return header
    print(f"Header of {filepath}:")
    print(header)


def save_h5(
    datadict: dict[str, _ot.ArrayLike],
    filepath: str,
    overwrite: bool = True,
    reduce_precision: bool = True,
) -> None:
    """
    Saves a dictionary of data arrays to an HDF5 file.

    Each key-value pair in the dictionary is stored as a separate dataset
    in the HDF5 file, where the key becomes the dataset name and the value
    is stored as the dataset.

    Parameters
    ----------
    datadict: dict[str, _ot.ArrayLike]
        Dictionary where keys are strings and values are data arrays to be saved.
    filepath: str
        Full path where to save the HDF5 file. Should end with '.h5' or '.hdf5'
    overwrite: bool, optional
        If True, overwrites existing file. Default is True.

    Raises
    ------
    FileExistsError
        If file exists and overwrite is False

    Examples
    --------
    >>> datadict = {
    ...     'sensor_1': np.random.randn(111, 100),
    ...     'sensor_2': np.random.randn(111, 100),
    ... }
    >>> save_h5(datadict, '/path/to/data.h5')
    """
    if not filepath.endswith((".h5", ".hdf5")):
        filepath += ".h5"

    if _os.path.exists(filepath) and not overwrite:
        raise FileExistsError(f"File {filepath} already exists and overwrite=False")

    with _h5.File(filepath, "w") as hf:
        # Store metadata
        hf.attrs["n_keys"] = len(datadict)
        hf.attrs["creation_date"] = newtn()

        # Store each array as a dataset
        for key, data in datadict.items():
            if not isinstance(data, _np.ndarray):
                data = _np.asarray(data)

            original_dtype = data.dtype.type

            # Reduce precision if requested
            if reduce_precision:
                data, conversion_info = _reduce_dtype_safely(
                    data, preserve_float64=False, return_info=True
                )
            else:
                conversion_info = None

            # Create dataset with compression for better storage efficiency
            hf.create_dataset(
                key,
                data=data,
                compression="gzip",
                compression_opts=4,  # Compression level 0-9
                chunks=True,  # Enable chunking for better I/O performance
            )

            # Store shape information as attributes for verification
            hf[key].attrs["shape"] = data.shape
            hf[key].attrs["dtype"] = str(data.dtype.type)
            hf[key].attrs["original_dtype"] = str(original_dtype)

            if conversion_info is not None:
                for attr_key, attr_value in conversion_info.items():
                    hf[key].attrs[attr_key] = attr_value


def load_h5(
    filepath: str, keys: _ot.Optional[list[str]] = None
) -> dict[str, _ot.ArrayLike]:
    """
    Loads a dictionary of data arrays from an HDF5 file.

    Parameters
    ----------
    filepath: str
        Full path to the HDF5 file to load
    keys: list[str], optional
        If provided, only loads the specified keys. Otherwise loads all datasets.
        This is useful for memory management when dealing with large files.

    Returns
    -------
    dict: dict[str, _ot.ArrayLike]
        Dictionary with keys as dataset names and values as numpy arrays

    Raises
    ------
    FileNotFoundError
        If the specified file does not exist
    KeyError
        If a requested key is not found in the file

    Examples
    --------
    >>> # Load all data
    >>> buffer_dict = load_h5('/path/to/buffer_data.h5')
    >>>
    >>> # Load only specific keys (memory efficient)
    >>> datadict = load_h5(
    ...     '/path/to/data.h5',
    ...     keys=['sensor_1', 'sensor_3']
    ... )
    """
    if not filepath.endswith((".h5", ".hdf5")):
        filepath += ".h5"

    if not _os.path.exists(filepath):
        raise FileNotFoundError(f"File {filepath} not found")

    datadict = {}

    with _h5.File(filepath, "r") as hf:
        # Get list of keys to load
        if keys is None:
            keys_to_load = list(hf.keys())
        else:
            # Verify requested keys exist
            missing_keys = set(keys) - set(hf.keys())
            if missing_keys:
                raise KeyError(f"Keys not found in file: {missing_keys}")
            keys_to_load = keys

        # Load each dataset
        for key in keys_to_load:
            datadict[key] = hf[key][:]  # [:] loads data into memory

            # Verify shape if needed (for debugging)
            expected_shape = hf[key].attrs.get("shape", None)
            if expected_shape is not None:
                actual_shape = tuple(datadict[key].shape)
                if actual_shape != tuple(expected_shape):
                    print(
                        f"Warning: Shape mismatch for key '{key}': "
                        f"expected {expected_shape}, got {actual_shape}"
                    )

    return datadict


def get_h5file_info(filepath: str) -> dict[str, _ot.Any]:
    """
    Retrieves metadata and information about the dict data file without loading
    the full datasets into memory.

    This is useful for inspecting large HDF5 files without memory overhead.

    Parameters
    ----------
    filepath: str
        Full path to the HDF5 file

    Returns
    -------
    info: dict[str, Any]
        Dictionary containing:

        - 'keys': list of dataset names
        - 'n_keys': number of datasets
        - 'creation_date': tracking number when file was created
        - 'shapes': dict mapping each key to its array shape
        - 'dtypes': dict mapping each key to its data type
        - 'file_size_mb': file size in megabytes

    Examples
    --------
    >>> info = get_dict_info('/path/to/data.h5')
    >>> print(f"File contains {info['n_keys']} datasets")
    >>> print(f"Keys: {info['keys']}")
    >>> print(f"Shapes: {info['shapes']}")
    """
    if not filepath.endswith((".h5", ".hdf5")):
        filepath += ".h5"

    if not _os.path.exists(filepath):
        raise FileNotFoundError(f"File {filepath} not found")

    info = {
        "keys": [],
        "shapes": {},
        "dtypes": {},
    }

    with _h5.File(filepath, "r") as hf:
        # Get file-level metadata
        info["n_keys"] = hf.attrs.get("n_keys", len(hf.keys()))
        info["creation_date"] = hf.attrs.get("creation_date", "unknown")

        # Get dataset information
        for key in hf.keys():
            info["keys"].append(key)
            info["shapes"][key] = tuple(hf[key].shape)
            info["dtypes"][key] = str(hf[key].dtype.type)

    # Get file size
    file_size_bytes = _os.path.getsize(filepath)
    info["file_size_mb"] = file_size_bytes / (1024 * 1024)
    return info


def _find_tracknum_parents(tn: str) -> list[str]:
    """
    Fast bounded-depth search for parents containing ``tn`` as subdirectory.

    The expected OPTData layout is typically ``OPTData/<group>/<tn>`` and,
    in some cases, ``OPTData/<group>/<subgroup>/<tn>``. This helper scans only
    these levels and avoids deep recursion into tracking-number folders.

    Parameters
    ----------
    tn : str
        Tracking number to be searched.

    Returns
    -------
    list of str
        Absolute paths of parent folders containing ``tn``.
    """
    parent_paths: set[str] = set()

    try:
        with _os.scandir(_OPTDATA) as level0:
            for entry0 in level0:
                if not entry0.is_dir(follow_symlinks=False):
                    continue

                # Case: OPTData/<tn>
                if entry0.name == tn:
                    parent_paths.add(_OPTDATA)

                # Case: OPTData/<group>/<tn>
                if _os.path.isdir(_os.path.join(entry0.path, tn)):
                    parent_paths.add(entry0.path)

                # Skip expensive scans in tracking-number folders.
                if is_tn(entry0.name):
                    continue

                # Case: OPTData/<group>/<subgroup>/<tn>
                try:
                    with _os.scandir(entry0.path) as level1:
                        for entry1 in level1:
                            if not entry1.is_dir(follow_symlinks=False):
                                continue
                            if _os.path.isdir(_os.path.join(entry1.path, tn)):
                                parent_paths.add(entry1.path)
                except OSError:
                    # Ignore inaccessible directories and continue.
                    continue
    except OSError:
        return []

    return sorted(parent_paths)


def _header_from_dict(
    dictheader: dict[str, _ot.Any | tuple[_ot.Any, str]],
) -> _fits.Header:
    """
    Converts a dictionary to an astropy.io.fits.Header object.

    Parameters
    ----------
    dictheader : dict
        Dictionary containing header information. Each key should be a string,
        and the value can be a tuple of length 2, where the first element is the
        value and the second is a comment.

    Returns
    -------
    header : astropy.io.fits.Header
        The converted FITS header object.
    """
    if isinstance(dictheader, _fits.Header):
        return dictheader
    header = _fits.Header()
    for key, value in dictheader.items():
        if isinstance(value, tuple) and len(value) > 2:
            raise ValueError(
                "Header values must be a tuple of length 2 or less, "
                "where the first element is the value and the second is the comment."
                f"{value}"
            )
        else:
            header[key] = value
    return header


def _ensure_on_cpu(data: _ot.ArrayLike) -> _ot.ArrayLike:
    """
    Ensures that the input data is on the CPU as a NumPy array or masked array.

    Parameters
    ----------
    data : ArrayLike
        Input data which may be on GPU or CPU. Handles:

        - numpy arrays / masked arrays (CPU)
        - xupy arrays / masked arrays (GPU)
        - FitsArray and FitsMaskedArray (CPU)
        - FitsArrayGpu and FitsMaskedArrayGpu (GPU)

    Returns
    -------
    ArrayLike
        Data ensured to be on CPU as a NumPy array or masked array.
    """
    try:
        import xupy as _xu

        if _xu.on_gpu:

            # Handle both FitsMA and plain MA (on gpu)
            if isinstance(data, _xu.ma.MaskedArray):
                data_cpu = data.asmarray()
                return data_cpu

            # Handling normal Arrays/FitsArrays (on gpu)
            elif isinstance(data, _xu.ndarray):
                if isinstance(data, _fa.FitsArrayGpu):
                    data_cpu = _fa.fits_array(
                        _xu.asnumpy(data), header=data.header.copy()
                    )
                    return data_cpu
                else:
                    return _xu.asnumpy(data)

            # fallback for cpu data
            else:
                return data
        else:
            raise ImportError
    # extra safety
    except ImportError:
        return data


def _reduce_dtype_safely(
    data: _ot.ArrayLike, preserve_float64: bool = True, return_info: bool = False
) -> tuple[_ot.ArrayLike, dict[str, _ot.Any]]:
    """
    Reduces the dtype of an array to save space, with safety checks.

    This function performs intelligent dtype reduction:

    - Checks if data range fits in smaller dtype
    - Estimates precision loss for floating point conversions
    - Preserves float64 if precision loss is significant

    Parameters
    ----------
    data: numpy.ndarray
        Input array to reduce precision
    preserve_float64: bool, optional
        If True, keeps float64 when conversion would cause significant
        precision loss. Default is True.

    Returns
    -------
    reduced_data: numpy.ndarray
        Array with reduced precision dtype
    info: dict[str, Any], optional
        Information about the conversion:

        - 'conversion': description of the conversion performed
        - 'precision_loss': estimated relative precision loss (for floats)
        - 'space_saving_ratio': ratio of reduced size to original

    Notes
    -----
    Precision loss is estimated as the relative error in representing
    the maximum absolute value in the new dtype.
    """
    original_dtype = data.dtype.type
    reduced_data = data
    conversion_info = {
        "conversion": "none",
        "precision_loss": 0.0,
        "space_saving_ratio": 1.0,
    }

    # Handle floating point types
    if original_dtype == _np.float64:
        # Check if we can safely convert to float32
        if data.size > 0:
            max_val = _np.abs(data).max()
            min_val = _np.abs(data[data != 0]).min() if _np.any(data != 0) else 0

            # float32 has ~7 significant decimal digits
            # Check dynamic range: can float32 represent both max and min?
            float32_max = _np.finfo(_np.float32).max
            float32_min = _np.finfo(_np.float32).tiny

            can_convert = max_val < float32_max * 0.9 and (
                min_val == 0 or min_val > float32_min * 10
            )

            if can_convert:
                # Estimate precision loss
                test_val = data.flat[data.size // 2]  # Middle value
                test_float32 = _np.float32(test_val)
                if test_val != 0:
                    rel_error = abs(test_float32 - test_val) / abs(test_val)
                else:
                    rel_error = 0

                # Only convert if precision loss is acceptable
                if not preserve_float64 or rel_error < 1e-6:
                    reduced_data = data.astype(_np.float32)
                    conversion_info["conversion"] = "float64 → float32"
                    conversion_info["precision_loss"] = float(rel_error)
                    conversion_info["space_saving_ratio"] = 0.5
                else:
                    conversion_info["conversion"] = "float64 preserved (precision)"
        else:
            # Empty array, safe to convert
            reduced_data = data.astype(_np.float32)
            conversion_info["conversion"] = "float64 → float32 (empty array)"
            conversion_info["space_saving_ratio"] = 0.5

    # Handle integer types
    elif original_dtype == _np.int64:
        if data.size > 0:
            min_val, max_val = data.min(), data.max()

            # Try int32 first
            if (
                _np.iinfo(_np.int32).min <= min_val
                and max_val <= _np.iinfo(_np.int32).max
            ):
                reduced_data = data.astype(_np.int32)
                conversion_info["conversion"] = "int64 → int32"
                conversion_info["space_saving_ratio"] = 0.5

                # Try int16 if range allows
                if (
                    _np.iinfo(_np.int16).min <= min_val
                    and max_val <= _np.iinfo(_np.int16).max
                ):
                    reduced_data = data.astype(_np.int16)
                    conversion_info["conversion"] = "int64 → int16"
                    conversion_info["space_saving_ratio"] = 0.25
        else:
            reduced_data = data.astype(_np.int32)
            conversion_info["conversion"] = "int64 → int32 (empty array)"
            conversion_info["space_saving_ratio"] = 0.5

    elif original_dtype == _np.int32:
        if data.size > 0:
            min_val, max_val = data.min(), data.max()
            if (
                _np.iinfo(_np.int16).min <= min_val
                and max_val <= _np.iinfo(_np.int16).max
            ):
                reduced_data = data.astype(_np.int16)
                conversion_info["conversion"] = "int32 → int16"
                conversion_info["space_saving_ratio"] = 0.5
        else:
            reduced_data = data.astype(_np.int16)
            conversion_info["conversion"] = "int32 → int16 (empty array)"
            conversion_info["space_saving_ratio"] = 0.5

    if return_info:
        return reduced_data, conversion_info
    else:
        return reduced_data


class _InterferometerConverter:
    """
    This class is crucial to convert H5 files into masked array
    """

    @staticmethod
    def from_phase_cam4020(h5filename: str) -> _ot.ImageData:
        """
        Function for PhaseCam4020

        Parameters
        ----------
        h5filename: string
            Path of the h5 file to convert

        Returns
        -------
        ima: numpy masked array
            Masked array image
        """
        with _h5py.File(h5filename, "r") as file:
            genraw = file["measurement0"]["genraw"]["data"]
            data = _np.array(genraw)
        mask = _np.zeros(data.shape, dtype=bool)
        mask[_np.where(data == data.max())] = True
        ima = _np.ma.masked_array(data * 632.8e-9, mask=mask)
        return ima

    @staticmethod
    def from_phase_cam6110(i4dfilename: str) -> _ot.ImageData:
        """
        Function for PhaseCam6110

        Parameters
        ----------
        i4dfilename: string
            Path of the 4D file to convert

        Returns
        -------
        ima: numpy masked array
            Masked array image
        """
        with _h5py.File(i4dfilename, "r") as ff:
            data = ff.get("/Measurement/SurfaceInWaves/Data")
            meas = data[()]
            mask = _np.invert(_np.isfinite(meas))
        image = _np.ma.masked_array(meas * 632.8e-9, mask=mask, dtype=_np.float32)
        return image

    @staticmethod
    def from_fake_interf(filename: str) -> _ot.ImageData:
        """
        Function for fake interferometer

        Parameters
        ----------
        filename: string
            Path name for data

        Returns
        -------
        ima: numpy masked array
            Masked array image
        """
        masked_ima = load_fits(filename)
        return masked_ima

    @staticmethod
    def from_i4_d_to_simpler_data(i4dname: str, folder: str, h5name: str) -> str:
        """
        Function for converting files from 4D 6110 files to H5 files

        Parameters
        ----------
        i4dname: string
            File name path of 4D data
        folder: string
            Folder path for new data
        h5name: string
            Name for H5 data

        Returns
        -------
        file_name: string
            Final path name
        """
        file_name = _os.path.join(folder, h5name)
        with _h5py.File(i4dname, "r") as file:
            data = file.get("/Measurement/SurfaceInWaves/Data")
            with _h5py.File(file_name, "w") as hf:
                hf.create_dataset("Data", data=data)
        return file_name
