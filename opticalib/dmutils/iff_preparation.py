"""
Influence-function capture planning — command matrix generation
===============================================================

Prepares the timed command history for an influence-function acquisition.
:class:`IFFCapturePreparation` generates the push-pull actuator command
sequence, including amplifier vectors, timing, modal templates and
zero-padding, using parameters from
:func:`~opticalib.core.config.get_iff_config`.

"""

import os as _os
import numpy as _np
from opticalib.core import _types as _ot
from opticalib.core import config as _rif
from opticalib.ground import osutils as _osu
from opticalib.core.fitsarray import fits_array as _fa


class IFFCapturePreparation:
    """
    Class containing all the functions necessary to create the final timed
    command matrix history to be executed by M4

    Import and Initialization
    -------------------------
    Import the module and initialize the class with a deformable mirror object

    >>> from opticalib.dmutils.iff_preparation import IFFCapturePreparation
    >>> from opticalib.devices import AlpaoDm
    >>> dm = AlpaoDm(88)
    >>> ifa = IFFCapturePreparation(dm)

    Notes
    -----
    Every argument of :meth:`create_timed_cmd_history` that is not supplied
    explicitly is read from the ``INFLUENCE.FUNCTIONS`` section of the
    configuration file.  Use :meth:`get_info_to_save` to retrieve exactly the
    settings that were used, so they can be archived with the acquired data.
    """

    def __init__(self, dm: _ot.DeformableMirrorDevice):
        """The Constructor"""
        # DM information
        if not _ot.isinstance_(dm, "DeformableMirrorDevice"):
            from opticalib.core.exceptions import DeviceError

            raise DeviceError(dm, "DeformableMirrorDevice")

        self._dm = dm
        self.mirror_modes = dm.mirror_modes
        self._NActs = dm.n_acts

        self._config = _rif.get_iff_config(key=None)

        # IFF info
        self.modalBaseId = None
        self._modeslist = None
        self._modalBase = self.mirror_modes
        self._regActs = None
        self._cmdMatrix = None
        self._indexingList = None
        self._modesAmp = None
        self._template = None
        self._shuffle = False
        self._n_repetitions = 1

        # Matrices
        self.timedCmdHistory = None
        self.cmdMatHistory = None
        self.auxCmdHistory = None
        self.triggPadCmdHist = None
        self.regPadCmdHist = None

    def get_info_to_save(self) -> dict[str, _ot.Any]:
        """
        Return the data to save as fits files, arranged in a dictionary

        Returns
        -------
        info : dict
            Dictionary containing all the vectors and matrices needed
        """
        info = {
            "timed_cmd_history": self.timedCmdHistory,
            "cmd_matrix": self._cmdMatrix,
            "modes_list": self._modeslist,
            "registration_modes": self._regActs,
            "amplitude": self._modesAmp,
            "index_list": self._indexingList,
            "template": self._template,
            "shuffle": self._shuffle,
            "n_repetitions": self._n_repetitions,
        }
        return info

    def create_timed_cmd_history(
        self,
        cmdMat: _ot.Optional[_ot.MatrixLike] = None,
        triggerMat: _ot.Optional[_ot.MatrixLike] = None,
        registrationMat: _ot.Optional[_ot.MatrixLike] = None,
        modeslist: _ot.Optional[_ot.ArrayLike] = None,
        modesAmp: _ot.Optional[float | _ot.ArrayLike] = None,
        template: _ot.Optional[_ot.ArrayLike] = None,
        modalBase: str = None,
        shuffle: bool = False,
        n_repetitions: int = 1,
    ) -> _ot.MatrixLike:
        """
        Function that creates the final timed command history to be applied

        Parameters
        ----------
        cmdMat : MatrixLike
            Command matrix to be used. Default is None, that means the command
            matrix is created using the 'modeslist' argument or the configuration
            file.
        triggerMat : MatrixLike
            Trigger matrix to be used. Default is None, that means the trigger
            matrix is created using the configuration file.
        registrationMat : MatrixLike
            Registration matrix to be used. Default is None, that means the
            registration matrix is created using the configuration file.
        modeslist : int | ArrayLike
            List of selected modes to use. Default is None, that means all modes
            of the base command matrix are used.
        modesAmp : float
            Amplitude of the modes. Default is None, that means the value is
            loaded from the 'iffconfig.ini' file
        template : int | ArrayLike
            Template for the push-pull measures. List of 1 and -1. Default is
            None, which means the template is loaded from the 'iffcongig.ini' file.
        shuffle : boolean
            Decide wether to shuffle or not the modes order. Default is False
        modalBase : str, optional
            Modal base to use. Default is None, which means the modal base is
            loaded from the 'iffconfig.ini' file.
        n_repetitions : int
            Number of times the command matrix is repeated. Default is 1.

        Returns
        -------
        timedCmdHist : float | ArrayLike
            Final timed command history, including the trigger padding, the
            registration pattern and the command matrix history.
        """
        # Provide manually the cmdMatrixHistory
        if cmdMat is not None:
            trailing_zeros = _np.zeros(
                (cmdMat.shape[0], self._config["IFFUNC"]["trailing_zeros"])
            )
            self._cmdMatrix = cmdMat
            cmdMat = _np.hstack((cmdMat, trailing_zeros))
            self.cmdMatHistory = cmdMat
            self._modeslist = modeslist
            self._modesAmp = modesAmp
            self._template = template
            self._shuffle = shuffle
            self._indexingList = _np.arange(0, len(modeslist), 1)
            self._n_repetitions = n_repetitions
        else:
            self.create_cmd_matrix_history(
                modeslist, modesAmp, template, modalBase, shuffle, n_repetitions
            )

        self.triggPadCmdHist = triggerMat.copy() if triggerMat is not None else None
        self.regPadCmdHist = (
            registrationMat.copy() if registrationMat is not None else None
        )

        # Create the auxiliary command history if needed
        if self.auxCmdHistory is None:
            self.create_aux_cmd_history()

        if self.auxCmdHistory is not None:
            cmdHistory = _np.hstack((self.auxCmdHistory, self.cmdMatHistory))
        else:
            cmdHistory = self.cmdMatHistory
            self._regActs = _np.array([])

        timing = self._config["timing"]
        timedCmdHist = _np.repeat(cmdHistory, timing, axis=1)
        self.timedCmdHistory = timedCmdHist
        return timedCmdHist

    def create_cmd_matrix_history(
        self,
        modeslist: _ot.Optional[_ot.ArrayLike] = None,
        modesAmp: _ot.Optional[float | _ot.ArrayLike] = None,
        template: _ot.Optional[_ot.ArrayLike] = None,
        modalBase: _ot.Optional[str] = None,
        shuffle: bool = False,
        n_repetitions: int = 1,
    ) -> _ot.MatrixLike:
        """
        Creates the command matrix history for the IFF acquisition.

        Parameters
        ----------
        modeslist : ArrayLike
            List of selected modes to use. If no argument is passed, it will
            be loaded from the configuration file iffConfig.ini
        modesAmp : float | ArrayLike
            Amplitude of the modes to be commanded. If no argument is passed,
            it will be loaded from the configuration file iffConfig.ini
        template : ArrayLike
            Template for the push-pull application of the modes. If no argument
            is passed, it will be loaded from the configuration file iffConfig.ini
        modalBase : str, optional
            Modal base to use. Default is None, which means the modal base is
            loaded from the 'iffconfig.ini' file.
        shuffle : bool
            Decides to wether shuffle or not the order in which the modes are
            applied. Default is False
        n_repetitions : int
            Number of times the command matrix is repeated.
            Default is 1.

        Returns
        -------
        cmd_matrixHistory : MatrixLike
            Command matrix history to be applied, with the correct push-pull
            application, following the desired template.
        """
        infoIF = self._config["IFFUNC"]
        modeslist = _np.asarray(
            modeslist if modeslist is not None else infoIF.get("modes_list"), dtype=int
        )
        template = _np.asarray(
            template if template is not None else infoIF.get("template"), dtype=int
        )
        modesAmp = modesAmp if modesAmp is not None else infoIF.get("amplitude")
        zeroScheme = infoIF["trailing_zeros"]

        n_repetitions = (
            n_repetitions
            if n_repetitions is not None
            else infoIF.get("n_repetitions", 1)
        )
        if n_repetitions < 1:
            raise ValueError(f"n_repetitions must be >= 1, got {n_repetitions}")

        self._create_cmd_matrix(modeslist, modalBase)
        A, M = self._cmdMatrix.shape
        n_push_pull = len(template)

        if _np.size(modesAmp) == 1:
            modesAmp = _np.full(M, modesAmp)
        elif _np.size(modesAmp) != M:
            raise ValueError(
                f"Length of modesAmp ({_np.size(modesAmp)}) must be either 1 or"
                f" equal to the number of modes ({M})"
            )

        if shuffle is not False:
            final_cmd_mat = _np.zeros((A, M * n_repetitions))
            final_mlist = _np.zeros(M * n_repetitions, dtype=int)
            final_ilist = _np.zeros(M * n_repetitions, dtype=int)
            final_amps = _np.zeros(len(modesAmp) * n_repetitions)

            for R in range(n_repetitions):
                indexList = _np.arange(M)
                _np.random.shuffle(indexList)

                cmd_matrix = self._cmdMatrix[:, indexList]
                final_cmd_mat[:, R * M : (R + 1) * M] = cmd_matrix
                final_ilist[R * M : (R + 1) * M] = indexList
                final_mlist[R * M : (R + 1) * M] = modeslist[indexList]
                final_amps[R * M : (R + 1) * M] = modesAmp[indexList]

        else:
            final_cmd_mat = _np.tile(self._cmdMatrix, (1, n_repetitions))
            final_mlist = _np.tile(modeslist, n_repetitions)
            final_ilist = _np.tile(_np.arange(len(modeslist)), n_repetitions)
            final_amps = _np.tile(modesAmp, n_repetitions)

        n_frame = len(final_mlist) * n_push_pull
        cmd_matrixHistory = _np.zeros(
            (self._NActs, n_frame + zeroScheme + infoIF["padding_zeros"])
        )
        n_modes = final_cmd_mat.shape[1]

        k = zeroScheme
        for i in range(n_modes):
            # for j in range(n_push_pull):
            #     cmd_matrixHistory.T[k] = final_cmd_mat[:, i] * template[j] * modesAmp[i]
            #     k += 1
            scaled_cmd = (
                final_cmd_mat[:, i : i + 1] * template[_np.newaxis, :] * final_amps[i]
            )
            cmd_matrixHistory[:, k : k + n_push_pull] = scaled_cmd
            k += n_push_pull

        header = {
            "SHUFFLE": shuffle,
            "N_REP": n_repetitions,
        }

        cmdMatHist = _fa(cmd_matrixHistory, header=header)

        self._modeslist = _fa(final_mlist, header=header)
        self._indexingList = _fa(final_ilist, header=header)
        self._modesAmp = _fa(final_amps, header=header)
        self._template = _fa(template)
        self._shuffle = shuffle
        self._n_repetitions = n_repetitions
        self.cmdMatHistory = cmdMatHist.copy()
        return cmdMatHist

    def create_aux_cmd_history(self) -> _ot.Optional[_ot.MatrixLike]:
        """
        Creates the initial part of the final command history matrix that will
        be passed to M4. This includes the Trigger Frame, the first frame to
        have a non-zero command, and the Padding Frame, two frames with high
        rms, useful for setting a start to the real acquisition.

        Result
        ------
        aus_cmdHistory : MatrixLike or None
            The auxiliary command history, which includes the trigger padding
            and the registration pattern. This matrix is used to create the
            final command history to be passed to the DM.
        """
        self._create_trigger_padding() if self.triggPadCmdHist is None else None
        self._create_registration_pattern() if self.regPadCmdHist is None else None

        matrices = [
            m for m in [self.triggPadCmdHist, self.regPadCmdHist] if m is not None
        ]
        aux_cmdHistory = _np.hstack(matrices) if matrices else None

        self.auxCmdHistory = aux_cmdHistory

        return aux_cmdHistory

    def _create_registration_pattern(self) -> None:
        """
        Creates the registration pattern to apply after the triggering and before
        the commands to apply for the IFF acquisition. The information about number
        of trailing zeros, mode(s) and amplitude are read from the 'iffconfig.ini' file.
        """
        infoR = self._config["REGISTRATION"]
        if len(infoR["modes_list"]) == 0:
            self._regActs = infoR["modes_list"]
            return
        self._regActs = infoR["modes_list"]
        self._update_modal_base(infoR["modal_base"])
        zeroScheme = _np.zeros((self._NActs, infoR["trailing_zeros"]))
        regScheme = _np.zeros(
            (self._NActs, len(infoR["template"]) * len(infoR["modes_list"]))
        )
        k = 0
        for mode in infoR["modes_list"]:
            for t in range(len(infoR["template"])):
                regScheme.T[k] = (
                    self._modalBase.T[mode] * infoR["amplitude"] * infoR["template"][t]
                )
                k += 1
        regHist = _np.hstack((zeroScheme, regScheme))
        self.regPadCmdHist = regHist.copy()

    def _create_trigger_padding(self) -> None:
        """
        Function that creates the trigger padding scheme to apply before the
        registration padding scheme. The information about number of zeros,
        mode(s) and amplitude are read from the 'iffconfig.ini' file.
        """
        infoT = self._config["TRIGGER"]
        if len(infoT["modes_list"]) == 0:
            return
        self._update_modal_base(infoT["modal_base"])
        zeroScheme = _np.zeros((self._NActs, infoT["trailing_zeros"]))
        trigMode = self._modalBase[:, infoT["modes_list"]] * infoT["amplitude"]
        triggHist = _np.hstack((zeroScheme, trigMode))
        self.triggPadCmdHist = triggHist.copy()

    def _create_cmd_matrix(self, mlist: int | _ot.ArrayLike, mbase: str = None) -> None:
        """
        Cuts the modal base according the given modes list
        """
        modalbase = mbase or self._config["IFFUNC"]["modal_base"]
        self._update_modal_base(modalbase)
        self._cmdMatrix = self._modalBase[:, mlist]

    def _update_modal_base(self, mbasename: _ot.Optional[str] = None) -> None:
        """
        Updates the used modal base

        Parameters
        ----------
        mbasename : str, optional
            Modal base name to be used. The default is None, which means
            the default `mirror` modal base is used. Other options are 'zonal',
            'hadamard', 'hadamard_892_balanced' (892 actuators only), and a
            user-defined modal base, which must be a .fits file in the
            IFFUNCTIONS_ROOT_FOLDER folder.
        """
        if (mbasename is None) or (mbasename == "mirror"):
            self.modalBaseId = mbasename
            self._modalBase = self.mirror_modes
        elif mbasename == "zonal":
            self.modalBaseId = mbasename
            self._modalBase = self._create_zonal_mat()
        elif mbasename == "hadamard":
            self.modalBaseId = mbasename
            self._modalBase = self._create_hadamard_mat()
        elif mbasename == "hadamard_892_balanced":
            if self._NActs != 892:
                raise ValueError(
                    "hadamard_892_balanced requires exactly 892 actuators"
                )
            from ._hadamard892 import balanced_hadamard_892

            self.modalBaseId = mbasename
            self._modalBase = balanced_hadamard_892()
        elif mbasename == "mirror":
            self.modalBaseId = mbasename
            self._modalBase = self.mirror_modes
        else:
            self.modalBaseId = mbasename
            self._modalBase = self._create_user_mat(mbasename)

    def _create_user_mat(self, name: str = None) -> _ot.MatrixLike:
        """
        Create a user-defined modal base, given the name of the file.
        The file must be a .fits file, and it must be in the
        IFFUNCTIONS_ROOT_FOLDER folder.

        Parameters
        ----------
        name : str
            Name of the file to be used as modal base. The file must be a .fits
            file, and it must be in the IFFUNCTIONS_ROOT_FOLDER folder.

        Returns
        -------
        cmdBase : MatrixLike
            The command matrix to be used as modal base.

        """
        from opticalib.core.root import MODALBASE_ROOT_FOLDER

        if ".fits" not in name:
            name = name + ".fits"
        try:
            mbfile = _os.path.join(MODALBASE_ROOT_FOLDER, name)
            cmdBase = _osu.load_fits(mbfile)
        except FileNotFoundError as f:
            raise f((f"'{name}' not found in {MODALBASE_ROOT_FOLDER}"))
        print(f"Loaded user-defined modal base: `{name}`")
        return cmdBase

    def _create_zonal_mat(self) -> _ot.MatrixLike:
        """
        Create the zonal matrix to use as modal base, with size (nacts, nacts).

        Returns
        -------
        cmdBase : MatrixLike
            The zonal matrix, with size (nacts, nacts).

        """
        cmdBase = _np.eye(self._NActs)
        return cmdBase

    def _create_hadamard_mat(self) -> _ot.MatrixLike:
        """
        Create the hadamard matrix to use as modal base, with size
        (nacts, nacts), removed of piston mode.

        Returns
        -------
        cmdBase : MatrixLike
            The Hadamard matrix, with size (nacts, nacts), removed of
            the piston mode.
        """
        from scipy.linalg import hadamard
        import math

        numb = math.ceil(math.log(self._NActs, 2))
        hadm = hadamard(2**numb)  # 892, 1 segment
        cmdBase = hadm[1 : self._NActs + 1, 1 : self._NActs + 1]
        return cmdBase
