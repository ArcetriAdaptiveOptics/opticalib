"""
Deformable mirror drivers — Alpao, SPLATT, AdOptica, DP, M4AU and PetalMirror
=============================================================================

High-level classes for deformable mirrors from various vendors.  Each
class inherits from :class:`~opticalib.devices._API.base_devices.BaseDeformableMirror`,
which provides configuration lookup, command clamping, logging and data
filing — so only vendor-specific communication is implemented here.

Low-level SDK interaction is delegated to modules under
``opticalib.devices._API``.

"""

import os as _os
import numpy as _np
import time as _time
from opticalib.core import _types as _ot
from opticalib.core import exceptions as _oe
from contextlib import contextmanager as _contextmanager
from opticalib.core import config as _rc
from opticalib.core.root import OPD_IMAGES_ROOT_FOLDER as _opdi
from opticalib.ground.osutils import (
    newtn as _ts,
    save_fits as _sf,
    create_data_folder as _cdf,
)
from opticalib.ground.logger import SystemLogger as _SL


from ._API.dms.piAPI import BasePetalMirror


class PetalMirror(BasePetalMirror):
    """
    High level interface of the Petal Mirror.

    The PetalMirror (PTM) is the segmented active mirror at the heart of the
    ADONI-STILES `Petalometer Testbench`. The PTM has 6 actuated segments, each
    with 3 piezo actuators, which control Piston, Tip and Tilt. The 7th, central,
    segment is a hexagonal reference surface.
    """

    def __init__(self, ip_addresses: _ot.Optional[list[str]] = None):
        """The Constructor"""
        self._name = "PetalDM"
        self._logger = _SL(the_class=__class__)
        super().__init__(ip_addresses)

    def get_shape(self) -> _ot.ArrayLike:
        """
        Retrieve the actuators positions
        """
        return self._read_act_position()

    def set_shape(
        self,
        cmd: _ot.ArrayLike,
        differential: bool = False,
        *,
        slaving: bool | str = False,
    ) -> None:
        """
        Applies the given command to the DM actuators.

        Parameters
        ----------
        cmd : ArrayLike
            The command to be applied to the DM actuators, of lenght equal
            the number of actuators.
        differential : bool, optional
            If True, the command will be applied as a differential command
            with respect to the current shape (default is False).
        slaving : bool | str, optional
            Slaving option for the input command. If ``True``, the slaving method
            is chosen automatically; if a string is provided, it is used as method.
        """
        cmd = self._apply_slaving(cmd=cmd, slave=slaving)
        self._mirror_command(cmd, differential)

    def upload_cmd_history(
        self, tcmdhist: _ot.MatrixLike, *, slaving: bool | str = False
    ) -> None:
        """
        Uploads the (timed) command history to the DM.

        Parameters
        ----------
        tcmdhist : _ot.MatrixLike
            The command history to be uploaded, of shape (n_acts, nmodes).
        slaving : bool | str, optional
            Slaving option for the input command history. If ``True``, the slaving method
            is chosen automatically; if a string is provided, it is used as method.
            Default is False.
        """
        if not _ot.isinstance_(tcmdhist, "MatrixLike"):
            self._logger.error(
                f"MatrixError: Expecting a 2D Matrix of shape (n_acts, nmodes), got instead: {tcmdhist.shape}"
            )
            raise _oe.MatrixError(
                f"Expecting a 2D Matrix of shape (n_acts, nmodes), got instead: {tcmdhist.shape}"
            )
        tcmdhist = self._apply_slaving(cmd=tcmdhist, slave=slaving)
        self._cmd_history = tcmdhist
        self._logger.info(f"Loaded Timed command history of shape {tcmdhist.shape}")

    def run_cmd_history(
        self,
        wfs: _ot.Optional[_ot.InterferometerDevice | _ot.WFSDevice] = None,
        save: _ot.Optional[str] = None,
        **setshape_kwargs: dict[str, _ot.Any],
    ) -> None:
        """
        Runs the loaded command history on the DM.

        Parameters
        ----------
        wfs : InterferometerDevice | WFSDevice, optional
            The wavefront sensor device to be used for acquiring images during the command history run.
        save : str, optional
            If provided, the data will be saved in a folder with this name, instead of a freshly
            generated timestamp.
        **setshape_kwargs
            ``differential`` (bool, default True): apply the commands as
            differential commands; ``slaving`` (bool | str, default False):
            slaving option for the input commands.

        Returns
        -------
        tn : str or None
            Tracking number of the acquired data, if any.
        """
        self._logger.info("Starting to run the command history")
        tn = None
        slaving = setshape_kwargs.pop("slaving", False)
        differential = setshape_kwargs.pop("differential", True)
        iff_config = _rc.get_iff_config(key=None)

        if self._cmd_history is None:
            self._logger.error("MatrixError: No Command History to run!")
            raise _oe.MatrixError("No Command History to run!")

        else:
            if wfs is not None:
                if save is None:
                    datafold, tn = _cdf(basepath=_opdi, get_tn=True)
                else:
                    tn = save
                    datafold = _os.path.join(_opdi, tn)
                    _os.makedirs(datafold, exist_ok=True)
                print(f"{tn} - {self._cmd_history.shape[-1]} images to go.")

            self._logger.info(f"Acquiring {tn} - {self._cmd_history.shape[-1]} images")

            # Getting starting position for differential commands
            s = self.get_shape()

            # Main loop for running the history
            for i, cmd in enumerate(self._cmd_history.T):
                print(f"{i+1}/{self._cmd_history.shape[-1]}", end="\r", flush=True)

                if differential:
                    cmd = cmd + s
                self.set_shape(cmd, **setshape_kwargs, slaving=slaving)

                if wfs is not None:
                    _time.sleep(iff_config["sequential_delay"])
                    img = wfs.acquire_map()
                    _sf(_os.path.join(datafold, f"image_{i:05d}.fits"), img)

            # Return to starting position
            self.set_shape(s)
            return tn

    def disable_servos(self):
        """
        Disables the servos for all segments.
        """
        for k, dev in enumerate(self._devices):
            self._logger.info(f"Disabling servos for segment {k}")
            dev.SVO({"1": 0, "2": 0, "3": 0})
            dev.checkerror()

    def enable_servos(self):
        """
        Enables the servos for all segments.
        """
        for k, dev in enumerate(self._devices):
            self._logger.info(f"Enabling servos for segment {k}")
            dev.SVO({"1": 1, "2": 1, "3": 1})
            dev.checkerror()


from ._API.dms.micAPI import BaseAdOpticaDm


class AdOpticaDm(BaseAdOpticaDm):
    """
    AdOptica Deformable Mirror interface.

    Used with the AdOptica AO Client. In use for the DP, and will later be used for M4.
    """

    def __init__(self, tn: _ot.Optional[str] = None):
        """The Constructor"""
        self._name = "AdOpticaDM"
        self._cmd_history = None
        super().__init__(tn)
        self._last_cmd = self.get_current_shape()

    @property
    def m2c_is_zonal(self) -> bool:
        """
        Check if the current modal base is zonal.

        Returns
        -------
        bool
            True if the current modal base is zonal, False otherwise.
        """
        return self._check_current_modal_base() == "zonal"

    def update_internal_m2c(self) -> None:
        """
        Update the internal M2C matrix to match the current M2C matrix from the
        AO client.
        """
        if self._has_m2c_changed():
            self._logger.info(
                "M2C matrix has changed, updating internal representation."
            )
            self._modal_base = self._aoClient.aoSystem.sysConf.gen.M2CMatrix

    def get_shape(self):
        """
        Retrieve the actuators positions
        """
        if self.m2c_is_zonal:
            pos = self._aoClient.getPosition()
        else:
            pos = self.get_current_shape("modal")

        return pos

    def get_current_shape(self, how: str | None = None):
        """
        Retrieve the last applied shape command, either in zonal or modal form.

        Parameters
        ----------
        how : str, optional
            Specifies the form of the shape to retrieve:
            - "zonal": returns the actuator command.
            - "modal": returns the applied shape in modal form.
            - None: uses the current modal base to determine the form.
        """
        match how:
            case "zonal":
                return self._aoClient.getActCmd()
            case "modal":
                return _np.asarray(self._aoClient.getSPApplied().setpoint)
            case None:
                self.get_current_shape(self._check_current_modal_base())
            case _:
                raise ValueError(f"Unknown `how` value: {how}")

    def mirror_recovery(self):
        """
        Initiates the mirror recovery procedure.

        This procedure is used to recover the mirror to a safe state in case of
        errors or unexpected behavior.
        """
        self._aoClient.mirrorRecovery()

    def set_to_initial_shape(self):
        """
        Set the DM to its initial shape (bias position).
        """
        last_cmd = self._last_cmd.copy()
        self.set_shape(-last_cmd, differential=True, incremental=10)

    def set_shape(
        self,
        cmd: _ot.ArrayLike | list[float],
        differential: bool = False,
        incremental: float | int = False,
        *,
        slaving: bool | str = False,
    ) -> None:
        """
        Applies the given command to the DM actuators.

        Parameters
        ----------
        cmd : ArrayLike | list[float]
            The command to be applied to the DM actuators, of lenght equal
            the number of actuators.
        differential : bool, optional
            If True, the command will be applied as a differential command
            with respect to the current shape (default is False).
        incremental: float|int, optional
            If provided, the command will be applied incrementally in steps of
            size `incremental` (if <1) or in `N=incremental` steps (if >1)
            (default is False, meaning the command is applied in one go).

            If incremental is positive, the command is applied from the current
            shape to the target shape, while if negative, it is applied in reverse
            (so, if a `lastCmd` is available, it returns to it, else it goes to 0 cmd).
        slaving : bool | str, optional
            Slaving option for the input command. If ``True``, the slaving method
            is chosen automatically; if a string is provided, it is used as method.
        """
        cmd = cmd.copy()

        if not len(cmd) == self.n_acts:
            raise _oe.CommandError(
                f"Command length {len(cmd)} does not match the number of actuators {self.n_acts}."
            )
        cmd = self._apply_slaving(cmd=cmd, slave=slaving)

        fc1 = self._get_skip_counter()

        # Incremental case
        if incremental:

            # Compute increment
            # Determine direction and number of steps
            positive = True if incremental > 0 else False
            if abs(incremental) >= 1.0:
                # incremental is number of steps
                n_steps = int(abs(incremental))
                step_fraction = 1.0 / n_steps
            else:
                # incremental is step size
                step_fraction = abs(incremental)
                n_steps = int(_np.ceil(1.0 / step_fraction))

            # Create iteration (reverse if incremental is negative)
            dc = (
                range(1, n_steps + 1)
                if incremental > 0
                else reversed(range(1, 1 + n_steps))
            )
            incremental = step_fraction

            # Differential case
            if differential:
                for i in dc:
                    if i * incremental >= 1.0:
                        self._aoClient.mirrorCommand(cmd + self._last_cmd)
                    else:
                        self._aoClient.mirrorCommand(
                            self._last_cmd + (cmd * i * incremental)
                        )
                cmd = (self._last_cmd + cmd) if positive else (self._last_cmd - cmd)

            # Absolute case
            else:
                for i in dc:
                    if i * incremental >= 1.0:
                        self._aoClient.mirrorCommand(cmd)
                    else:
                        self._aoClient.mirrorCommand(cmd * i * incremental)
                cmd = cmd if positive else _np.zeros(self.n_acts)

        # Not incremental case
        else:
            if differential:
                cmd += self._last_cmd
            self._aoClient.mirrorCommand(cmd)

        _time.sleep(0.2)  # needed to get fc updated
        fc2 = self._get_skip_counter()
        if not fc2 == fc1:
            self._logger.error(f"FRAME SKIPPED.")
        else:
            self._last_cmd = cmd.copy()

    def upload_cmd_history(
        self,
        tcmdhist: _ot.MatrixLike,
        looped: bool = False,
        *,
        slaving: bool | str = False,
    ) -> None:
        """
        Uploads the (timed) command history in the DM. if `for_triggered` is true,
        then it is loaded direclty in the AO client for the triggere mode run.

        Parameters
        ----------
        tcmdhist : _ot.MatrixLike
            The command history to be uploaded, of shape (used_acts, nmodes).
        looped : bool, optional
            If True, the command history will be uploaded in a looped manner
            (default is False).
        slaving : bool | str, optional
            Slaving option for the input command history. If ``True``, the slaving method
            is chosen automatically; if a string is provided, it is used as method.
            Default is False.
        """
        if not _ot.isinstance_(tcmdhist, "MatrixLike"):
            raise _oe.MatrixError(
                f"Expecting a 2D Matrix of shape (used_acts, nmodes), got instead: {tcmdhist.shape}"
            )
        tcmdhist = tcmdhist + self._last_cmd[:, None]
        tcmdhist = self._apply_slaving(cmd=tcmdhist, slave=slaving)
        trig = _rc.get_iff_config(None)["triggered_mode"]
        self._cmd_history = tcmdhist.copy()
        if trig is not False:
            self._aoClient.timeHistoryUpload(tcmdhist, tHistLoop=looped)
        self._logger.info(f"Command History uploaded to the {self._name} DM.")
        print("Command History uploaded!")

    def run_cmd_history(
        self,
        wfs: _ot.Optional[_ot.InterferometerDevice | _ot.WFSDevice] = None,
        save: _ot.Optional[str] = None,
        trigger_dict: dict[str, _ot.Any] | bool = None,
        **setshape_kwargs: dict[str, _ot.Any],
    ) -> None:
        """
        Runs the loaded command history on the DM. If `trigger_dict` is not None,
        it must contain the low level arguments for the `aoClient.timeHistoryRun`
        function.

        Parameters
        ----------
        wfs : _ot.InterferometerDevice | _ot.WFSDevice, optional
            The wavefront sensor device to be used for acquiring images during the command history run.
        differential : bool, optional
            If True, the commands will be applied as differential commands (default is True).
        slaving : bool | str, optional
            Slaving option for the input command. If ``True``, the slaving method
            is chosen automatically; if a string is provided, it is used as method.

            Note: it works only in sequential mode, not in triggered mode.
            Default is False.
        trigger_dict : bool | dict[str, _ot.Any], optional
            If None, whether it will run in triggered mode and the parameters
            will be determined by the configuration.

            If not None, a dictionary must be provided, containing the keys
            'freq', 'wait', and 'delay' for the triggered mode.
        sequential_delay : int | float, optional
            The delay between each command execution in seconds (only if not in
            triggered mode).
        save : str, optional
            If provided, the command history will be saved with this name as a timestamp.
        """
        dmifconf = _rc.get_iff_config(key=None)

        if trigger_dict is not None:
            triggered = trigger_dict
        else:
            triggered = dmifconf["triggered_mode"]

        sequential_delay = dmifconf["sequential_delay"]
        differential: bool = setshape_kwargs.pop("differential", True)
        slaving: bool | str = setshape_kwargs.pop("slaving", False)

        if triggered is not False:
            cc1 = self._get_clip_counter()

            for arg in triggered.keys():
                if not arg in ["frequency", "start_delay"]:
                    raise _oe.CommandError(
                        f"Invalid argument '{arg}' in triggered commands."
                    )

            if self._cmd_history is None:
                raise _oe.CommandError("No Command History uploaded!")

            freq = triggered.get("frequency", 1.0)
            tdelay = triggered.get("start_delay", 0.1)
            ins = self._last_cmd.copy()
            self._logger.info("Executing Command history")
            nframes = self._cmd_history.shape[-1]

            self._aoClient.timeHistoryRun(freq, 0, tdelay)

            if wfs is not None:
                with wfs.triggered():
                    wfs.capture(nframes - 2, save)

            cc2 = self._get_clip_counter()

            if not cc2 == cc1:
                self._logger.warning(f"{cc2 - cc1} Frames clipped.")

            self.set_shape(ins)
            self._logger.info("Command history execution completed")

            return None

        else:
            if self._cmd_history is None:
                raise _oe.CommandError("No Command History uploaded!")
            else:
                tn = None

                if wfs is not None:

                    if save is None:
                        datafold, tn = _cdf(basepath=_opdi, get_tn=True)
                    else:
                        tn = save
                        datafold = _os.path.join(_opdi, tn)
                        _os.makedirs(datafold, exist_ok=True)

                    print(f"{tn} - {self._cmd_history.shape[-1]} images to go.")

                s = self.get_shape() - self._bias_cmd # FIXME

                self._logger.info("Executing Command history")

                for i, cmd in enumerate(self._cmd_history.T):
                    print(f"{i+1}/{self._cmd_history.shape[-1]}", end="\r", flush=True)

                    if differential:
                        cmd = cmd + s

                    self.set_shape(cmd, **setshape_kwargs, slaving=slaving)

                    if wfs is not None:
                        _time.sleep(sequential_delay)
                        img = wfs.acquire_map()
                        path = _os.path.join(datafold, f"image_{i:05d}.fits")
                        _sf(path, img)

                self._logger.info("Command history execution completed")
                self.set_shape(s) # Restore the original shape

            return tn

    def stop_cmd_history(self):
        """Stop the command history execution."""
        if self._aoClient is not None:
            self._aoClient.timeHistoryStop()
        self._logger.info("Command history execution stopped.")

    def __repr__(self):
        return f"{self._name}(n_segments={self.n_segments}, n_acts_per_segment={self.n_acts_per_segment})"


class DP(AdOpticaDm):
    """
    Deformable Mirror interface for the Deformable Platform (DP) of the ELT.

    Used with the AdOptica AO Client.
    """

    def __init__(self, tn: _ot.Optional[str] = None):
        """The Constructor"""
        self._logger = _SL(the_class=__class__)
        super().__init__(tn)
        self._name = self._name.replace("DM", " DP")
        self._init_slaving_ids()
        self.bufferData = None
        self.is_segmented = True
        self.n_segments: int = 2
        self.n_acts_per_segment: int = 111

    @_contextmanager
    def read_buffer(
        self, segment: int = 0, npoints_per_cmd: int = 100, total_frames: int = None
    ):
        """
        Context manager for reading internal buffers of the DP DM during operations.

        The buffer data is acquired while executing commands within the context,
        and stored in `self.bufferData` upon exit.

        Parameters
        ----------
        segment : int, optional
            Segment number to read from (0 or 1 for DP, default: 0)
        npoints_per_cmd : int, optional
            Number of data points to acquire per command (default: 100)
        total_frames : int, optional
            Total number of frames to read (default: None, meaning use command history length)

        Yields
        ------
        dict
            A dictionary that will be populated with buffer results


        Example
        -------
        >>> with dm.read_buffer(npoints_per_cmd=150) as buf:
        ...     dm.run_cmd_history(wfs=myWFS, save='test_run')
        >>> print(buf['actPos'].shape)  # Access the buffer data
        (111, 33300)
        >>> # Or access via class attribute
        >>> print(dm.bufferData['actPos'].shape)
        """
        # Setup: Configure and start buffer acquisition
        subsys_nacts = 111
        if self._cmd_history is not None:
            totframes = self._cmd_history.shape[-1]
        elif total_frames is not None:
            totframes = total_frames
        else:
            raise _oe.BufferError(
                "Missing `total_frames` value: either load a command history or provide the variable's value"
            )
        triggered = _rc.get_iff_config(key=None).get("triggered_mode")
        if triggered is not False:
            thistfreq = triggered.get("frequency", 1.0)
        if segment == 0:
            subsys = self._aoClient.aoSystem.aoSubSystem0
        else:
            subsys = self._aoClient.aoSystem.aoSubSystem1
        buffer_len = npoints_per_cmd * totframes + (subsys_nacts * 2)  # Extra margin
        clockfreq = subsys.sysConf.gen.cntFreq
        thistdecim = int(clockfreq / thistfreq)
        diagdecim = int(thistdecim / npoints_per_cmd)

        subsys.support.diagBuf.config(
            _np.r_[0:subsys_nacts],
            buffer_len,
            "mirrActMap",
            decFactor=diagdecim,
            startPointer=0,
        )
        self._logger.info(
            f"DP Buffer readout configured: {buffer_len} samples at {clockfreq/diagdecim:1.2f} Hz"
        )
        self._logger.info("Starting DP Buffer readout")
        subsys.support.diagBuf.start()

        # Create a result container that will be populated on exit
        result = {}

        try:
            # Yield control back to the caller
            # Here you can call e.g. `run_cmd_history`
            yield result

        finally:
            # Cleanup: Stop acquisition and read data
            subsys.support.diagBuf.waitStop()
            bufData = subsys.support.diagBuf.read()
            self._logger.info("DP Buffer readout completed")
            # Process the buffer data
            keys = [
                "globCounter",  #  0
                "statusBits",  #  1
                "ADCHigh",  #  2
                "ADCLow",  #  3
                "actPos",  #  4
                "posError",  #  5
                "preshapedBiadCmd",  #  6
                "preshapedBiadForce",  #  7
                "newFFcmd",  #  8
                "newFFforce",  #  9
                "controlPropForce",  # 10
                "controlDerivForce",  # 11
                "controlIntegForce",  # 12
                "dynamicFFmassForce",  # 13
                "dynamicFFdampForce",  # 14
                "dynamicFFposForce",  # 15
                "actForce",  # 16
            ]

            # Pre-allocating the buffer matrices and dtypes
            first_channel = bufData["ch0000"]
            for key, idx in zip(keys, range(first_channel.shape[1])):
                result[key] = _np.empty(
                    (first_channel.shape[0], subsys_nacts),
                    dtype=first_channel[:, idx].dtype,
                )

            for act_idx in range(subsys_nacts):
                tmp = bufData[f"ch{act_idx:04d}"]
                for key, idx in zip(keys, range(tmp.shape[1])):
                    result[key][:, act_idx] = tmp[:, idx]

            # Store in both the yielded dict and class attribute
            self.bufferData = result.copy()


class M4AU(AdOpticaDm):
    """
    Deformable Mirror interface for the M4 Auxiliary Unit (M4AU) of the ELT.

    Used with the AdOptica AO Client.
    """

    def __init__(self, tn: _ot.Optional[str] = None):
        """The Constructor"""
        try:
            m4au_config = _rc.get_device_config("DEFORMABLE.MIRRORS", "M4AU")
            tracknum = m4au_config.get("tn", None)
        except KeyError:
            tracknum = tn
        
        self._logger = _SL(__class__)
        super().__init__(tn if tn is not None else tracknum)
        self._name = self._name.replace("DM", " M4AU")
        self._init_slaving_ids("M4AU")
        self.is_segmented = True
        self.n_segments = 6
        self.n_acts_per_segment = 892


from ._API.dms.alpaoAPI import BaseAlpaoMirror


class AlpaoDm(BaseAlpaoMirror):
    """
    Alpao Deformable Mirror interface.

    Communicates with the hardware either directly via the Alpao SDK
    (``asdk`` module) or through the ``plico_dm`` backend, via
    :class:`~opticalib.devices._API.alpaoAPI.BaseAlpaoMirror`.

    Parameters
    ----------
    nacts : int or str
        Number of actuators of the DM. Required: it is used to resolve the
        ``Alpao{nacts}`` block in the configuration file (where
        ``serial_number``/``sdk_folder_path``/``acfg_path`` or
        ``plico_ip``/``plico_port`` may be defined), and to validate the
        actuator count reported back once connected.
    serial_number : str, optional
        Hardware serial number of the DM (e.g. ``"BAXXX"``), for the native
        SDK backend. If ``None``, it is read from the ``Alpao{nacts}``
        configuration block. Ignored when *use_plico* is ``True``.
    """

    def __init__(
        self,
        nacts: int | str | None = None,
        serial_number: _ot.Optional[str] = None,
        sdk_folder_path: str | None = None,
        acfg_path: str | None = None,
        use_plico: bool = False,
        plico_ip: str | None = None,
        plico_port: int | None = None,
        *,
        reset_on_startup: bool = True,
        reset_on_close: bool = False,
    ):
        """
        Initialise the Alpao DM hardware connection.

        It can either be connected directly through the Alpao SDK, or via the
        ``plico_dm`` backend.

        Parameters
        ----------
        nacts : int or str, optional
            Number of actuators. If passed down, it is used to resolve the
            ``Alpao{nacts}`` block in the configuration file and to validate the
            actuator count reported back once connected. If not passed, the number
            of actuators is retrieved from the actual connected DM.
        serial_number : str, optional
            Hardware serial number of the DM, for the native SDK backend. If
            not provided, it is read from the ``Alpao{nacts}`` block of the
            configuration file. Ignored when *use_plico* is ``True``.
        sdk_folder_path : str, optional
            Path to the Alpao SDK folder. Falls back to the ``Alpao{nacts}``
            configuration block when not given.
        acfg_path : str, optional
            Path to the Alpao configuration file. Required (directly or via
            the ``Alpao{nacts}`` configuration block) for the SDK backend.
        use_plico : bool, optional
            Whether to use the Plico backend for the DM connection. Default is False.
        plico_ip : str, optional
            IP address for the Plico backend. Required if *use_plico* is True.
        plico_port : int, optional
            Port for the Plico backend. Required if *use_plico* is True.
        reset_on_startup : bool, optional
            Whether to reset the DM to zero position on startup. Default is True.
        reset_on_close : bool, optional
            Whether to reset the DM to zero position on close. Default is False.
        """
        self._logger = _SL(the_class=__class__)
        self._reset_on_close = bool(reset_on_close)
        self._reset_on_startup = bool(reset_on_startup)
        super().__init__(
            nacts,
            (serial_number, sdk_folder_path, acfg_path),
            (use_plico, plico_ip, plico_port),
        )
        self._init_slaving_ids()
        if self._reset_on_startup:
            self.set_zeros_to_acts()
        self.has_slaved_acts = len(self._slave_ids) > 0

    def get_shape(self) -> _ot.ArrayLike:
        """Retrieve the actuators positions."""
        return super().get_shape()

    def set_shape(
        self,
        cmd: _ot.ArrayLike,
        differential: bool = False,
        *,
        slaving: bool | str = False,
    ) -> None:
        """
        Applies the given command to the DM actuators.

        Parameters
        ----------
        cmd : numpy.ndarray
            Command to be applied to the actuators.
        differential : bool, optional
            If True, the command is applied differentially (added to the current shape).
        slaving : bool | str, optional
            Slaving option for the input command. If ``True``, the slaving method
            is chosen automatically; if a string is provided, it is used as method.
        """
        cmd = self._apply_slaving(cmd=cmd, slave=slaving)
        if differential:
            shape = self.get_shape()
            cmd = cmd + shape
        self._check_cmd_integrity(cmd)
        super().set_shape(cmd)

    def set_zeros_to_acts(self):
        """
        Set all actuators to zero position.
        """
        zero = _np.zeros(self.n_acts)
        self.set_shape(zero)

    def upload_cmd_history(
        self, tcmdhist: _ot.MatrixLike, *, slaving: bool | str = False
    ) -> None:
        """
        Upload a command history to the DM.

        Parameters
        ----------
        tcmdhist : numpy.ndarray
            Command history to be uploaded. Should be a 2D matrix of shape
            (nacts, nmodes).
        slaving : bool | str, optional
            Slaving option for the input command history. If ``True``, the slaving method
            is chosen automatically; if a string is provided, it is used as method.
        """
        if not _ot.isinstance_(tcmdhist, "MatrixLike"):
            raise _oe.MatrixError(
                f"Expecting a 2D Matrix of shape (nacts, nmodes), got instead: {tcmdhist.shape}"
            )
        tcmdhist = self._apply_slaving(cmd=tcmdhist, slave=slaving)
        self._cmd_history = tcmdhist

    def run_cmd_history(
        self,
        wfs: _ot.Optional[_ot.InterferometerDevice | _ot.WFSDevice] = None,
        save: str = None,
        **setshape_kwargs: dict[str, _ot.Any],
    ) -> str:
        """
        Runs the command history on the DM.

        Parameters
        ----------
        wfs : InterferometerDevice | WFSDevice, optional
            Wavefront sensor device to acquire images.
        save : str, optional
            Directory to save the acquired images.
        differential : bool, optional
            If True, the command is applied differentially (added to the current shape).
        slaving : bool | str, optional
            Slaving option for the input command. If ``True``, the slaving method
            is chosen automatically; if a string is provided, it is used as method.
            Default is False.

        Returns
        -------
        tn : str
            Tracking number of the directory where the images are saved.

        """
        delay: float = _rc.get_iff_config(key=None).get("sequential_delay", 0.0)
        differential: bool = setshape_kwargs.get("differential", True)
        slaving: bool | str = setshape_kwargs.get("slaving", False)

        if self._cmd_history is None:
            raise _oe.MatrixError("No Command History to run!")

        s = self.get_shape()

        if isinstance(wfs, tuple):
            import types

            if isinstance(wfs[0], (types.FunctionType, types.MethodType)):
                tn = []
                for i, cmd in enumerate(self._cmd_history.T):
                    if differential:
                        cmd = cmd + s
                    self.set_shape(cmd, slaving=slaving)
                    if wfs is not None:
                        _time.sleep(delay)
                        img = wfs[0](*wfs[1:])
                        tn.append(img)

        else:
            if wfs is not None:
                if save is None:
                    datafold, tn = _cdf(basepath=_opdi, get_tn=True)
                else:
                    tn = save
                    datafold = _os.path.join(_opdi, tn)
                    _os.makedirs(datafold, exist_ok=True)
                print(f"{tn} - {self._cmd_history.shape[-1]} images to go.")
            else:
                tn = None

            for i, cmd in enumerate(self._cmd_history.T):
                print(f"{i+1}/{self._cmd_history.shape[-1]}", end="\r", flush=True)

                if differential:
                    cmd = cmd + s
                self.set_shape(cmd, slaving=slaving)

                if wfs is not None:
                    _time.sleep(delay)
                    img = wfs.acquire_map()
                    _sf(_os.path.join(datafold, f"image_{i:05d}.fits"), img)

        # get back to the starting shape
        self.set_shape(s, slaving=slaving)
        return tn

    def visualize_shape(self, cmd: _ot.ArrayLike = None, **kwargs: dict[str, _ot.Any]):
        """
        Visualizes the command amplitudes on the mirror's actuators.

        Parameters
        ----------
        cmd : np.array, optional
            Command to be visualized on the mirror's actuators. If none, will plot
            the current position of the actuators.

        Returns
        -------
        numpy.ndarray
            Processed shape based on the command.
        """
        from matplotlib import pyplot as plt

        if self.act_coord is None:
            raise _oe.DeviceAttributeError(
                f"Actuator coordinates are not available for {self._name}.",
                attribute="act_coord",
                obj=self,
            )

        size = (120 * 97) / self.n_acts

        plt.figure(figsize=(7, 6))

        if cmd is None:
            cmd = _np.zeros(self.n_acts)

            for i, (x, y) in enumerate(self.act_coord):
                plt.annotate(
                    str(i),
                    (x, y),
                    textcoords="offset points",
                    xytext=(3, 3),
                    ha="left",
                    va="bottom",
                    fontsize=7,
                    color="black",
                )

        plt.scatter(self.act_coord[:, 0], self.act_coord[:, 1], c=cmd, s=size, **kwargs)

        plt.xlabel(r"$x$ $[px]$")
        plt.ylabel(r"$y$ $[px]$")
        plt.title(f"DM {self.n_acts} Actuator's Coordinates")
        plt.colorbar()
        plt.show()

    def __repr__(self):
        return f"{self._name}(n_acts={self.n_acts}, serial='{self.serial_number}')"


from ._API.dms.splattAPI import SPLATTEngine


class SplattDm(SPLATTEngine):
    """
    SPLATT deformable mirror interface.
    """

    def __init__(self, ip: str = None, port: int = None):
        """The Constructor"""
        self._logger = _SL(the_class=__class__)
        self._name = "Splatt"
        super().__init__(ip, port)
        self.baseDataPath = _opdi
        self.ref_act = 16
        self._init_slaving_ids()

    def get_shape(self):
        shape = self.get_position()
        return shape

    def set_shape(
        self,
        cmd: _ot.ArrayLike,
        differential: bool = False,
        *,
        slaving: bool | str = False,
    ) -> None:
        cmd = self._apply_slaving(cmd=cmd, slave=slaving)
        if differential:
            lastCmd = self.get_position_command()
            cmd = cmd + lastCmd
        self._check_cmd_integrity(cmd)
        self.set_position(cmd)

    def upload_cmd_history(
        self, tcmdhist: _ot.MatrixLike, *, slaving: bool | str = False
    ) -> None:
        """
        Upload a command history to the DM.

        Parameters
        ----------
        tcmdhist : MatrixLike
            Command history, of shape (n_acts, nmodes).
        slaving : bool | str, optional
            Slaving option for the input command history. If ``True``, the slaving method
            is chosen automatically; if a string is provided, it is used as method.
        """
        if not _ot.isinstance_(tcmdhist, "MatrixLike"):
            raise _oe.MatrixError(
                f"Expecting a 2D Matrix of shape (used_acts, nmodes), got instead: {tcmdhist.shape}"
            )
        tcmdhist = self._apply_slaving(cmd=tcmdhist, slave=slaving)
        self._cmd_history = tcmdhist

    def run_cmd_history(
        self,
        wfs: _ot.Optional[_ot.InterferometerDevice | _ot.WFSDevice] = None,
        save: _ot.Optional[str] = None,
        **setshape_kwargs: _ot.Any,
    ) -> str:
        """
        Runs the loaded command history on the DM.

        Parameters
        ----------
        wfs : InterferometerDevice | WFSDevice, optional
            Sensor used to acquire one frame per command.
        save : str, optional
            Tracking number of the folder where the data are saved.
        **setshape_kwargs
            ``differential`` (bool, default True), ``slaving`` (bool | str,
            default False), ``delay`` (float, default 0.2): seconds to wait
            before each acquisition, ``read_buffers`` (bool, default False):
            also read the internal buffers at each command.

        Returns
        -------
        tn : str
            Tracking number of the data folder.
        """
        differential: bool = setshape_kwargs.pop("differential", True)
        slaving: bool | str = setshape_kwargs.pop("slaving", False)
        delay: int | float = setshape_kwargs.pop("delay", 0.2)
        read_buffers: bool = setshape_kwargs.pop("read_buffers", False)
        if self._cmd_history is None:
            raise _oe.MatrixError("No Command History to run!")
        else:
            tn = _ts() if save is None else save
            print(f"{tn} - {self._cmd_history.shape[-1]} images to go.")
            datafold = _os.path.join(self.baseDataPath, tn)
            s = self.get_position_command()  # self.flatPos # self.get_shape()
            if read_buffers is True:
                delay = 0.0
            if not _os.path.exists(datafold) and wfs is not None:
                _os.mkdir(datafold)
            for i, cmd in enumerate(self._cmd_history.T):
                print(f"{i+1}/{self._cmd_history.shape[-1]}", end="\r", flush=True)
                if differential:
                    cmd = cmd + s
                self.set_shape(cmd, slaving=slaving)
                if read_buffers is True:
                    pos, cur, bufTN = self.read_buffers(external=True, n_samples=300)
                    path = _os.path.join(datafold, f"buffer_{i:05d}.fits")
                    hdr_dict = {"BUF_TN": str(bufTN)}
                    _sf(path, [pos, cur], hdr_dict)
                if wfs is not None:
                    _time.sleep(delay)
                    img = wfs.acquire_map()
                    path = _os.path.join(datafold, f"image_{i:05d}.fits")
                    _sf(path, img)
        self.set_shape(s)
        return tn

    def plot_command(self, cmd: _ot.ArrayLike) -> None:
        self.plot_splatt_vec(cmd)

    def send_buffer_command(
        self, cmd: _ot.ArrayLike, differential: bool = False, delay: int | float = 1.0
    ) -> str:
        # cmd is a command relative to self.flatPos
        if differential:
            lastCmd = self.get_position_command()
            cmd = cmd + lastCmd
        self._check_cmd_integrity(cmd)
        cmd = cmd.tolist()
        tn = self._eng.read(f"prepareCmdHistory({cmd})")
        # if accelerometers is not None:
        #   accelerometers.start_schedule()
        self._eng.oneway_send(f"pause({delay}); sendCmdHistory(buffer)")
        return tn

    def integrate_position(self, Nits: int = 3):
        self._eng.send(f"splattIntegrateMeasPos({Nits})")

    def _check_cmd_integrity(self, cmd: _ot.ArrayLike) -> None:
        pos = cmd + self.flatPos
        if _np.max(pos) > 1.2e-3:
            raise _oe.CommandError(
                f"End position is too high at {_np.max(pos)*1e+3:1.2f} [mm]"
            )
        if _np.min(pos) < 450e-6:
            raise _oe.CommandError(
                f"End position is too low at {_np.min(pos)*1e+3:1.2f} [mm]"
            )

    def __repr__(self):
        return f"{self._name}(n_acts={self.n_acts})"


from ._API.dms.nacoAPI import NACOMirror


class NacoDm(NACOMirror):
    """
    NACO Deformable Mirror interface.

    Communicates with the hardware directly via the NACO API
    (``nacoAPI`` module) through :class:`~opticalib.devices._API.dms.nacoAPI.NACOMirror`.
    """

    def __init__(
        self,
        host: str = None,
        port: int | str = None,
        reply_timeout: float | None = None,
    ):
        """
        Initialise the NACO DM hardware connection.

        Parameters
        ----------
        host : str, optional
            Hostname or IP address of the NACO DM.
        port : int or str, optional
            Port number for the NACO DM connection.
        reply_timeout : float, optional
            Reply timeout in seconds for the NACO DM connection.
        """
        self._name = "NacoDm"

        try:
            dm_config = _rc.get_device_config("DEFORMABLE.MIRRORS", self._name) or {}
        except KeyError:
            dm_config = {}
        hostc = dm_config.get("host", None)
        portc = dm_config.get("port", None)
        reply_timeoutc = float(dm_config.get("reply_timeout") or 1.0)

        timeout = reply_timeout or reply_timeoutc
        host = host or hostc
        port = port or portc
        if host is None or port is None:
            raise _oe.DeviceNotFoundError(
                f"Host and/or port for {self._name} not provided and not found in the "
                "configuration file. Either provide them explicitly or configure "
                "them in the configuration file."
            )

        self._logger = _SL(the_class=__class__)
        super().__init__(host, int(port), reply_timeout=timeout)
        self._init_slaving_ids("NacoDm")
        self.set_zeros_to_acts()

    def get_shape(self) -> _ot.ArrayLike:
        """Retrieve the actuators positions."""
        return super().get_shape()

    def set_shape(
        self,
        cmd: _ot.ArrayLike,
        differential: bool = False,
        *,
        slaving: bool | str = False,
    ) -> None:
        """
        Applies the given command to the DM actuators.

        Parameters
        ----------
        cmd : np.array
            Command to be applied to the actuators.
        differential : bool, optional
            If True, the command is applied differentially (added to the current shape).
        slaving : bool | str, optional
            Slaving option for the input command. If ``True``, the slaving method
            is chosen automatically; if a string is provided, it is used as method.
        """
        cmd = self._apply_slaving(cmd=cmd, slave=slaving)
        if differential:
            shape = self.get_shape()
            cmd = cmd + shape
        super()._mirror_command(cmd)

    def set_zeros_to_acts(self):
        """
        Set all actuators to zero position.
        """
        zero = _np.zeros(self.n_acts)
        self.set_shape(zero)

    def upload_cmd_history(
        self,
        tcmdhist: _ot.MatrixLike,
        *,
        slaving: bool | str = False,
    ) -> None:
        """
        Upload a command history to the DM.

        Parameters
        ----------
        tcmdhist : np.array
            Command history to be uploaded. Should be a 2D matrix of shape
            (nacts, nmodes).
        slaving : bool | str, optional
            Slaving option for the input command history. If ``True``, the slaving method
            is chosen automatically; if a string is provided, it is used as method.
        """
        if not _ot.isinstance_(tcmdhist, "MatrixLike"):
            raise _oe.MatrixError(
                f"Expecting a 2D Matrix of shape (nacts, nmodes), got instead: {tcmdhist.shape}"
            )
        tcmdhist = self._apply_slaving(cmd=tcmdhist, slave=slaving)
        self._cmd_history = tcmdhist

    def run_cmd_history(
        self,
        wfs: _ot.Optional[_ot.InterferometerDevice | _ot.WFSDevice] = None,
        save: str = None,
        **setshape_kwargs: dict[str, _ot.Any],
    ) -> str:
        """
        Runs the command history on the DM.

        Parameters
        ----------
        wfs : InterferometerDevice | WFSDevice, optional
            Wavefront sensor device to acquire images.
        save : str, optional
            Directory to save the acquired images.
        differential : bool, optional
            If True, the command is applied differentially (added to the current
            shape). Default is True.
        slaving : bool | str, optional
            Slaving option for the input command. If ``True``, the slaving method
            is chosen automatically; if a string is provided, it is used as method.
            Default is False.

        Returns
        -------
        tn : str or None
            Tracking number of the directory where the images are saved.
        """
        delay: float = _rc.get_iff_config(key=None).get("sequential_delay", 0.0)
        differential: bool = setshape_kwargs.pop("differential", True)
        slaving: bool | str = setshape_kwargs.pop("slaving", False)
        tn = None

        if self._cmd_history is None:
            raise _oe.MatrixError("No Command History to run!")

        s = self.get_shape()

        if isinstance(wfs, tuple):
            import types

            if isinstance(wfs[0], (types.FunctionType, types.MethodType)):
                tn = []
                for i, cmd in enumerate(self._cmd_history.T):
                    if differential:
                        cmd = cmd + s
                    self.set_shape(cmd, slaving=slaving)
                    if wfs is not None:
                        _time.sleep(delay)
                        img = wfs[0](*wfs[1:])
                        tn.append(img)

        else:

            if wfs is not None:
                if save is None:
                    datafold, tn = _cdf(basepath=_opdi, get_tn=True)
                else:
                    tn = save
                    datafold = _os.path.join(_opdi, tn)
                    _os.makedirs(datafold, exist_ok=True)
                print(f"{tn} - {self._cmd_history.shape[-1]} images to go.")

            for i, cmd in enumerate(self._cmd_history.T):
                print(f"{i+1}/{self._cmd_history.shape[-1]}", end="\r", flush=True)

                if differential:
                    cmd = cmd + s
                self.set_shape(cmd, slaving=slaving)

                if wfs is not None:
                    _time.sleep(delay)
                    img = wfs.acquire_map()
                    _sf(_os.path.join(datafold, f"image_{i:05d}.fits"), img)

        # get back to the starting shape
        self.set_shape(s)
        return tn

    def visualize_shape(self, cmd: _ot.ArrayLike = None, **kwargs: dict[str, _ot.Any]):
        """
        Visualizes the command amplitudes on the mirror's actuators.

        Parameters
        ----------
        cmd : np.array, optional
            Command to be visualized on the mirror's actuators. If none, will plot
            the current position of the actuators.

        Returns
        -------
        np.array
            Processed shape based on the command.
        """
        from matplotlib import pyplot as plt

        if self.act_coord is None:
            raise _oe.DeviceAttributeError(
                f"Actuator coordinates are not available for {self._name}.",
                attribute="act_coord",
                obj=self,
            )

        size = (120 * 97) / self.n_acts

        plt.figure(figsize=(7, 6))

        if cmd is None:
            cmd = _np.zeros(self.n_acts)

            for i, (x, y) in enumerate(self.act_coord):
                plt.annotate(
                    str(i),
                    (x, y),
                    textcoords="offset points",
                    xytext=(3, 3),
                    ha="left",
                    va="bottom",
                    fontsize=7,
                    color="black",
                )

        plt.scatter(self.act_coord[:, 0], self.act_coord[:, 1], c=cmd, s=size, **kwargs)

        plt.xlabel(r"$x$ $[px]$")
        plt.ylabel(r"$y$ $[px]$")
        plt.title(f"DM {self.n_acts} Actuator's Coordinates")
        plt.colorbar()
        plt.show()

    def __repr__(self):
        return f"{self._name}(n_acts={self.n_acts})"
