"""
Tests for opticalib.dmutils.slaving module.
"""

from types import SimpleNamespace

import pytest
import numpy as np
from opticalib.dmutils import slaving
from opticalib.core import exceptions as oe


class _FakeDM:
    """Minimal deformable mirror with feed-forward matrix for slaving tests."""

    def __init__(
        self,
        n_acts: int,
        slave_ids: list[int],
        border_ids: list[int] | None = None,
    ):
        """
        Parameters
        ----------
        n_acts : int
            Total number of actuators.
        slave_ids : list[int]
            Indices of slave actuators.
        border_ids : list[int] or None
            Indices of border actuators. If None, defaults to an empty list.
        """
        self.n_acts = n_acts
        self._slaveIds = slave_ids
        self._borderIds = border_ids if border_ids is not None else []

        # Build a tri-diagonal positive-definite stiffness matrix
        ff = np.eye(n_acts, dtype=float) * 2.0
        for i in range(n_acts - 1):
            ff[i, i + 1] = -0.5
            ff[i + 1, i] = -0.5
        self.ff = ff

    @property
    def slave_ids(self) -> list[int]:
        """Slave actuator indices."""
        return self._slaveIds

    @property
    def border_ids(self) -> list[int]:
        """Border actuator indices."""
        return self._borderIds

    def set_shape(self, cmd, differential=False):
        """Apply a command to the DM."""
        pass

    def get_shape(self):
        """Return the current shape."""
        return np.zeros(self.n_acts)

    def upload_cmd_history(self, x):
        """Upload a command history."""
        pass

    def run_cmd_history(self, **kw):
        """Run the stored command history."""
        return "tn"


class _FakeDMNoFF:
    """DM without feed-forward matrix, to test error handling."""

    def __init__(self, n_acts, slave_ids):
        """
        Parameters
        ----------
        n_acts : int
            Total number of actuators.
        slave_ids : list[int]
            Slave actuator indices.
        """
        self.n_acts = n_acts
        self._slaveIds = slave_ids
        self._borderIds = []

    @property
    def slave_ids(self):
        """Slave actuator indices."""
        return self._slaveIds

    @property
    def border_ids(self):
        """Border actuator indices."""
        return self._borderIds

    def set_shape(self, cmd, differential=False):
        """Apply a command to the DM."""
        pass

    def get_shape(self):
        """Return the current shape."""
        return np.zeros(self.n_acts)

    def upload_cmd_history(self, x):
        """Upload a command history."""
        pass

    def run_cmd_history(self, **kw):
        """Run the stored command history."""
        return "tn"


N = 12
SLAVES = [0, 1]
BORDER = [2, 3, 4]
BORDERS = [BORDER, [], None]
METHODS = ["zero-force", "minimum-rms"]


def _rng(seed: int = 0) -> np.random.Generator:
    """Seeded random generator."""
    return np.random.default_rng(seed)


def _spd_k(n: int = N, seed: int = 42) -> np.ndarray:
    """Random symmetric positive-definite stiffness matrix."""
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


def _make_dm(border=BORDER) -> SimpleNamespace:
    """Mock DM with a random SPD feed-forward matrix."""
    return SimpleNamespace(
        n_acts=N,
        ff=_spd_k(),
        slave_ids=list(SLAVES),
        border_ids=None if border is None else list(border),
    )


class TestGetActRoles:
    """Tests for the _get_act_roles helper function (sid, bid, iid, mid)."""

    def test_ids_partition_all_actuators(self):
        """Slaves, border and interior partition all actuators; mid = iid + bid."""
        n_acts = 10
        dm = _FakeDM(n_acts, slave_ids=[8, 9], border_ids=[6, 7])
        sid, bid, iid, mid = slaving._get_act_roles(dm)

        assert set(sid) | set(bid) | set(iid) == set(range(n_acts))
        assert set(mid) == set(bid) | set(iid)
        assert set(iid).isdisjoint(bid)

    def test_slave_ids_correct(self):
        """Returned slave IDs match the DM configuration, sorted."""
        dm = _FakeDM(10, slave_ids=[9, 7, 8], border_ids=[5, 6])
        sid, _, _, _ = slaving._get_act_roles(dm)
        np.testing.assert_array_equal(sid, [7, 8, 9])

    def test_empty_border(self):
        """border_ids == [] gives an empty border and all masters interior."""
        dm = _FakeDM(8, slave_ids=[6, 7], border_ids=[])
        _, bid, iid, mid = slaving._get_act_roles(dm)
        np.testing.assert_array_equal(mid, np.arange(6))
        assert len(bid) == 0
        np.testing.assert_array_equal(iid, mid)

    def test_none_border_falls_back_to_masters(self):
        """border_ids None gives bid == mid and an empty interior."""
        dm = SimpleNamespace(n_acts=8, slave_ids=[6, 7], border_ids=None)
        _, bid, iid, mid = slaving._get_act_roles(dm)
        np.testing.assert_array_equal(bid, mid)
        np.testing.assert_array_equal(mid, np.arange(6))
        assert len(iid) == 0

    def test_missing_border_attribute_falls_back(self):
        """A DM without border_ids attribute behaves like None."""
        dm = SimpleNamespace(n_acts=6, slave_ids=[5])
        _, bid, iid, mid = slaving._get_act_roles(dm)
        np.testing.assert_array_equal(bid, mid)
        assert len(iid) == 0

    def test_master_ids_do_not_include_slaves(self):
        """Master IDs do not include slave IDs."""
        dm = _FakeDM(10, slave_ids=[8, 9], border_ids=[6, 7])
        sid, _, _, mid = slaving._get_act_roles(dm)
        assert set(sid.tolist()).isdisjoint(mid.tolist())

    def test_border_slave_overlap_raises(self):
        """Border actuators that are also slaves raise ValueError."""
        dm = SimpleNamespace(n_acts=10, slave_ids=[8, 9], border_ids=[7, 8])
        with pytest.raises(ValueError):
            slaving._get_act_roles(dm)


class TestComputeSlaveCmdZeroForce:
    """Tests for compute_slave_cmd with zero-force method."""

    def test_output_shape_preserved(self):
        """Test that the output command has the same length as the input."""
        n_acts = 10
        dm = _FakeDM(n_acts, slave_ids=[8, 9], border_ids=[6, 7])
        cmd = np.ones(n_acts) * 0.1
        result = slaving.compute_slave_cmd(dm, cmd.copy(), method="zero-force")

        assert result.shape == (n_acts,)

    def test_output_is_ndarray(self):
        """Test that the output is a numpy array."""
        n_acts = 10
        dm = _FakeDM(n_acts, slave_ids=[8, 9], border_ids=[6, 7])
        cmd = np.ones(n_acts) * 0.1
        result = slaving.compute_slave_cmd(dm, cmd.copy(), method="zero-force")

        assert isinstance(result, np.ndarray)

    def test_master_actuators_unchanged(self):
        """Test that master actuator commands are not modified."""
        n_acts = 10
        slave_ids = [8, 9]
        border_ids = [6, 7]
        dm = _FakeDM(n_acts, slave_ids=slave_ids, border_ids=border_ids)
        cmd = np.arange(n_acts, dtype=float)
        result = slaving.compute_slave_cmd(dm, cmd.copy(), method="zero-force")

        _, _, _, mid = slaving._get_act_roles(dm)
        np.testing.assert_array_equal(result[mid], cmd[mid])

    def test_no_slave_ids_raises(self):
        """Test that a DM without slave IDs raises DeviceAttributeError."""
        dm = _FakeDM(10, slave_ids=[], border_ids=[])
        cmd = np.ones(10)
        with pytest.raises(oe.DeviceAttributeError):
            slaving.compute_slave_cmd(dm, cmd, method="zero-force")

    def test_missing_ff_matrix_raises(self):
        """Test that a DM without ff attribute raises DeviceAttributeError."""
        dm = _FakeDMNoFF(10, slave_ids=[8, 9])
        cmd = np.ones(10)
        with pytest.raises(oe.DeviceAttributeError):
            slaving.compute_slave_cmd(dm, cmd, method="zero-force")

    def test_unknown_method_raises(self):
        """Test that an unknown slaving method raises builtin ValueError."""
        n_acts = 10
        dm = _FakeDM(n_acts, slave_ids=[8, 9], border_ids=[6, 7])
        cmd = np.ones(n_acts)
        with pytest.raises(ValueError, match="Unknown slaving method"):
            slaving.compute_slave_cmd(dm, cmd, method="unknown")


class TestComputeSlaveCmdMinimumRms:
    """Tests for compute_slave_cmd with minimum-rms method."""

    def test_output_shape_preserved(self):
        """Test that the output command has the same length as the input."""
        n_acts = 10
        dm = _FakeDM(n_acts, slave_ids=[8, 9], border_ids=[6, 7])
        cmd = np.ones(n_acts) * 0.1
        result = slaving.compute_slave_cmd(dm, cmd.copy(), method="minimum-rms")

        assert result.shape == (n_acts,)

    def test_output_is_ndarray(self):
        """Test that the output is a numpy array."""
        n_acts = 10
        dm = _FakeDM(n_acts, slave_ids=[8, 9], border_ids=[6, 7])
        cmd = np.ones(n_acts) * 0.1
        result = slaving.compute_slave_cmd(dm, cmd.copy(), method="minimum-rms")

        assert isinstance(result, np.ndarray)


class TestComputeSlavedCommandMatrix:
    """Tests for compute_slaved_command_matrix."""

    def test_output_shape(self):
        """Test that the output matrix has the same shape as the input."""
        n_acts = 10
        dm = _FakeDM(n_acts, slave_ids=[8, 9], border_ids=[6, 7])
        cmdmat = np.eye(n_acts)
        result = slaving.compute_slaved_command_matrix(dm, cmdmat)

        assert result.shape == cmdmat.shape

    def test_output_is_ndarray(self):
        """Test that the output is a numpy array."""
        n_acts = 10
        dm = _FakeDM(n_acts, slave_ids=[8, 9], border_ids=[6, 7])
        cmdmat = np.random.randn(n_acts, n_acts)
        result = slaving.compute_slaved_command_matrix(dm, cmdmat)

        assert isinstance(result, np.ndarray)

    def test_identity_input_returns_slaved_output(self):
        """Test that the identity matrix produces a valid slaved matrix."""
        n_acts = 8
        dm = _FakeDM(n_acts, slave_ids=[6, 7], border_ids=[4, 5])
        cmdmat = np.eye(n_acts)
        result = slaving.compute_slaved_command_matrix(dm, cmdmat)

        # Slave rows should no longer be identity rows
        assert result.shape == (n_acts, n_acts)
        # Each column is the column-wise slaved command
        for j in range(n_acts):
            np.testing.assert_allclose(
                result[:, j],
                slaving.compute_slave_cmd(dm, cmdmat[:, j], "zero-force"),
                atol=1e-9,
            )


def _make_dm_no_ff(border=BORDER, slaves=None) -> SimpleNamespace:
    """Mock DM whose ``ff`` attribute is present but None."""
    return SimpleNamespace(
        n_acts=N,
        ff=None,
        slave_ids=list(SLAVES if slaves is None else slaves),
        border_ids=None if border is None else list(border),
    )


class TestFFNoneRaises:
    """A DM with ``ff = None`` raises DeviceAttributeError in every slaving path."""

    def test_compute_slave_cmd(self):
        """compute_slave_cmd raises DeviceAttributeError for ff=None."""
        with pytest.raises(oe.DeviceAttributeError, match="Feed-Forward"):
            slaving.compute_slave_cmd(_make_dm_no_ff(), np.ones(N), "zero-force")

    def test_compute_slaved_command_matrix(self):
        """compute_slaved_command_matrix raises DeviceAttributeError for ff=None."""
        with pytest.raises(oe.DeviceAttributeError, match="Feed-Forward"):
            slaving.compute_slaved_command_matrix(
                _make_dm_no_ff(), np.eye(N), "zero-force"
            )

    def test_compute_slaved_mat(self):
        """compute_slaved_mat raises DeviceAttributeError for ff=None."""
        with pytest.raises(oe.DeviceAttributeError, match="Feed-Forward"):
            slaving.compute_slaved_mat(_make_dm_no_ff(), np.ones((N, 3)), "zero-force")

    def test_compute_slaved_im_zonal(self):
        """compute_slaved_im with a zonal IM and a method raises for ff=None."""
        with pytest.raises(oe.DeviceAttributeError, match="Feed-Forward"):
            slaving.compute_slaved_im(
                _make_dm_no_ff(), np.ones((N, 4)), method="zero-force"
            )

    def test_compute_slaved_im_modal_without_cmd_mat(self):
        """compute_slaved_im with a modal IM and no cmd_mat raises for ff=None."""
        with pytest.raises(oe.DeviceAttributeError, match="Feed-Forward"):
            slaving.compute_slaved_im(_make_dm_no_ff(), im_modal=np.ones((N, 4)))

    def test_get_expansion_matrix(self):
        """get_expansion_matrix without Q raises for ff=None."""
        with pytest.raises(oe.DeviceAttributeError, match="Feed-Forward"):
            slaving.get_expansion_matrix(_make_dm_no_ff(), method="zero-force")


class TestNoSlavesRaises:
    """A DM without slave actuators raises DeviceAttributeError in every slaving path."""

    def _dm(self):
        return SimpleNamespace(
            n_acts=N, ff=_spd_k(), slave_ids=[], border_ids=list(BORDER)
        )

    def test_compute_slave_cmd(self):
        """compute_slave_cmd raises DeviceAttributeError with no slaves."""
        with pytest.raises(oe.DeviceAttributeError, match="No slave actuators"):
            slaving.compute_slave_cmd(self._dm(), np.ones(N), "zero-force")

    def test_compute_slaved_command_matrix(self):
        """compute_slaved_command_matrix raises DeviceAttributeError with no slaves."""
        with pytest.raises(oe.DeviceAttributeError, match="No slave actuators"):
            slaving.compute_slaved_command_matrix(self._dm(), np.eye(N), "zero-force")

    def test_compute_slaved_mat(self):
        """compute_slaved_mat raises DeviceAttributeError with no slaves."""
        with pytest.raises(oe.DeviceAttributeError, match="No slave actuators"):
            slaving.compute_slaved_mat(self._dm(), np.ones((N, 3)), "zero-force")

    def test_compute_slaved_im_with_method(self):
        """compute_slaved_im with a method raises DeviceAttributeError with no slaves."""
        with pytest.raises(oe.DeviceAttributeError, match="No slave actuators"):
            slaving.compute_slaved_im(self._dm(), np.ones((N, 3)), method="zero-force")

    def test_compute_slaved_im_none_method_allowed(self):
        """method=None does not need slaves and returns all rows of the zonal IM."""
        im = _rng().normal(size=(N, 5))
        out = slaving.compute_slaved_im(self._dm(), im_zonal=im)
        np.testing.assert_allclose(out, im)

    def test_get_expansion_matrix_with_q(self):
        """get_expansion_matrix raises DeviceAttributeError with no slaves, even with Q."""
        with pytest.raises(oe.DeviceAttributeError, match="No slave actuators"):
            slaving.get_expansion_matrix(self._dm(), Q=np.zeros((0, N)))

    def test_get_expansion_matrix_with_method(self):
        """get_expansion_matrix raises DeviceAttributeError with no slaves and a method."""
        with pytest.raises(oe.DeviceAttributeError, match="No slave actuators"):
            slaving.get_expansion_matrix(self._dm(), method="zero-force")


class TestActuatorIdValidation:
    """Out-of-range and duplicate slave/border ids raise ValueError."""

    @pytest.mark.parametrize(
        "slaves, border",
        [
            ([N], [2]),  # slave beyond n_acts
            ([-1, 1], [2]),  # negative slave
            ([0, 1], [N + 3]),  # border beyond n_acts
            ([0, 1], [-2]),  # negative border
            ([0, 0], [2]),  # duplicate slave
            ([0, 1], [2, 2]),  # duplicate border
        ],
    )
    def test_invalid_ids_raise(self, slaves, border):
        """_get_act_roles rejects bad ids and compute_slave_cmd propagates it."""
        dm = SimpleNamespace(n_acts=N, ff=_spd_k(), slave_ids=slaves, border_ids=border)
        with pytest.raises(ValueError):
            slaving._get_act_roles(dm)
        with pytest.raises(ValueError):
            slaving.compute_slave_cmd(dm, np.ones(N), "zero-force")

    def test_out_of_range_message_names_field(self):
        """The error message names the offending id set."""
        dm = SimpleNamespace(n_acts=N, ff=_spd_k(), slave_ids=[N], border_ids=[])
        with pytest.raises(ValueError, match="slave_ids"):
            slaving._get_act_roles(dm)

    def test_duplicate_border_message_names_field(self):
        """Duplicate border ids are reported with the border_ids name."""
        dm = SimpleNamespace(n_acts=N, ff=_spd_k(), slave_ids=[0], border_ids=[3, 3])
        with pytest.raises(ValueError, match="border_ids"):
            slaving._get_act_roles(dm)


class TestComputeSlavedIM:
    """Tests for compute_slaved_im."""

    def test_zonal_wrong_row_count_raises(self):
        """A zonal IM whose rows differ from n_acts raises ValueError."""
        dm = _make_dm()
        im = _rng().normal(size=(N - 1, 5))
        with pytest.raises(ValueError, match="one per actuator"):
            slaving.compute_slaved_im(dm, im, method=None)
        with pytest.raises(ValueError, match="one per actuator"):
            slaving.compute_slaved_im(dm, im, method="zero-force")

    def test_zonal_no_method_returns_master_rows(self):
        """method=None returns zim[mid] without slaving."""
        dm = _FakeDM(10, slave_ids=[8, 9], border_ids=[6, 7])
        im = np.random.default_rng(0).normal(size=(10, 50))
        result = slaving.compute_slaved_im(dm, im_zonal=im)
        np.testing.assert_allclose(result, im[:8])

    def test_modal_no_method_with_cmd_mat(self):
        """Modal + cmd_mat + method None returns IM[mid] of the true zonal IM."""
        rng = _rng()
        dm = _make_dm()
        zim = rng.normal(size=(N, 30))
        cm = rng.normal(size=(N, N))
        result = slaving.compute_slaved_im(dm, im_modal=cm.T @ zim, cmd_mat=cm)
        _, _, _, mid = slaving._get_act_roles(dm)
        np.testing.assert_allclose(result, zim[mid], atol=1e-8)

    @pytest.mark.parametrize("method", METHODS)
    def test_modal_cmd_mat_equals_slaved_mat(self, method):
        """Modal path with cmd_mat equals compute_slaved_mat of the zonal IM."""
        rng = _rng()
        dm = _make_dm()
        zim = rng.normal(size=(N, 30))
        cm = rng.normal(size=(N, N))
        result = slaving.compute_slaved_im(
            dm, im_modal=cm.T @ zim, method=method, cmd_mat=cm
        )
        np.testing.assert_allclose(
            result, slaving.compute_slaved_mat(dm, zim, method), atol=1e-7
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_modal_ffwd_path(self, method):
        """Modal IM built on the SVD modes of ff, no cmd_mat, uses dm.ff."""
        rng = _rng()
        dm = _make_dm()
        zim = rng.normal(size=(N, 20))
        _, _, vt = np.linalg.svd(dm.ff)
        result = slaving.compute_slaved_im(dm, im_modal=vt @ zim, method=method)
        np.testing.assert_allclose(
            result, slaving.compute_slaved_mat(dm, zim, method), atol=1e-8
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_zonal_with_method_shape(self, method):
        """Output shape is (n_m, n_valid)."""
        dm = _make_dm()
        im = _rng().normal(size=(N, 17))
        assert slaving.compute_slaved_im(dm, im, method=method).shape == (N - 2, 17)

    def test_no_im_raises(self):
        """Neither zonal nor modal IM raises ValueError."""
        with pytest.raises(ValueError):
            slaving.compute_slaved_im(_make_dm())

    def test_missing_ff_raises_with_method(self):
        """A DM without ff raises DeviceAttributeError when slaving a zonal IM."""
        dm = _FakeDMNoFF(10, slave_ids=[8, 9])
        im = np.random.randn(10, 50)
        with pytest.raises(oe.DeviceAttributeError):
            slaving.compute_slaved_im(dm, im, method="zero-force")

    def test_missing_ff_raises_modal_without_cmd_mat(self):
        """Modal IM with neither cmd_mat nor dm.ff raises DeviceAttributeError."""
        dm = _FakeDMNoFF(10, slave_ids=[8, 9])
        with pytest.raises(oe.DeviceAttributeError):
            slaving.compute_slaved_im(dm, im_modal=np.random.randn(10, 5))

    def test_unknown_method_raises(self):
        """Unknown method raises ValueError."""
        with pytest.raises(ValueError):
            slaving.compute_slaved_im(_make_dm(), np.ones((N, 4)), method="bogus")


class TestComputeSlavedMat:
    """Tests for compute_slaved_mat."""

    def test_missing_ff_raises(self):
        """A DM without ff attribute raises DeviceAttributeError."""
        dm = _FakeDMNoFF(10, slave_ids=[8, 9])
        with pytest.raises(oe.DeviceAttributeError):
            slaving.compute_slaved_mat(dm, np.random.randn(10, 20))

    @pytest.mark.parametrize("border", BORDERS)
    @pytest.mark.parametrize("method", METHODS)
    def test_equals_expansion_matrix_product(self, method, border):
        """compute_slaved_mat(dm, IM) == E @ IM."""
        dm = _make_dm(border)
        IM = _rng().normal(size=(N, 25))
        E = slaving.get_expansion_matrix(dm, method=method)
        out = slaving.compute_slaved_mat(dm, IM, method=method)
        assert out.shape == (N - 2, 25)
        np.testing.assert_allclose(out, E @ IM, atol=1e-9)

    def test_unknown_method_raises(self):
        """Unknown method raises ValueError."""
        with pytest.raises(ValueError):
            slaving.compute_slaved_mat(_make_dm(), np.ones((N, 3)), method="bogus")

    def test_unknown_method_raises_before_ff_lookup(self):
        """Unknown method raises ValueError even on a DM without ff."""
        dm = _FakeDMNoFF(10, slave_ids=[8, 9])
        with pytest.raises(ValueError):
            slaving.compute_slaved_mat(dm, np.ones((10, 3)), method="bogus")


class TestProjectIMIntoZonalIM:
    """Tests for project_im_into_zonal_im."""

    def test_identity_ffwd_returns_same_im(self):
        """An identity FFWD returns the same IM (SVD of I is I)."""
        im = np.random.default_rng(3).normal(size=(6, 20))
        result = slaving.project_im_into_zonal_im(im, FFWD=np.eye(6))
        assert isinstance(result, np.ndarray)
        np.testing.assert_allclose(result, im, atol=1e-10)

    def test_ffwd_round_trip(self):
        """project(vt @ IM, FFWD=K) == IM, with vt from svd(K)."""
        rng = _rng()
        K = _spd_k()
        IM = rng.normal(size=(N, 15))
        _, _, vt = np.linalg.svd(K)
        np.testing.assert_allclose(
            slaving.project_im_into_zonal_im(vt @ IM, FFWD=K), IM, atol=1e-9
        )

    def test_cm_round_trip(self):
        """project(CM.T @ IM, CM=CM) == IM for square invertible CM."""
        rng = _rng()
        CM = rng.normal(size=(N, N)) + 3 * np.eye(N)
        IM = rng.normal(size=(N, 15))
        np.testing.assert_allclose(
            slaving.project_im_into_zonal_im(CM.T @ IM, CM=CM), IM, atol=1e-8
        )

    def test_cm_non_square_gives_min_norm(self):
        """With n_modes < n_acts the result reproduces the measured modal IM."""
        rng = _rng()
        CM = rng.normal(size=(N, 5))
        im = rng.normal(size=(5, 9))
        zim = slaving.project_im_into_zonal_im(im, CM=CM)
        assert zim.shape == (N, 9)
        np.testing.assert_allclose(CM.T @ zim, im, atol=1e-9)

    def test_cm_shape_mismatch_raises(self):
        """CM columns not matching im rows raises ValueError."""
        with pytest.raises(ValueError):
            slaving.project_im_into_zonal_im(np.ones((6, 4)), CM=np.ones((N, 5)))

    def test_neither_raises(self):
        """Neither CM nor FFWD raises ValueError."""
        with pytest.raises(ValueError):
            slaving.project_im_into_zonal_im(np.ones((4, 4)))

    def test_positional_second_arg_raises(self):
        """CM/FFWD are keyword-only."""
        with pytest.raises(TypeError):
            slaving.project_im_into_zonal_im(np.ones((4, 4)), np.eye(4))

    def test_cm_takes_precedence_over_ffwd(self):
        """When both are given, CM is used."""
        rng = _rng()
        CM = rng.normal(size=(N, N)) + 3 * np.eye(N)
        IM = rng.normal(size=(N, 4))
        out = slaving.project_im_into_zonal_im(CM.T @ IM, CM=CM, FFWD=_spd_k())
        np.testing.assert_allclose(out, IM, atol=1e-8)


class TestGetSlavingMatrix:
    """Tests for get_slaving_matrix."""

    def _ids(self, border=BORDER):
        dm = _make_dm(border)
        return dm, *slaving._get_act_roles(dm)

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("border", BORDERS)
    def test_shape(self, method, border):
        """Q has shape (n_s, n_m)."""
        dm, sid, bid, _, mid = self._ids(border)
        Q = slaving.get_slaving_matrix(method, dm.ff, sid, mid, bid)
        assert Q.shape == (len(sid), len(mid))

    def test_zero_force_closed_form(self):
        """Q = -K_ss^-1 K_sm."""
        dm, sid, bid, _, mid = self._ids()
        K = dm.ff
        Q = slaving.get_slaving_matrix("zero-force", K, sid, mid, bid)
        ref = -np.linalg.inv(K[np.ix_(sid, sid)]) @ K[np.ix_(sid, mid)]
        np.testing.assert_allclose(Q, ref, atol=1e-9)

    def test_minimum_rms_closed_form(self):
        """Q = -(Kbs'Kbs + Kss'Kss)^-1 (Kbs'Kbm + Kss'Ksm)."""
        dm, sid, bid, _, mid = self._ids()
        K = dm.ff
        Kbs, Kss = K[np.ix_(bid, sid)], K[np.ix_(sid, sid)]
        Kbm, Ksm = K[np.ix_(bid, mid)], K[np.ix_(sid, mid)]
        ref = -np.linalg.inv(Kbs.T @ Kbs + Kss.T @ Kss) @ (Kbs.T @ Kbm + Kss.T @ Ksm)
        Q = slaving.get_slaving_matrix("minimum-rms", K, sid, mid, bid)
        np.testing.assert_allclose(Q, ref, atol=1e-9)

    def test_minimum_rms_empty_border_equals_zero_force(self):
        """Minimum-rms with an empty border reduces to zero-force."""
        dm, sid, _, _, mid = self._ids([])
        qz = slaving.get_slaving_matrix("zero-force", dm.ff, sid, mid, [])
        qm = slaving.get_slaving_matrix("minimum-rms", dm.ff, sid, mid, [])
        np.testing.assert_allclose(qm, qz, atol=1e-9)

    def test_minimum_rms_border_none_uses_all_masters(self):
        """border_ids=None is equivalent to border == masters."""
        dm, sid, _, _, mid = self._ids()
        q_none = slaving.get_slaving_matrix("minimum-rms", dm.ff, sid, mid, None)
        q_all = slaving.get_slaving_matrix("minimum-rms", dm.ff, sid, mid, mid)
        np.testing.assert_allclose(q_none, q_all)

    def test_float32_ff_accepted(self):
        """A float32 FF is handled (computed in float64)."""
        dm, sid, bid, _, mid = self._ids()
        q32 = slaving.get_slaving_matrix("zero-force", dm.ff.astype(np.float32), sid, mid, bid)
        q64 = slaving.get_slaving_matrix("zero-force", dm.ff, sid, mid, bid)
        np.testing.assert_allclose(q32, q64, rtol=1e-4, atol=1e-5)

    def test_unknown_method_raises(self):
        """Unknown method raises ValueError."""
        dm, sid, bid, _, mid = self._ids()
        with pytest.raises(ValueError):
            slaving.get_slaving_matrix("bogus", dm.ff, sid, mid, bid)

    def test_none_method_raises(self):
        """A None method raises ValueError."""
        dm, sid, bid, _, mid = self._ids()
        with pytest.raises(ValueError):
            slaving.get_slaving_matrix(None, dm.ff, sid, mid, bid)


class TestGetExpansionMatrix:
    """Tests for get_expansion_matrix."""

    @pytest.mark.parametrize("border", BORDERS)
    @pytest.mark.parametrize("method", METHODS)
    def test_expansion_matches_compute_slave_cmd(self, method, border):
        """c[mid] @ E == compute_slave_cmd, with border defined too."""
        dm = _make_dm(border)
        _, _, _, mid = slaving._get_act_roles(dm)
        c = _rng().normal(size=N)
        E = slaving.get_expansion_matrix(dm, method=method)
        assert E.shape == (len(mid), N)
        np.testing.assert_allclose(
            c[mid] @ E, slaving.compute_slave_cmd(dm, c, method), atol=1e-9
        )

    def test_explicit_q_without_ff(self):
        """With Q given the DM needs no ff."""
        dm = SimpleNamespace(n_acts=6, slave_ids=[4, 5], border_ids=[2, 3])
        Q = np.arange(8, dtype=float).reshape(2, 4)
        E = slaving.get_expansion_matrix(dm, Q=Q)
        assert E.shape == (4, 6)
        np.testing.assert_array_equal(E[:, :4], np.eye(4))
        np.testing.assert_array_equal(E[:, 4:], Q.T)

    def test_explicit_q_non_contiguous_slaves(self):
        """Slaves in the middle keep original actuator order."""
        dm = SimpleNamespace(n_acts=5, slave_ids=[1, 3], border_ids=None)
        Q = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        E = slaving.get_expansion_matrix(dm, Q=Q)
        c_m = np.array([1.0, 10.0, 100.0])
        c = c_m @ E
        np.testing.assert_allclose(c[[0, 2, 4]], c_m)
        np.testing.assert_allclose(c[[1, 3]], Q @ c_m)

    def test_wrong_shape_q_raises(self):
        """Q of the wrong shape raises ValueError."""
        dm = _make_dm()
        with pytest.raises(ValueError):
            slaving.get_expansion_matrix(dm, Q=np.ones((10, 2)))

    def test_no_q_no_method_raises(self):
        """Q=None and method=None raises ValueError."""
        with pytest.raises(ValueError):
            slaving.get_expansion_matrix(_make_dm())

    def test_unknown_method_raises(self):
        """Unknown method raises ValueError."""
        with pytest.raises(ValueError):
            slaving.get_expansion_matrix(_make_dm(), method="bogus")

    def test_missing_ff_with_method_raises(self):
        """A DM without ff and no Q raises DeviceAttributeError."""
        dm = _FakeDMNoFF(10, slave_ids=[8, 9])
        with pytest.raises(oe.DeviceAttributeError):
            slaving.get_expansion_matrix(dm, method="zero-force")


class TestSlavingPhysics:
    """Regression tests on what the slaving methods must achieve (F = K @ c)."""

    @pytest.mark.parametrize("border", BORDERS)
    def test_zero_force_on_slaves(self, border):
        """K[s] @ c_slaved == 0 for every border definition."""
        dm = _make_dm(border)
        c = _rng().normal(size=N)
        out = slaving.compute_slave_cmd(dm, c, "zero-force")
        np.testing.assert_allclose(dm.ff[SLAVES] @ out, 0.0, atol=1e-9)
        masters = np.setdiff1d(np.arange(N), SLAVES)
        np.testing.assert_allclose(out[masters], c[masters])

    def test_minimum_rms_empty_border_equals_zero_force(self):
        """With border [] the two methods give identical commands."""
        dm = _make_dm([])
        c = _rng().normal(size=N)
        np.testing.assert_allclose(
            slaving.compute_slave_cmd(dm, c, "minimum-rms"),
            slaving.compute_slave_cmd(dm, c, "zero-force"),
            atol=1e-9,
        )

    def test_minimum_rms_differs_from_zero_force_with_border(self):
        """With a border the minimum-rms slave commands differ from zero-force."""
        dm = _make_dm(BORDER)
        c = _rng().normal(size=N)
        a = slaving.compute_slave_cmd(dm, c, "minimum-rms")
        b = slaving.compute_slave_cmd(dm, c, "zero-force")
        assert not np.allclose(a[SLAVES], b[SLAVES])

    def test_minimum_rms_minimises_slave_plus_border_force(self):
        """Slave commands minimise ||F_b||^2 + ||F_s||^2 over c_s."""
        dm = _make_dm(BORDER)
        c = _rng().normal(size=N)
        out = slaving.compute_slave_cmd(dm, c, "minimum-rms")
        rows = BORDER + SLAVES
        c0 = c.copy()
        c0[SLAVES] = 0.0
        ref = np.linalg.lstsq(dm.ff[np.ix_(rows, SLAVES)], -(dm.ff @ c0)[rows], rcond=None)[0]
        np.testing.assert_allclose(out[SLAVES], ref, atol=1e-9)

    @pytest.mark.parametrize("border", BORDERS)
    @pytest.mark.parametrize("method", METHODS)
    def test_command_matrix_equals_columnwise(self, method, border):
        """compute_slaved_command_matrix equals column-wise compute_slave_cmd."""
        dm = _make_dm(border)
        C = _rng().normal(size=(N, 7))
        out = slaving.compute_slaved_command_matrix(dm, C, method)
        assert out.shape == C.shape
        for j in range(C.shape[1]):
            np.testing.assert_allclose(
                out[:, j], slaving.compute_slave_cmd(dm, C[:, j], method), atol=1e-9
            )

    def test_command_matrix_integer_not_truncated(self):
        """An integer command matrix yields a float result, not truncated."""
        dm = _make_dm(BORDER)
        C = np.eye(N, dtype=int)
        out = slaving.compute_slaved_command_matrix(dm, C, "zero-force")
        assert out.dtype.kind == "f"
        ref = slaving.compute_slaved_command_matrix(dm, C.astype(float), "zero-force")
        np.testing.assert_allclose(out, ref)
        assert np.any((np.abs(out[SLAVES]) > 0) & (np.abs(out[SLAVES]) < 1))

    def test_command_matrix_does_not_mutate_input(self):
        """The input command matrix is left untouched."""
        dm = _make_dm()
        C = _rng().normal(size=(N, 4))
        C0 = C.copy()
        slaving.compute_slaved_command_matrix(dm, C, "zero-force")
        np.testing.assert_array_equal(C, C0)

    def test_compute_slave_cmd_does_not_mutate_input(self):
        """The input command is left untouched; integer input is not truncated."""
        dm = _make_dm()
        c = np.arange(N)
        c0 = c.copy()
        out = slaving.compute_slave_cmd(dm, c, "zero-force")
        np.testing.assert_array_equal(c, c0)
        assert out.dtype.kind == "f"

    def test_command_matrix_unknown_method_raises(self):
        """Unknown method raises ValueError."""
        with pytest.raises(ValueError):
            slaving.compute_slaved_command_matrix(_make_dm(), np.ones((N, 2)), "bogus")

    def test_compute_slave_cmd_unknown_method_raises(self):
        """Unknown method raises ValueError."""
        with pytest.raises(ValueError):
            slaving.compute_slave_cmd(_make_dm(), np.ones(N), "bogus")
