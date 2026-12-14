"""Offline tests for the optional 892-actuator contrast basis."""

import hashlib
from unittest.mock import patch

import numpy as np
import pytest

from opticalib.dmutils._hadamard892 import balanced_hadamard_892
from opticalib.dmutils.iff_preparation import IFFCapturePreparation


@pytest.mark.unit
def test_balanced_hadamard_892_certificate():
    """Check the exact signs, balance and complete contrast-space Gram."""
    basis = balanced_hadamard_892()
    assert basis.shape == (892, 891)
    assert np.all(np.abs(basis) == 1)
    np.testing.assert_array_equal(basis.sum(axis=0), np.zeros(891))
    np.testing.assert_array_equal(
        basis.astype(np.float64).T @ basis.astype(np.float64),
        892 * np.eye(891),
    )
    assert hashlib.sha256(basis.astype(np.int8).tobytes()).hexdigest() == (
        "38f61d12a1268ecb481606870e5ddc6984fd4ae5bce04eb53d164cfbd0abe626"
    )


@pytest.mark.unit
@patch("opticalib.dmutils.iff_preparation._rif.get_iff_config")
def test_balanced_basis_is_explicit_and_device_free(mock_config, mock_dm):
    """Select the new mode without altering or commanding the mock mirror."""
    mock_config.return_value = {}
    mock_dm.n_acts = 892
    mock_dm.mirror_modes = np.eye(892, dtype=np.int8)
    prep = IFFCapturePreparation(mock_dm)

    prep._update_modal_base("hadamard_892_balanced")

    assert prep.modalBaseId == "hadamard_892_balanced"
    assert prep._modalBase.shape == (892, 891)
    mock_dm.upload_cmd_history.assert_not_called()
    mock_dm.run_cmd_history.assert_not_called()
    mock_dm.set_shape.assert_not_called()


@pytest.mark.unit
@patch("opticalib.dmutils.iff_preparation._rif.get_iff_config")
def test_balanced_basis_rejects_other_actuator_counts(mock_config, mock_dm):
    """Never silently crop this construction for a different mirror."""
    mock_config.return_value = {
        "IFFUNC": {
            "modal_base": "hadamard_892_balanced",
            "modes_list": np.arange(3),
            "template": [1, -1, 1],
            "amplitude": 0.1,
            "trailing_zeros": 0,
            "padding_zeros": 2,
        }
    }
    prep = IFFCapturePreparation(mock_dm)

    with pytest.raises(ValueError, match="requires exactly 892 actuators"):
        prep.create_cmd_matrix_history(modeslist=np.arange(3))

    assert prep.cmdMatHistory is None
    mock_dm.upload_cmd_history.assert_not_called()
    mock_dm.run_cmd_history.assert_not_called()


@pytest.mark.unit
@patch("opticalib.dmutils.iff_preparation._rif.get_iff_config")
def test_balanced_basis_prepares_push_pull_without_device_calls(
    mock_config, mock_dm
):
    """Exercise the regular command-history path for three selected modes."""
    mock_config.return_value = {
        "IFFUNC": {
            "modal_base": "hadamard_892_balanced",
            "modes_list": np.arange(3),
            "template": [1, -1, 1],
            "amplitude": 0.1,
            "trailing_zeros": 0,
            "padding_zeros": 2,
        }
    }
    mock_dm.n_acts = 892
    mock_dm.mirror_modes = np.eye(892, dtype=np.int8)
    prep = IFFCapturePreparation(mock_dm)

    history = prep.create_cmd_matrix_history(modeslist=np.arange(3))

    assert history.shape == (892, 11)
    np.testing.assert_allclose(
        history[:, :3],
        prep._modalBase[:, :1] * np.array([[0.1, -0.1, 0.1]]),
    )
    mock_dm.upload_cmd_history.assert_not_called()
    mock_dm.run_cmd_history.assert_not_called()
    mock_dm.set_shape.assert_not_called()
