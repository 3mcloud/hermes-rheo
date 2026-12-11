"""Tests for recovery-rheology outputs."""

from pathlib import Path

import numpy as np
import pytest
from piblin.data.data_collections.measurement_set import MeasurementSet

from hermes_rheo import read_file
from hermes_rheo.file_readers.rheo_compass_csv import RheoCompassReader
from hermes_rheo.transforms.recovery_rheology import (
    RecoveryRheology,
    RecoveryRheologyMeasurementSet,
)

DATA = Path(__file__).parents[2] / "tutorial_notebooks" / "tutorial_data"


def _load(name: str):
    path = DATA / name
    if not path.exists():
        pytest.skip("tutorial data missing")
    return read_file(str(path), file_reader=RheoCompassReader, create_composite_dataset=True)


def test_oscillatory_returns_piblin_measurements():
    out = RecoveryRheology(method="oscillatory", omega=0.316)(
        _load("mcr702e_rheocompass_recovery_oscillatory.csv")
    )
    assert isinstance(out, RecoveryRheologyMeasurementSet)
    assert isinstance(out, MeasurementSet)
    assert len(out.measurements) == 2
    for m in out.measurements:
        ds = m.datasets[0]
        assert ds.dependent_variable_names
        assert m.details["method"] == "oscillatory"
        assert np.isclose(m.details["angular_frequency"], 0.316)
    paired = next(
        m for m in out.measurements if m.conditions["component"] == "paired oscillation data"
    )
    assert paired.datasets[0].dependent_variable_names[-1] == "stress"
    assert np.allclose(paired.datasets[0].dependent_variable_data, out.result.recov_anal_data[:, 4])


@pytest.mark.parametrize("protocol", ["step_strain", "creep", "startup_shear"])
def test_step_returns_piblin_measurements(protocol):
    out = RecoveryRheology(method="step")(_load(f"mcr702e_rheocompass_{protocol}_recovery.csv"))
    assert isinstance(out, MeasurementSet)
    assert len(out.measurements) > 1
    assert all(m.details["method"] == "step" for m in out.measurements)
    # 7 step durations, each run in both directions; the start-up shear file
    # has one point flagged invalid, which must not drop its step.
    assert out.result.recov_anal_data.shape == (7, 9)
    assert np.all(np.isfinite(out.result.recov_anal_data))
    step = next(m for m in out.measurements if m.conditions["component"] == "step results")
    assert "unrecoverable strain rate" in step.datasets[0].data_array_names


def test_max_step_duration_excludes_long_steps():
    data = _load("mcr702e_rheocompass_startup_shear_recovery.csv")
    out = RecoveryRheology(method="step", max_step_duration=15.0)(data)
    t_exp = out.result.recov_anal_data[:, 0]
    assert np.allclose(t_exp, [2, 5, 8, 10, 15])
    assert all(c["creep_time"][-1] <= 15.0 for c in out.result.metadata["transient_curves"])
    assert len(out.result.metadata["transient_curves"]) == 10
    assert out.measurements[0].details["max_step_duration"] == 15.0


def test_step_blocks_are_paired_by_duration():
    from hermes_rheo.transforms.recovery_rheology import _average_by_duration

    # [sign, time, strain, stress, recovery time, unrecoverable strain]
    pos = np.array([[1, 2.0, 1.0, 10, 100, 0.2], [1, 5.0, 2.0, 10, 100, 0.4]])
    neg = np.array([[-1, 2.0, -3.0, -10, 100, -0.4], [-1, 8.0, -4.0, -10, 100, -1.0]])
    out = _average_by_duration(pos, neg)
    assert np.allclose(out[:, 0], [2.0, 5.0, 8.0])
    assert np.allclose(out[:, 1], [2.0, 2.0, 4.0])
    assert np.allclose(out[:, 4], [0.3, 0.4, 1.0])
    assert np.allclose(out[:, 5], out[:, 1] - out[:, 4])


def test_step_strain_rates_are_time_derivatives():
    from hermes_rheo.transforms.recovery_rheology import _step_strain_rates

    # [time, total strain, stress, recovery time, unrecoverable strain, recoverable strain]
    t = np.array([1.0, 2.0, 4.0, 8.0])
    data = np.column_stack([t, 3 * t, np.ones(4), np.ones(4), 0.5 * t, 2.5 * t])
    rates = _step_strain_rates(data)
    assert np.allclose(rates, [3.0, 0.5, 2.5])
    assert np.all(np.isnan(_step_strain_rates(data[:1])))


def test_transient_recovered_strain_is_measured_from_end_of_deformation():
    import matplotlib

    matplotlib.use("Agg")
    out = RecoveryRheology(method="step")(_load("mcr702e_rheocompass_startup_shear_recovery.csv"))
    curve = out.result.metadata["transient_curves"][0]
    fig, ax = out.result.plot_transient(logx=False)
    t_r, gamma_rec = ax.lines[0].get_data()
    matplotlib.pyplot.close(fig)
    # The instantaneous recoil before the first recovery sample is included.
    assert t_r[0] == 0.0 and gamma_rec[0] == 0.0
    assert np.isclose(t_r[1], curve["rec_time"][0] - curve["creep_time"][-1])
    assert np.isclose(gamma_rec[1], abs(curve["creep_strain"][-1] - curve["rec_strain"][0]))
    assert gamma_rec[1] > 1.0


def test_oscillatory_loss_moduli_have_units_of_pa():
    # Linear Maxwell response at omega != 1 so that a spurious 1/omega shows up.
    omega, gamma0, g_mod, eta = 0.5, 0.1, 1000.0, 1600.0
    lam = eta / g_mod
    gp = g_mod * (omega * lam) ** 2 / (1 + (omega * lam) ** 2)
    gpp = g_mod * omega * lam / (1 + (omega * lam) ** 2)
    t = np.linspace(0.0, 1.5 * 2 * np.pi / omega, 1201)
    gamma = gamma0 * np.sin(omega * t)
    sigma = gamma0 * (gp * np.sin(omega * t) + gpp * np.cos(omega * t))
    gamma_rec = sigma / g_mod
    rec_anal_mat = np.column_stack([t, gamma, gamma - gamma_rec, gamma_rec, sigma])
    mod_anal_mat = np.tile([gp, gpp], (t.size, 1))

    res = RecoveryRheology(method="oscillatory", omega=omega)._ocr_mcr_shift_deriv(
        rec_anal_mat, mod_anal_mat, omega
    )
    gp_tot, _, gp_rec, gpp_tot, gpp_unrec, gpp_rec = res["trad_mod"]

    assert np.isclose(gp_tot, gp, rtol=1e-2)
    assert np.isclose(gpp_tot, gpp, rtol=1e-2)
    assert np.isclose(gpp_rec + gpp_unrec, gpp_tot, rtol=1e-6)
    # Maxwell: all storage is recoverable and the fluid dissipation is sigma**2/eta
    assert np.isclose(gp_rec, gp, rtol=1e-2)
    assert np.isclose(
        gpp_unrec, g_mod**2 * omega * eta / (g_mod**2 + (omega * eta) ** 2), rtol=1e-2
    )
    assert np.isclose(res["raw_mod"][3], gpp, rtol=1e-2)


def test_oscillatory_moduli_match_waveform_projection():
    rec = RecoveryRheology(method="oscillatory", omega=0.316)(
        _load("mcr702e_rheocompass_recovery_oscillatory.csv")
    ).result
    loop = np.asarray(rec.decomp_waveform)[:-1]
    g_star = np.fft.fft(loop[:, 7])[1] / np.fft.fft(loop[:, 1])[1]

    assert np.isclose(rec.trad_mod[0], g_star.real, rtol=1e-2)
    assert np.isclose(rec.trad_mod[3], g_star.imag, rtol=1e-2)
    assert np.isclose(rec.mod_fft[1], g_star.imag, rtol=2e-2)
