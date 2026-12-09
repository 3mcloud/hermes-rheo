"""Tests for OWChirp analysis."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from hermes_rheo.file_readers.trios_rheo_txt import TriosRheoReader
from hermes_rheo.transforms.automated_mastercurve import AutomatedMasterCurve
from hermes_rheo.transforms.owchirp_analysis import (
    OWChirpAnalysis,
    _canonicalise_method,
)
from hermes_rheo.transforms.rheo_analysis import RheoAnalysis


# Reuse the fixture-copy pattern from tests/fileio/conftest.py — this test
# module lives in tests/transforms/ so points at ../fileio/test_data.
def test_owchirp_analysis_equivalent_to_rheo_analysis_on_owchirp_file(datadir):
    """OWChirpAnalysis and RheoAnalysis produce identical moduli on an OWChirp fixture."""
    filepath = datadir / "test_dhr30_trios_owchirp.txt"

    mset_new = TriosRheoReader().data_from_filepath(filepath, create_composite_datasets=True)
    mset_old = TriosRheoReader().data_from_filepath(filepath, create_composite_datasets=True)

    processed_new = OWChirpAnalysis()(mset_new)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        processed_old = RheoAnalysis()(mset_old)

    new_ds = processed_new.measurements[0].datasets[0]
    old_ds = processed_old.measurements[0].datasets[0]

    # Frequency-space datasets must be numerically identical
    for name in (
        "angular frequency",
        "storage modulus",
        "loss modulus",
        "complex modulus",
        "tan(delta)",
    ):
        idx_new = new_ds.data_array_names.index(name)
        idx_old = old_ds.data_array_names.index(name)
        np.testing.assert_allclose(
            new_ds.data_arrays[idx_new],
            old_ds.data_arrays[idx_old],
            rtol=1e-12,
            err_msg=f"{name} differs between OWChirpAnalysis and RheoAnalysis",
        )


def test_owchirp_analysis_noop_on_temperature_ramp(datadir):
    """A temperature-ramp measurement is unchanged by OWChirpAnalysis."""
    filepath = datadir / "test_aresg2_trios_temp_ramp.txt"
    mset = TriosRheoReader().data_from_filepath(filepath, create_composite_datasets=True)
    ds_before = mset.measurements[0].datasets[0]
    n_arrays_before = len(ds_before.data_arrays)
    x_name_before = ds_before.independent_variable_name
    y_name_before = ds_before.dependent_variable_name

    processed = OWChirpAnalysis()(mset)

    ds_after = processed.measurements[0].datasets[0]
    assert len(ds_after.data_arrays) == n_arrays_before
    assert ds_after.independent_variable_name == x_name_before
    assert ds_after.dependent_variable_name == y_name_before
    # And the reader-assigned default is preserved.
    assert x_name_before == "temperature"
    assert y_name_before == "storage modulus"


def test_owchirp_analysis_noop_on_creep(datadir):
    """A creep measurement is unchanged by OWChirpAnalysis."""
    filepath = datadir / "test_aresg2_trios_creep.txt"
    mset = TriosRheoReader().data_from_filepath(filepath, create_composite_datasets=True)
    ds_before = mset.measurements[1].datasets[0]  # first Creep step
    x_before = ds_before.independent_variable_name
    y_before = ds_before.dependent_variable_name

    processed = OWChirpAnalysis()(mset)

    ds_after = processed.measurements[1].datasets[0]
    assert ds_after.independent_variable_name == x_before == "time"
    assert ds_after.dependent_variable_name == y_before == "strain"


def test_rheo_analysis_emits_deprecation_warning():
    """Constructing RheoAnalysis emits a single DeprecationWarning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        RheoAnalysis()

    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(deprecations) == 1
    assert "OWChirpAnalysis" in str(deprecations[0].message)


def test_owchirp_analysis_composes_with_master_curve(datadir):
    """OWChirpAnalysis + AutomatedMasterCurve pipeline works on OWChirp TTS data."""
    filepath = datadir / "test_aresg2_trios_owchirp_tts.txt"
    data = TriosRheoReader().data_from_filepath(filepath, create_composite_datasets=True)
    pipeline = OWChirpAnalysis() + AutomatedMasterCurve(
        state="temperature",
        y="storage modulus",
        vertical_shift=False,
        reverse_data=False,
        measurements=None,
    )
    master_curve = pipeline(data)
    assert len(master_curve.hparams[0]) == 10


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Step name\tArbitrary Wave - 3", "arbitrary wave"),
        ("Frequency Chirp Repeat - 1", "frequency chirp"),
        ("Creep - 2", "creep"),
        ("  Temperature Ramp - 1  ", "temperature ramp"),
    ],
)
def test_canonicalise_method(raw, expected):
    assert _canonicalise_method(raw) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("2.5 mrad", 0.0025),
        ("1e3 N.m", 1000.0),
        ("0.5 µN.m.s²", 0.5e-6),
        ("2.02 mrad/N.m", 2.02e-3),
    ],
)
def test_parse_value_with_prefix(text, expected):
    result = OWChirpAnalysis.parse_value_with_prefix(text)
    assert result == pytest.approx(expected, rel=1e-9)


def test_parse_value_with_prefix_none_returns_nan():
    result = OWChirpAnalysis.parse_value_with_prefix(None)
    assert np.isnan(result)


HR30_FILE = "test_hr30_trios_aw_freq_chirp_correlated.txt"


def _columns(dataset):
    return dict(zip(dataset.data_array_names, dataset.data_arrays))


def _ratio_to_reference(chirp, reference, name):
    """Chirp modulus interpolated (log ω) onto the reference frequencies inside the band."""
    w = chirp["angular frequency"]
    w_ref = reference["angular frequency"]
    inside = (w_ref > w.min()) & (w_ref < w.max())
    chirp_on_ref = np.interp(np.log(w_ref[inside]), np.log(w), chirp[name])
    return chirp_on_ref / reference[name][inside]


def test_hr30_stress_controlled_chirps_match_correlated(datadir):
    """HR-30 Arbitrary Wave and Frequency Chirp agree with TRIOS Correlated moduli."""
    mset = TriosRheoReader().data_from_filepath(datadir / HR30_FILE, create_composite_datasets=True)
    aw, fc, correlated = OWChirpAnalysis()(mset).measurements
    reference = _columns(correlated.datasets[0])

    for m in (aw, fc):
        assert m.details["control_mode"] == "stress"
        assert m.details["instrument_correction"] is True
        assert m.details["strain_constant_source"] == "recorded"
        # Ran at ~0.97 mm instead of the 1.5 mm header gap: Kγ = R/h = 4 mm / 0.97 mm.
        np.testing.assert_allclose(m.details["recorded_gap"], 0.97, atol=0.005)
        np.testing.assert_allclose(
            m.details["strain_constant"], 4.0 / m.details["recorded_gap"], rtol=2e-3
        )

        chirp = _columns(m.datasets[0])
        np.testing.assert_allclose(
            _ratio_to_reference(chirp, reference, "storage modulus"), 1, atol=0.03
        )
        np.testing.assert_allclose(
            _ratio_to_reference(chirp, reference, "loss modulus"), 1, atol=0.05
        )


def test_control_mode_overrides_serial_number(datadir):
    """``control_mode="strain"`` forces the σ̃/γ̃ transform on a stress-controlled (HR-30) file."""
    mset = TriosRheoReader().data_from_filepath(datadir / HR30_FILE, create_composite_datasets=True)
    aw, fc, _ = OWChirpAnalysis(control_mode="strain")(mset).measurements
    for m in (aw, fc):
        assert m.details["control_mode"] == "strain"
        assert m.details["instrument_correction"] is True
        constants = m.details["correction_constants"]
        assert constants["I"] == constants["mu"] == 0.0
        assert constants["c"] > 0


@pytest.mark.parametrize(
    ("serial", "stress_controlled"),
    [
        ("5343-0001", True),
        ("5332-0001", True),
        ("5333-0001", True),
        ("0850-0001", True),
        ("4020-0001", False),
        ("4060-0001", False),
    ],
)
def test_auto_control_mode_from_serial_number(serial, stress_controlled):
    """HR/DHR serial prefixes select the stress-controlled analysis; ARES the strain one."""

    class Target:
        details = {"instrument_serial_number": serial}

    assert OWChirpAnalysis()._is_stress_controlled(Target()) is stress_controlled


def test_instrument_correction_false_returns_plain_strain_controlled_moduli(datadir):
    """With ``instrument_correction=False`` the strain-controlled moduli are σ̃/γ̃."""
    mset = TriosRheoReader().data_from_filepath(datadir / HR30_FILE, create_composite_datasets=True)
    aw = OWChirpAnalysis(control_mode="strain", instrument_correction=False)(mset).measurements[0]
    assert aw.details["instrument_correction"] is False
    assert aw.details["correction_constants"] is None

    t = _columns(aw.datasets[1])
    after_wait = t["adjusted time"] > aw.details["waiting_time"]
    _, _, _, gp, gpp, _ = OWChirpAnalysis.moduli_owchirp_strain_controlled(
        t["adjusted strain"][after_wait],
        t["adjusted stress"][after_wait],
        aw.details["sampling_frequency"],
        aw.details["initial_frequency"],
        aw.details["final_frequency"],
    )
    result = _columns(aw.datasets[0])
    np.testing.assert_allclose(result["storage modulus"], gp)
    np.testing.assert_allclose(result["loss modulus"], gpp)


def test_correct_instrument_effects_inverts_compliance_inertia_and_friction():
    """``correct_instrument_effects`` recovers G* from the modulus seen through a compliant, inertial system."""
    omega = np.logspace(-1, 2, 50)
    g_true = 2e6 * (1j * omega * 0.1) / (1 + 1j * omega * 0.1) + 1e6
    K_stress, K_strain, inertia, compliance, friction = 9.947e6, 4.19, 4.4e-6, 5.18e-3, 2.8e-7
    sample = g_true * K_strain / K_stress
    through_compliance = sample / (1 + compliance * sample)
    observed = through_compliance - inertia * omega**2 + 1j * friction * omega
    raw = observed * K_stress / K_strain

    gp, gpp = OWChirpAnalysis.correct_instrument_effects(
        omega, raw, K_stress, K_strain, inertia, compliance, friction
    )
    np.testing.assert_allclose(gp, g_true.real, rtol=1e-10)
    np.testing.assert_allclose(gpp, g_true.imag, rtol=1e-10)


def test_correct_instrument_effects_is_hossain_compliance_correction():
    """Without inertia and friction: J'c = J'm - c K_strain/K_stress, J''c = J''m (Hossain 2025)."""
    omega = np.logspace(-1, 2, 20)
    measured = (3e7 + 1e7j) * np.linspace(1, 4, omega.size)
    K_stress, K_strain, c = 9947180.0, 1.02, 1.41e-3
    # 1/G* = J' - iJ'', so subtracting a real compliance only changes J'.
    expected = 1 / (1 / measured - c * K_strain / K_stress)

    gp, gpp = OWChirpAnalysis.correct_instrument_effects(
        omega, measured, K_stress, K_strain, 0.0, c, 0.0
    )
    np.testing.assert_allclose(gp, expected.real, rtol=1e-12)
    np.testing.assert_allclose(gpp, expected.imag, rtol=1e-12)


ARES_G3_FILE = "test_aresg3_trios_aw_freq_chirp_frequency.txt"
ARES_G2_FILE = "test_aresg2_trios_aw_frequency_compliance.txt"


@pytest.mark.parametrize(
    ("filename", "chirp_steps", "tolerance"),
    [
        (ARES_G3_FILE, ("Arbitrary Wave - 1", "Frequency Chirp - 2"), 0.02),
        (ARES_G2_FILE, ("Arbitrary Wave - 2",), 0.07),
    ],
)
def test_ares_chirps_match_frequency_sweep(datadir, filename, chirp_steps, tolerance):
    """ARES-G2/G3 OWChirp moduli, corrected for compliance only, match the frequency sweep."""
    mset = TriosRheoReader().data_from_filepath(datadir / filename, create_composite_datasets=True)
    by_step = {
        m.conditions["method"].split("\t")[-1].strip(): m
        for m in OWChirpAnalysis()(mset).measurements
    }
    sweep = next(m for step, m in by_step.items() if step.startswith("Frequency -"))
    reference = _columns(sweep.datasets[0])

    for step in chirp_steps:
        m = by_step[step]
        assert m.details["control_mode"] == "strain"
        constants = m.details["correction_constants"]
        assert constants["I"] == constants["mu"] == 0.0
        np.testing.assert_allclose(constants["c"], 1.41e-3)
        np.testing.assert_allclose(
            m.details["G_max"], constants["K_stress"] / (constants["c"] * constants["K_strain"])
        )
        np.testing.assert_allclose(m.details["instrument_compliance"], 1 / m.details["G_max"])

        chirp = _columns(m.datasets[0])
        for name in ("storage modulus", "loss modulus"):
            np.testing.assert_allclose(
                _ratio_to_reference(chirp, reference, name), 1, atol=tolerance, err_msg=step
            )


def test_frequency_chirp_sampling_rate_from_data(datadir):
    """The ARES-G3 header sampling rate (1 pts/s) is replaced by the recorded one."""
    mset = TriosRheoReader().data_from_filepath(
        datadir / ARES_G3_FILE, create_composite_datasets=True
    )
    fc = OWChirpAnalysis()(mset).measurements[1]
    assert fc.details["sampling_frequency"] == 1000.0
    assert fc.details["oscillation_period"] == pytest.approx(10.472)


def test_ares_friction_is_metadata_only(datadir):
    """The ARES ``Friction Enabled`` setting is kept but never used as a friction."""
    mset = TriosRheoReader().data_from_filepath(
        datadir / ARES_G2_FILE, create_composite_datasets=True
    )
    m = mset.measurements[1]
    assert m.details["geometry_friction_enabled"] == 1.065
    k = OWChirpAnalysis._correction_constants(m, m.datasets[0])
    assert k["mu"] == 0.0
    assert "geometry_friction" in k["missing"]


def test_moduli_above_gmax_limit_are_reported(datadir, caplog):
    """Measured moduli above 0.1 G_max are logged as a warning (Hossain et al. 2025)."""

    def analyse(upper_compliance=None):
        mset = TriosRheoReader().data_from_filepath(
            datadir / ARES_G2_FILE, create_composite_datasets=True
        )
        if upper_compliance is not None:
            mset.measurements[1].update_detail("geometry_upper_compliance", upper_compliance)
        caplog.clear()
        with caplog.at_level("WARNING", logger="hermes_rheo.transforms.owchirp_analysis"):
            OWChirpAnalysis()(mset)
        return caplog.text

    assert "G_max" not in analyse()
    assert "exceed 10% of G_max" in analyse("10 rad/N.m")


def test_strain_controlled_ic_without_constants_equals_plain_analysis():
    rng = np.random.default_rng(0)
    strain, stress = rng.normal(size=2000), rng.normal(size=2000)
    plain = OWChirpAnalysis.moduli_owchirp_strain_controlled(strain, stress, 500.0, 1.0, 50.0)
    ic = OWChirpAnalysis.moduli_owchirp_strain_controlled_corrected(
        strain, stress, 500.0, 1.0, 50.0, K_stress=1.0, K_strain=1.0, c=0.0
    )
    np.testing.assert_allclose(ic[3], plain[3])
    np.testing.assert_allclose(ic[4], plain[4])


def test_invalid_control_mode_raises():
    with pytest.raises(ValueError, match="control_mode"):
        OWChirpAnalysis(control_mode="torque")


@pytest.mark.parametrize("fs", [488.0, 976.0])
def test_stress_controlled_strain_rate_has_no_phase_lag(fs):
    """Central-difference strain rate: no ω·Δt/2 phase error (Hudson-Kershaw et al. 2024)."""
    G, eta = 2.0e6, 2.0e4
    w0, w1, duration, wait, taper = 0.6, 60.0, 14.0, 1.0, 0.1
    t_chirp = np.arange(0, duration, 1 / fs)
    alpha = np.log(w1 / w0) / duration
    edge = taper * duration / 2
    window = np.ones_like(t_chirp)
    rise, fall = t_chirp < edge, t_chirp > duration - edge
    window[rise] = np.sin(np.pi * t_chirp[rise] / (2 * edge)) ** 2
    window[fall] = np.sin(np.pi * (duration - t_chirp[fall]) / (2 * edge)) ** 2
    chirp = 1e-3 * window * np.sin(w0 / alpha * (np.exp(alpha * t_chirp) - 1))
    strain = np.concatenate([np.zeros(int(wait * fs)), chirp, np.zeros(int(2 * fs))])
    t = np.arange(strain.size) / fs

    n = 4 * strain.size
    omega_n = 2 * np.pi * np.fft.rfftfreq(n, 1 / fs)
    stress = np.fft.irfft(np.fft.rfft(strain, n) * (G + 1j * eta * omega_n), n)[: strain.size]

    omega, _, _, gp, gpp, _, _ = OWChirpAnalysis.moduli_owchirp_stress_controlled_corrected(
        t, strain, stress, fs, w0, w1, K_stress=1.0, K_strain=1.0, I=0.0, c=0.0, mu=0.0
    )
    band = (omega > 2) & (omega < 50)
    delta = np.degrees(np.arctan2(gpp[band], gp[band]))
    np.testing.assert_allclose(delta, np.degrees(np.arctan(eta * omega[band] / G)), atol=0.2)

    with pytest.deprecated_call():
        legacy = OWChirpAnalysis.moduli_owchirp_stress_controlled_IC(
            t, strain, stress, fs, w0, w1, K_stress=1.0, K_strain=1.0, I=0.0, c=0.0, mu=0.0
        )
    np.testing.assert_array_equal(legacy[3], gp)


def test_arbitrary_wave_uses_each_steps_own_definition(datadir):
    """Every Arbitrary Wave step reports the amplitude of its own wave definition."""
    mset = TriosRheoReader().data_from_filepath(
        datadir / "test_aresg2_trios_owchirp_tts.txt", create_composite_datasets=True
    )
    processed = OWChirpAnalysis()(mset)
    applied = []
    for m in processed.measurements:
        step = m.conditions["method"].split("\t")[-1]
        assert m.details["strain_applied"] == m.details[step]["wave 2"]["coef"][0], step
        applied.append(m.details["strain_applied"])
    np.testing.assert_allclose([applied[0], applied[-1]], [1e-4, 1e-5])


@pytest.mark.parametrize(
    "filename", ["test_dhr30_trios_owchirp.txt", "test_hr30_trios_aw_freq_chirp_correlated.txt"]
)
def test_dhr_reader_gives_one_wave_definition_per_step(datadir, filename):
    """DHR exports without a repeat count are not duplicated."""
    mset = TriosRheoReader().data_from_filepath(datadir / filename, create_composite_datasets=True)
    steps = [
        m.conditions["method"].split("\t")[-1]
        for m in mset.measurements
        if "Arbitrary Wave" in m.conditions["method"]
    ]
    keys = [k for k in mset.measurements[0].details if k.startswith("Arbitrary Wave")]
    assert keys == steps


def _synthetic_dhr_chirp(
    phase_delay=0.0, fs=500.0, w0=1.0, w1=50.0, duration=14.0, inertia=2.29e-5
):
    """Chirp strain and the stress a DHR reports for a Kelvin-Voigt sample.

    The stress includes the inertia and friction torques (converted with
    K_stress/K_strain) and is time-stamped ``phase_delay`` s late,
    G*_obs = G* e^{jωε} (Angerman et al. 2026).
    """
    G, eta = 1.0e5, 1.0e3
    k = dict(K_stress=9.94718e6, K_strain=2.66667, I=inertia, c=0.0, mu=2.77e-7)
    alpha = np.log(w1 / w0) / duration
    t_chirp = np.arange(0, duration, 1 / fs)
    edge = 0.1 * duration / 2
    window = np.ones_like(t_chirp)
    rise, fall = t_chirp < edge, t_chirp > duration - edge
    window[rise] = np.sin(np.pi * t_chirp[rise] / (2 * edge)) ** 2
    window[fall] = np.sin(np.pi * (duration - t_chirp[fall]) / (2 * edge)) ** 2
    chirp = 1e-3 * window * np.sin(w0 / alpha * (np.exp(alpha * t_chirp) - 1))
    strain = np.concatenate([np.zeros(int(fs)), chirp, np.zeros(int(fs))])
    time = np.arange(strain.size) / fs

    n = 4 * strain.size
    omega = 2 * np.pi * np.fft.rfftfreq(n, 1 / fs)
    ratio = k["K_stress"] / k["K_strain"]
    response = (
        G + 1j * eta * omega + ratio * (-k["I"] * omega**2 + 1j * k["mu"] * omega)
    ) * np.exp(1j * omega * phase_delay)
    stress = np.fft.irfft(np.fft.rfft(strain, n) * response, n)[: strain.size]
    return time, strain, stress, fs, (w0, w1), (G, eta), k


def test_phase_delay_is_removed_before_inertia_correction():
    """A stress/strain time delay is undone by ``phase_delay`` (Angerman et al. 2026)."""
    eps = 1.5e-3
    time, strain, stress, fs, (w0, w1), (G, eta), k = _synthetic_dhr_chirp(phase_delay=eps)
    omega, _, _, gp, gpp, _, _ = OWChirpAnalysis.moduli_owchirp_stress_controlled_corrected(
        time, strain, stress, fs, w0, w1, **k, phase_delay=eps
    )
    inside = (omega > 2 * w0) & (omega < w1 / 2)
    np.testing.assert_allclose(gp[inside], G, rtol=0.01)
    np.testing.assert_allclose(gpp[inside], eta * omega[inside], rtol=0.01)

    # Without the phase correction the inertia term leaks into G''.
    _, _, _, _, gpp0, _, _ = OWChirpAnalysis.moduli_owchirp_stress_controlled_corrected(
        time, strain, stress, fs, w0, w1, **k
    )
    assert np.max(np.abs(gpp0[inside] / (eta * omega[inside]) - 1)) > 0.1


def test_phase_delay_ms_applies_to_corrected_stress_controlled_steps_only(datadir):
    def run(**kwargs):
        mset = TriosRheoReader().data_from_filepath(
            datadir / HR30_FILE, create_composite_datasets=True
        )
        return OWChirpAnalysis(**kwargs)(mset).measurements[0]

    base, delayed = run(), run(phase_delay_ms=1.0)
    assert base.details["phase_delay_ms"] == 0.0
    assert delayed.details["phase_delay_ms"] == 1.0
    base_cols, delayed_cols = _columns(base.datasets[0]), _columns(delayed.datasets[0])
    assert not np.allclose(base_cols["loss modulus"], delayed_cols["loss modulus"])

    for kwargs in ({"control_mode": "strain"}, {"instrument_correction": False}):
        ignored = run(phase_delay_ms=1.0, **kwargs)
        assert ignored.details["phase_delay_ms"] == 0.0
        reference = _columns(run(**kwargs).datasets[0])
        np.testing.assert_array_equal(
            _columns(ignored.datasets[0])["loss modulus"], reference["loss modulus"]
        )


def test_raw_moduli_columns_reproduce_the_corrected_moduli(datadir):
    """The raw columns hold the uncorrected modulus the correction was applied to."""
    mset = TriosRheoReader().data_from_filepath(datadir / HR30_FILE, create_composite_datasets=True)
    for m in OWChirpAnalysis(phase_delay_ms=0.5)(mset).measurements[:2]:
        cols = _columns(m.datasets[0])
        k = m.details["correction_constants"]
        raw = cols["raw storage modulus"] + 1j * cols["raw loss modulus"]
        gp, gpp = OWChirpAnalysis.correct_instrument_effects(
            cols["angular frequency"], raw, **k, phase_delay=0.5e-3
        )
        np.testing.assert_allclose(gp, cols["storage modulus"])
        np.testing.assert_allclose(gpp, cols["loss modulus"])
        np.testing.assert_allclose(cols["raw phase angle"], np.degrees(np.angle(raw)) % 360)
        assert m.details["inertia_coefficient"] == pytest.approx(
            k["I"] * k["K_stress"] / k["K_strain"]
        )

    mset = TriosRheoReader().data_from_filepath(datadir / HR30_FILE, create_composite_datasets=True)
    plain = OWChirpAnalysis(instrument_correction=False)(mset).measurements[0]
    cols = _columns(plain.datasets[0])
    np.testing.assert_array_equal(cols["raw storage modulus"], cols["storage modulus"])
    assert plain.details["inertia_coefficient"] == 0.0


@pytest.mark.parametrize(("inertia", "warned"), [(2.29e-5, False), (1e-3, True)])
def test_inertia_dominated_raw_phase_is_reported(caplog, inertia, warned):
    """A stress-controlled raw phase above 175° is logged (Hudson-Kershaw et al. 2024)."""
    time, strain, stress, fs, (w0, w1), _, _ = _synthetic_dhr_chirp(inertia=inertia)

    class Target:
        def __init__(self):
            self.details = {}
            self.conditions = {"method": "Arbitrary Wave - 1"}

        def add_detail(self, key, value):
            self.details[key] = value

    no_columns = SimpleNamespace(data_array_names=[], data_arrays=[])
    analysis = OWChirpAnalysis(control_mode="stress", instrument_correction=False)
    with caplog.at_level("WARNING", logger="hermes_rheo.transforms.owchirp_analysis"):
        analysis._compute_moduli(Target(), no_columns, time, strain, stress, fs, w0, w1)
    assert ("raw phase angle exceeds 175" in caplog.text) is warned


_K = {"K_stress": 9.94718e6, "K_strain": 2.66667, "I": 2.296e-5, "c": 0.0, "mu": 2.77e-7}
_W = np.logspace(0, np.log10(60), 50)
_IN = _K["I"] * _K["K_stress"] / _K["K_strain"]  # Pa s²


def _maxwell_plus_plateau(w):
    return 2e5 * (1j * w * 0.1) / (1 + 1j * w * 0.1) + 1e4


def _matlab_phase_correct(w, Gp, Gpp, In, eps_ms):
    """Line-by-line NumPy port of ``PhaseCorrect`` from Angerman et al. (2026)."""
    Gsm = (Gp - In * w * w) + 1j * Gpp
    Gs = Gsm * np.exp(-1j * w * (eps_ms / 1000))
    return Gs.real + In * w * w, Gs.imag


def _delayed_inertia_corrected(w, g_true, In, eps_ms):
    """Inertia-corrected moduli reported by an instrument with a delay (inverse of PhaseCorrect)."""
    g_measured = (g_true - In * w**2) * np.exp(1j * w * eps_ms / 1000)
    return g_measured.real + In * w**2, g_measured.imag


@pytest.mark.parametrize("eps_ms", [-1.0, 0.0, 0.7])
def test_phase_correct_matches_angerman_reference(eps_ms):
    g_true = _maxwell_plus_plateau(_W)
    gp, gpp = _delayed_inertia_corrected(_W, g_true, _IN, eps_ms)
    actual = OWChirpAnalysis.phase_correct(_W, gp, gpp, _IN, eps_ms * 1e-3)
    np.testing.assert_allclose(actual, _matlab_phase_correct(_W, gp, gpp, _IN, eps_ms), rtol=1e-12)
    np.testing.assert_allclose(actual[0], g_true.real, rtol=1e-9)
    np.testing.assert_allclose(actual[1], g_true.imag, rtol=1e-9)

    # Correcting the raw (inertia-containing) modulus in one step is the same.
    raw = (gp - _IN * _W**2) + 1j * gpp
    one_step = OWChirpAnalysis.correct_instrument_effects(
        _W, raw, _K["K_stress"], _K["K_strain"], _K["I"], 0.0, 0.0, eps_ms * 1e-3
    )
    np.testing.assert_allclose(one_step, actual, rtol=1e-9)


def _processed_measurement(omega, raw_modulus, constants, control_mode="stress"):
    dataset = SimpleNamespace(
        data_array_names=["angular frequency", "raw storage modulus", "raw loss modulus"],
        data_arrays=[omega, raw_modulus.real, raw_modulus.imag],
    )
    details = {"correction_constants": constants, "control_mode": control_mode}
    return SimpleNamespace(datasets=[dataset], details=details)


def test_calibrate_phase_delay_recovers_delay():
    """Calibrating against the true moduli returns the delay used to build the raw data."""
    ratio = _K["K_stress"] / _K["K_strain"]
    omega = np.logspace(0, np.log10(60), 80)
    eps = -0.8e-3
    raw = (_maxwell_plus_plateau(omega) - _IN * omega**2 + 1j * _K["mu"] * ratio * omega) * np.exp(
        1j * omega * eps
    )
    measurement = _processed_measurement(omega, raw, _K)

    reference = np.logspace(-0.5, 2, 30)
    g_ref = _maxwell_plus_plateau(reference)
    eps_ms = OWChirpAnalysis.calibrate_phase_delay(measurement, reference, g_ref.real, g_ref.imag)
    assert eps_ms == pytest.approx(eps * 1e3, abs=0.02)


@pytest.mark.parametrize(
    ("measurement", "message"),
    [
        (_processed_measurement(_W, _W + 0j, None, control_mode="strain"), "stress-controlled"),
        (
            SimpleNamespace(
                datasets=[
                    SimpleNamespace(data_array_names=["angular frequency"], data_arrays=[_W])
                ],
                details={},
            ),
            "raw storage modulus",
        ),
        (_processed_measurement(_W, _W + 0j, None), "overlap"),
    ],
)
def test_calibrate_phase_delay_rejects_unusable_input(measurement, message):
    with pytest.raises(ValueError, match=message):
        OWChirpAnalysis.calibrate_phase_delay(measurement, [100.0, 200.0], [1.0, 1.0], [1.0, 1.0])


def test_stress_controlled_arbitrary_wave_records_protocol_checks(datadir, caplog):
    """σOWCh protocol checks (Hudson-Kershaw et al. 2024) for HR/DHR Arbitrary Wave steps only."""

    def run(filename):
        mset = TriosRheoReader().data_from_filepath(
            datadir / filename, create_composite_datasets=True
        )
        caplog.clear()
        with caplog.at_level("INFO", logger="hermes_rheo.transforms.owchirp_analysis"):
            return OWChirpAnalysis()(mset).measurements, caplog.text

    (dhr, *_), text = run("test_dhr30_trios_owchirp.txt")
    # 1 s wait + 14 s chirp recorded up to 15 s: no rest after the chirp.
    assert dhr.details["post_chirp_rest"] == 0.0
    assert dhr.details["end_strain_rate_ratio"] < 0.01
    np.testing.assert_allclose(dhr.details["oversampling_ratio"], np.pi * 1024 / (30.0 * 14.0))
    assert "oversampling ratio" not in text

    (aw, fc, _), text = run(HR30_FILE)
    assert aw.details["oversampling_ratio"] < 4
    assert "oversampling ratio R = 3.83 < 4" in text
    assert "post_chirp_rest" not in fc.details  # built-in Frequency Chirp

    (ares, *_), _ = run(ARES_G3_FILE)
    assert "post_chirp_rest" not in ares.details


def test_strain_still_moving_at_end_of_record_is_reported(caplog):
    target = SimpleNamespace(details={})
    target.add_detail = target.details.__setitem__
    time = np.linspace(0, 15, 1500)
    with caplog.at_level("WARNING", logger="hermes_rheo.transforms.owchirp_analysis"):
        OWChirpAnalysis._check_stress_controlled_protocol(
            target, "Arbitrary Wave - 1", time, np.cos(time), 15.0, 14.0, 30.0
        )
    assert target.details["end_strain_rate_ratio"] > 0.01
    assert "still moving at the end of the record" in caplog.text
