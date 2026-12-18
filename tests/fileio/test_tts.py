import sys
import warnings

import numpy as np
import pytest
from piblin.data import Measurement, OneDimensionalCompositeDataset

from hermes_rheo.file_readers.trios_rheo_txt import TriosRheoReader
from hermes_rheo.transforms.automated_mastercurve import AutomatedMasterCurve
from hermes_rheo.transforms.owchirp_analysis import OWChirpAnalysis
from hermes_rheo.transforms.split_temperature_sweep import SplitTemperatureSweep


@pytest.mark.parametrize(
    ("filename", "expected_shifts"),
    [
        ("test_aresg2_trios_frequency_sweep_tts.txt", 20),
        ("test_aresg2_trios_owchirp_tts.txt", 10),
    ],
)
def test_tts_builds_master_curve(datadir, filename, expected_shifts):
    """Build a storage-modulus master curve."""
    data = TriosRheoReader().data_from_filepath(
        str(datadir.join(filename)), create_composite_datasets=True
    )

    master_curve = (
        OWChirpAnalysis()
        + AutomatedMasterCurve(
            state="temperature",
            y="storage modulus",
            vertical_shift=False,
            reverse_data=False,
        )
    )(data)

    assert len(master_curve.hparams[0]) == expected_shifts


def test_tts_sorts_non_monotonic_temperatures(datadir):
    """Sort temperature-sweep states before building a master curve."""
    data = TriosRheoReader().data_from_filepath(
        str(datadir.join("test_dhr30_trios_temp_sweep_tts.txt")),
        create_composite_datasets=True,
    )

    master_curve = (
        OWChirpAnalysis()
        + SplitTemperatureSweep(n_steps=5)
        + AutomatedMasterCurve(
            state="Temperature",
            state_mode="average",
            y="complex modulus",
            vertical_shift=False,
            reverse_data=False,
            sort_states=True,
        )
    )(data)

    assert len(master_curve.hparams[0]) == 26


def test_tts_returns_measurement_with_shift_data(datadir):
    """Expose shifted curves and shift factors as datasets."""
    data = TriosRheoReader().data_from_filepath(
        str(datadir.join("test_aresg2_trios_frequency_sweep_tts.txt")),
        create_composite_datasets=True,
    )
    master_curve = (
        OWChirpAnalysis()
        + AutomatedMasterCurve(state="temperature", y="storage modulus", vertical_shift=False)
    )(data)
    shifted, shifts = master_curve.datasets

    assert isinstance(master_curve, Measurement)
    assert all(
        isinstance(dataset, OneDimensionalCompositeDataset) for dataset in master_curve.datasets
    )
    assert len(shifted.data_arrays[0]) == len(shifted.data_arrays[1])
    assert len(shifts.data_arrays[0]) == 20
    assert master_curve.master_curve is not None
    master_curve.change_ref(master_curve.states[0])
    assert np.isclose(np.asarray(master_curve.datasets[1].data_arrays[1])[0], 1.0)
    assert master_curve.details["reference_state"] == master_curve.states[0]


def _maxwell_sweeps(
    temperatures=(0.0, 10.0, 20.0), log_shift_per_step=0.5, entropic=False, unit="°C"
):
    """Maxwell G', G'' sweeps whose time scale shifts by a known factor per state.

    With ``entropic=True`` the moduli also scale with the absolute temperature.
    """
    from piblin.data import ExperimentSet

    w = np.logspace(-1, 2, 25)
    measurements = []
    for i, temp in enumerate(temperatures):
        tau = 10 ** (-i * log_shift_per_step)
        wt = w * tau
        g0 = 1e5 * ((temp + 273.15) / 273.15 if entropic else 1.0)
        gp, gpp = g0 * wt**2 / (1 + wt**2), g0 * wt / (1 + wt**2)
        dataset = OneDimensionalCompositeDataset(
            data_arrays=[w, gp, gpp, gpp / gp, np.full_like(w, temp)],
            data_array_names=[
                "angular frequency",
                "storage modulus",
                "loss modulus",
                "tan(delta)",
                "temperature",
            ],
            data_array_units=["rad/s", "Pa", "Pa", "", unit],
            default_independent_name="angular frequency",
            default_dependent_name="storage modulus",
        )
        measurements.append(Measurement(datasets=[dataset], conditions={"temperature": temp}))
    return ExperimentSet(measurements=measurements)


def test_composite_master_curve_shares_shift_factors(datadir):
    """Share the complex-modulus shift factors by default; fit each quantity otherwise."""
    from hermes_rheo.transforms.automated_mastercurve import CompositeMasterCurve

    def build(y_quantities=("storage modulus", "loss modulus"), **kwargs):
        data = TriosRheoReader().data_from_filepath(
            str(datadir.join("test_aresg2_trios_frequency_sweep_tts.txt")),
            create_composite_datasets=True,
        )
        return CompositeMasterCurve(
            n_curves=len(y_quantities), y_quantities=list(y_quantities), **kwargs
        )(data)

    gp, gpp = build().measurements
    np.testing.assert_allclose(gp.hparams[0], gpp.hparams[0])
    assert gp.details["shift_mode"] == gpp.details["shift_mode"] == "shared"
    assert gpp.details["shift_source"] == "complex modulus"

    gp.change_ref(gp.states[3])
    assert not np.isclose(gpp.hparams[0][3], 1.0)
    for key in ("horizontal_shift_bounds", "shifts_at_bound", "neighbour_overlap"):
        assert gpp.details[key] == gp.details[key]

    (source,) = build(y_quantities=["complex modulus"]).measurements
    assert source.details["shift_mode"] == "shared"
    np.testing.assert_allclose(source.hparams[0], gpp.hparams[0])

    gp, gpp = build(shift_source=None).measurements
    assert gp.details["shift_mode"] == "independent"
    assert np.max(np.abs(np.log10(gp.hparams[0]) - np.log10(gpp.hparams[0]))) > 0.5


def test_master_curve_applies_given_shift_factors():
    """Apply user shift factors without fitting, given per state or as a dict."""
    a_t = [1.0, 0.5, 0.2]
    by_list = AutomatedMasterCurve(y="loss modulus", shift_factors=a_t)(_maxwell_sweeps())
    by_dict = AutomatedMasterCurve(
        y="loss modulus", shift_factors={20.0: 0.2, 0.0: 1.0, 10.0: 0.5}
    )(_maxwell_sweeps())

    for result in (by_list, by_dict):
        np.testing.assert_allclose(result.hparams[0], a_t)
        assert result.details["shift_mode"] == "shared"
    with pytest.raises(ValueError, match="3 states"):
        AutomatedMasterCurve(shift_factors=[1.0, 0.5])(_maxwell_sweeps())


def test_master_curve_computes_missing_complex_modulus():
    """Compute |G*| from G' and G'' with a warning when the column is missing."""
    with pytest.warns(UserWarning, match="complex modulus"):
        result = AutomatedMasterCurve(y="complex modulus")(_maxwell_sweeps())
    np.testing.assert_allclose(np.log10(result.hparams[0]), [0.0, -0.5, -1.0], atol=0.05)


def test_master_curve_requires_optional_mastercurves(monkeypatch):
    """Explain how to install mastercurves when it is missing."""
    import hermes_rheo.transforms.automated_mastercurve as amc

    monkeypatch.setitem(sys.modules, "mastercurves", None)
    monkeypatch.delitem(vars(amc), "MasterCurveExtended", raising=False)
    with pytest.raises(ImportError, match=r"hermes-rheo\[mastercurves\]"):
        AutomatedMasterCurve(y="loss modulus")(_maxwell_sweeps())


def test_master_curve_flags_shifts_on_bound_and_low_overlap():
    """Warn when a neighbour shift is truncated by shift_bounds or poorly overlapping."""
    data = _maxwell_sweeps(log_shift_per_step=2.5)
    with pytest.warns(UserWarning, match="sits on shift_bounds"):
        clipped = AutomatedMasterCurve(y="storage modulus")(data)
    np.testing.assert_allclose(np.diff(np.log10(clipped.hparams[0])), [-2.0, -2.0], atol=1e-3)
    assert clipped.details["shifts_at_bound"] == [[0.0, 10.0], [10.0, 20.0]]

    with pytest.warns(UserWarning, match="overlap by less than min_overlap") as record:
        wide = AutomatedMasterCurve(y="storage modulus", shift_bounds=(1e-4, 1), min_overlap=0.5)(
            _maxwell_sweeps(log_shift_per_step=2.5)
        )
    assert not any("sits on shift_bounds" in str(w.message) for w in record)
    np.testing.assert_allclose(np.diff(np.log10(wide.hparams[0])), [-2.5, -2.5], atol=0.05)
    assert wide.details["horizontal_shift_bounds"] == [1e-4, 1.0]
    assert wide.details["shifts_at_bound"] == []
    np.testing.assert_array_less(wide.details["neighbour_overlap"], 0.5)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        AutomatedMasterCurve(y="storage modulus", shift_bounds=(1e-4, 1), min_overlap=None)(
            _maxwell_sweeps(log_shift_per_step=2.5)
        )
    assert not [w for w in record if "master curve:" in str(w.message)]


def test_shift_diagnostics_flags_shift_just_inside_bound():
    """Count a shift the optimiser stops slightly inside the bound as on the bound."""
    from types import SimpleNamespace

    from hermes_rheo.transforms.automated_mastercurve import _shift_diagnostics

    log_steps = [-1.9999, -1.99, -0.5]  # 1e-4 and 1e-2 decades inside the 1e-2 bound
    master_curve = SimpleNamespace(
        states=[0.0, 10.0, 20.0, 30.0],
        hparams=[10 ** np.concatenate([[0.0], np.cumsum(log_steps)])],
        xtransformed=[np.linspace(0.0, 1.0, 5)] * 4,
    )
    with pytest.warns(UserWarning, match="sits on shift_bounds"):
        _shift_diagnostics(master_curve, (1e-2, 1), None, "storage modulus", "temperature")
    assert master_curve.shifts_at_bound == [[0.0, 10.0]]


def test_master_curve_change_ref_propagates_step_uncertainties():
    """Accumulate the neighbour-step uncertainties from the new reference on both sides."""
    steps = np.array([0.0, 0.1, 0.2, 0.3])
    a_t = np.array([1.0, 0.5, 0.2, 0.1])
    b_t = np.array([1.0, 1.1, 1.2, 1.3])
    from_first = np.sqrt(np.cumsum(steps**2))
    mc = AutomatedMasterCurve(
        y="loss modulus",
        shift_factors=list(a_t),
        shift_uncertainties=list(a_t * from_first),
        vertical_shift_factors=list(b_t),
        vertical_shift_uncertainties=list(b_t * from_first),
    )(_maxwell_sweeps(temperatures=(0.0, 10.0, 20.0, 30.0)))
    np.testing.assert_allclose(mc.details["horizontal_step_uncertainties"], steps)

    def relative(kind):
        return np.divide(
            mc.details[f"{kind}_shift_uncertainties"], mc.details[f"{kind}_shift_factors"]
        )

    for ref, expected in (
        (3, [np.sqrt(0.14), np.sqrt(0.13), 0.3, 0.0]),
        (1, [0.1, 0.0, 0.2, np.sqrt(0.13)]),
        (3, [np.sqrt(0.14), np.sqrt(0.13), 0.3, 0.0]),
    ):
        mc.change_ref(mc.states[ref])
        np.testing.assert_allclose(mc.hparams[0], a_t / a_t[ref])
        np.testing.assert_allclose(relative("horizontal"), expected)
        np.testing.assert_allclose(relative("vertical"), expected)
    np.testing.assert_allclose(mc.details["vertical_step_uncertainties"], steps)

    with pytest.raises(ValueError, match="nearest: 30"):
        mc.change_ref(29.0)


def test_master_curve_entropic_vertical_shift():
    """b_T = T_ref/T in kelvin; only the horizontal shifts are fitted."""
    from hermes_rheo.transforms.automated_mastercurve import CompositeMasterCurve

    temperatures = (0.0, 20.0, 40.0, 60.0)
    kelvin = np.array(temperatures) + 273.15
    data = _maxwell_sweeps(temperatures, entropic=True)

    master = AutomatedMasterCurve(y="storage modulus", vertical_shift="entropic")(data)
    assert np.allclose(np.diff(np.log10(master.hparams[0])), -0.5, atol=0.01)
    assert np.allclose(master.vparams[0], kelvin[0] / kelvin)
    assert master.details["vertical_shift"] == "entropic"
    master.change_ref(master.states[2])
    assert np.allclose(master.vparams[0], kelvin[2] / kelvin)

    curves = CompositeMasterCurve(
        n_curves=2,
        y_quantities=["loss modulus", "tan(delta)"],
        vertical_shift="entropic",
        shift_source="tan(delta)",
    )(data)
    loss, tan_delta = curves.measurements
    assert np.allclose(loss.vparams[0], kelvin[0] / kelvin)
    assert not tan_delta.vparams
    assert np.allclose(loss.hparams[0], tan_delta.hparams[0])

    with pytest.raises(ValueError, match="dimensionless"):
        AutomatedMasterCurve(y="tan(delta)", vertical_shift="entropic")
    with pytest.raises(ValueError, match="temperature in °C or K"):
        AutomatedMasterCurve(y="storage modulus", vertical_shift="entropic")(
            _maxwell_sweeps(unit="s")
        )


def test_master_curve_does_not_flag_unshifted_states():
    """A ratio of 1 means no shift (e.g. no cure progress), not a truncated shift."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        mc = AutomatedMasterCurve(y="storage modulus")(_maxwell_sweeps(log_shift_per_step=0.0))
    assert not [w for w in record if "master curve:" in str(w.message)]
    np.testing.assert_allclose(mc.hparams[0], 1.0, atol=1e-3)
    assert mc.details["shifts_at_bound"] == []

    with pytest.raises(ValueError, match="shift_bounds"):
        AutomatedMasterCurve(shift_bounds=(1, 1e-2))
