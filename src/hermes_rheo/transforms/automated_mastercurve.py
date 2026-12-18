import warnings

import numpy as np
import pandas as pd
from piblin.data import MeasurementSet, OneDimensionalCompositeDataset
from piblin.data.data_collections.measurement import Measurement
from piblin.transform.abc.measurement_set_transform import MeasurementSetTransform

from hermes_rheo import __version__
from hermes_rheo.transforms.states_to_conditions import summarize_state

METHOD = "mastercurves (Gaussian-process superposition; Lennon et al. 2023, doi:10.1017/dce.2023.3)"

_MASTERCURVES_INSTALL_HINT = (
    "AutomatedMasterCurve and CompositeMasterCurve require the optional "
    "dependency mastercurves (GPL-3.0). Install it with:\n\n"
    '    pip install "hermes-rheo[mastercurves]"'
)


def _import_mastercurves():
    """Return ``(MasterCurve, Multiply)`` from mastercurves, imported on first use."""
    try:
        from mastercurves import MasterCurve
        from mastercurves.transforms import Multiply
    except ImportError as exc:
        raise ImportError(_MASTERCURVES_INSTALL_HINT) from exc
    return MasterCurve, Multiply


def _master_curve_class():
    """Return :class:`MasterCurveExtended`, creating it on first use."""
    cls = globals().get("MasterCurveExtended")
    if cls is None:
        master_curve_base, _ = _import_mastercurves()
        cls = type(
            "MasterCurveExtended",
            (master_curve_base,),
            {
                "__doc__": (
                    ":class:`mastercurves.MasterCurve` with an Excel export and a "
                    "reference change that propagates shift uncertainties correctly."
                ),
                "__module__": __name__,
                "to_excel": _master_curve_to_excel,
                "change_ref": _master_curve_change_ref,
            },
        )
        globals()["MasterCurveExtended"] = cls
    return cls


def __getattr__(name):
    # mastercurves is optional, so MasterCurveExtended is only built when requested.
    if name == "MasterCurveExtended":
        return _master_curve_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _master_curve_to_excel(self, filename):
    """Write original and shifted data to an Excel file in long format.

    Columns are ``State``, ``X_Transformed``, ``Y_Transformed``,
    ``X_Data`` and ``Y_Data``. Values are returned to linear scale
    (the master curve works on log-transformed data).

    Parameters
    ----------
    filename : str or path-like
        Output ``.xlsx`` path.

    Raises
    ------
    ValueError
        If the master curve has not been constructed.
    """
    if (
        not hasattr(self, "states")
        or not hasattr(self, "xtransformed")
        or not hasattr(self, "ytransformed")
    ):
        raise ValueError(
            "Master curve data is missing. Ensure the master curve is properly constructed."
        )

    def flat_exp(blocks):
        return np.exp([val for block in blocks for val in block])

    df_long = pd.DataFrame(
        {
            "State": np.repeat(self.states, [len(block) for block in self.xtransformed]),
            "X_Transformed": flat_exp(self.xtransformed),
            "Y_Transformed": flat_exp(self.ytransformed),
            "X_Data": flat_exp(self.xdata),
            "Y_Data": flat_exp(self.ydata),
        }
    )
    df_long.to_excel(filename, index=False)
    print(f"Data has been exported to {filename}.")


def _step_uncertainties(params, uncertainties):
    """Relative uncertainty of each shift factor with respect to the previous state.

    *uncertainties* are absolute and accumulated from one reference state
    along the superposition order, as mastercurves reports them. Undoing the
    accumulation gives one value per neighbour step that does not depend on
    the reference state; the first entry is 0.
    """
    rel = np.abs(np.asarray(uncertainties, float) / np.asarray(params, float))
    return [0.0, *np.sqrt(np.abs(np.diff(rel**2))).tolist()]


def _cumulative_uncertainties(params, steps, ref_idx):
    """Absolute uncertainties of *params*, accumulated from the state at *ref_idx*."""
    steps = np.asarray(steps, float)
    rel = np.zeros(len(steps))
    for i in range(ref_idx - 1, -1, -1):
        rel[i] = np.hypot(rel[i + 1], steps[i + 1])
    for i in range(ref_idx + 1, len(steps)):
        rel[i] = np.hypot(rel[i - 1], steps[i])
    return (np.asarray(params, float) * rel).tolist()


def _store_step_uncertainties(master_curve):
    """Store the neighbour-step uncertainties of the current shift factors on *master_curve*."""
    master_curve.hstep_uncertainties = _step_uncertainties(
        master_curve.hparams[0], master_curve.huncertainties[0]
    )
    if master_curve.vparams:
        master_curve.vstep_uncertainties = _step_uncertainties(
            master_curve.vparams[0], master_curve.vuncertainties[0]
        )


def _master_curve_change_ref(self, ref_state, a_ref=1, b_ref=1):
    """Change the reference state of the master curve.

    Same arguments as :meth:`mastercurves.MasterCurve.change_ref`: if
    *ref_state* is one of the states (and *a_ref*, *b_ref* are 1), the shift
    factors are divided by those of that state; otherwise by *a_ref* and
    *b_ref*. The uncertainties are accumulated again from the new reference
    using the stored neighbour-step uncertainties, so repeated calls stay
    consistent. This replaces the mastercurves 0.2.x method, which uses the
    wrong neighbour step for states below the new reference, stops updating
    the uncertainties after the first call and stores vertical uncertainties
    as nested lists.
    """
    match = np.flatnonzero(np.isclose(np.asarray(self.states, float), float(ref_state)))
    for kind, transforms, scale in (
        ("h", self.htransforms, a_ref),
        ("v", self.vtransforms, b_ref),
    ):
        if len(transforms) != 1 or transforms[0].type != "Multiply":
            continue
        params = getattr(self, f"{kind}params")
        uncertainties = getattr(self, f"{kind}uncertainties")
        steps = getattr(self, f"{kind}step_uncertainties", None)
        if steps is None:
            steps = _step_uncertainties(params[0], uncertainties[0])
            setattr(self, f"{kind}step_uncertainties", steps)
        values = np.asarray(params[0], float)
        if match.size and scale == 1:
            idx = int(match[0])
            values = values / values[idx]
            uncertainties[0] = _cumulative_uncertainties(values, steps, idx)
        else:
            values = values / scale
            uncertainties[0] = (np.asarray(uncertainties[0], float) / scale).tolist()
        params[0] = values.tolist()
    self._shift_data()


def _units_by_name(measurement):
    """Map data-array names to units over all datasets of *measurement*."""
    units = {}
    for dataset in measurement.datasets:
        for name, unit in zip(dataset.data_array_names, dataset.data_array_units, strict=False):
            units.setdefault(name, unit)
    return units


def _shared_items(dicts):
    """Return the key/value pairs identical across all *dicts*."""
    if not dicts:
        return {}
    shared = dict(dicts[0])
    for other in dicts[1:]:
        shared = {k: v for k, v in shared.items() if k in other and np.array_equal(other[k], v)}
    return shared


_DIMENSIONLESS = {"tan(delta)", "phase angle", "loss factor"}

_CELSIUS_UNITS = {"°c", "c", "degc", "deg c", "℃", "celsius"}
_KELVIN_UNITS = {"k", "kelvin"}


def _check_vertical_shift(vertical_shift):
    """Validate the ``vertical_shift`` setting."""
    if vertical_shift not in (True, False, "entropic"):
        raise ValueError(
            f"vertical_shift must be True, False or 'entropic', got {vertical_shift!r}."
        )


def _kelvin(states, unit, state):
    """Return *states* in kelvin, given their *unit* (°C or K)."""
    unit_key = str(unit).strip().lower()
    temperatures = np.asarray(states, float)
    if unit_key in _CELSIUS_UNITS:
        temperatures = temperatures + 273.15
    elif unit_key not in _KELVIN_UNITS:
        raise ValueError(
            f"vertical_shift='entropic' needs '{state}' to be a temperature in °C or K, "
            f"but its unit is {unit!r}."
        )
    if np.any(temperatures <= 0):
        raise ValueError("vertical_shift='entropic' needs absolute temperatures above 0 K.")
    return temperatures


def _set_entropic_shifts(master_curve, kelvin):
    """Add fixed vertical shift factors b_T = T_ref/T to *master_curve*.

    The reference is the state whose horizontal shift factor is 1, so both
    shifts refer to the same state.
    """
    _, multiply = _import_mastercurves()
    ref = int(np.argmin(np.abs(np.log(np.asarray(master_curve.hparams[0], float)))))
    master_curve.add_vtransform(multiply())
    master_curve.vparams = [(kelvin[ref] / kelvin).tolist()]
    master_curve.vuncertainties = [[0.0] * len(kelvin)]
    master_curve.vertical_shift_mode = "entropic"
    master_curve._shift_data()


def _xy_arrays(dataset, x, y):
    """Return the *x* and *y* arrays of *dataset*.

    A missing ``"complex modulus"`` is computed as
    ``sqrt(G'^2 + G''^2)`` from ``"storage modulus"`` and ``"loss modulus"``.
    """
    names = list(dataset.data_array_names)
    if y in names or y != "complex modulus":
        dataset.switch_coordinates(independent_name=x, dependent_name=y)
        return np.asarray(dataset.x_values, float), np.asarray(dataset.y_values, float)
    if "storage modulus" not in names or "loss modulus" not in names:
        raise ValueError(
            "'complex modulus' is not in the data and cannot be computed: "
            "'storage modulus' and 'loss modulus' are also needed."
        )
    warnings.warn(
        "'complex modulus' is not in the data; computed as "
        "sqrt(storage modulus**2 + loss modulus**2).",
        UserWarning,
        stacklevel=4,
    )
    arrays = dict(zip(names, dataset.data_arrays, strict=False))
    gp = np.asarray(arrays["storage modulus"], float)
    gpp = np.asarray(arrays["loss modulus"], float)
    return np.asarray(arrays[x], float), np.sqrt(gp**2 + gpp**2)


def _align_shifts(values, states, name):
    """Return *values* (a sequence or a ``{state: factor}`` dict) ordered like *states*."""
    if isinstance(values, dict):
        keys = np.asarray(list(values), float)
        out = []
        for s in states:
            match = np.flatnonzero(np.isclose(keys, float(s)))
            if match.size == 0:
                raise ValueError(f"{name} has no entry for state {s}.")
            out.append(float(list(values.values())[match[0]]))
        return out
    values = [float(v) for v in np.ravel(values)]
    if len(values) != len(states):
        raise ValueError(
            f"{name} has {len(values)} entries but there are {len(states)} states; "
            "pass one factor per state (in the sorted state order) or a {state: factor} dict."
        )
    return values


_DIAGNOSTICS = ("shift_bounds", "shifts_at_bound", "neighbour_overlap")

#: A neighbour shift within this many decades of a bound counts as on the bound,
#: whatever the bound; the optimiser can stop slightly inside it.
_BOUND_TOL_DECADES = 1e-3


def _diagnostic_details(master_curve):
    """Details entries for the fit checks stored by :func:`_shift_diagnostics`."""
    if not hasattr(master_curve, "shift_bounds"):
        return {}
    return {
        "horizontal_shift_bounds": master_curve.shift_bounds,
        "shifts_at_bound": master_curve.shifts_at_bound,
        "neighbour_overlap": master_curve.neighbour_overlap,
    }


def _shift_diagnostics(master_curve, bounds, min_overlap, y, state):
    """Flag fitted neighbour shifts that sit on a bound or rest on little data overlap.

    Stores ``shift_bounds``, ``shifts_at_bound`` (pairs of neighbouring
    states whose shift ratio lies within ``_BOUND_TOL_DECADES`` of a bound
    other than 1) and
    ``neighbour_overlap`` (shared log-x range of each neighbouring pair of
    shifted curves, as a fraction of the narrower curve's range) on
    *master_curve* and warns about both.
    """
    states = [float(s) for s in master_curve.states]
    a_t = np.asarray(master_curve.hparams[0], float)
    log_ratios = np.log10(a_t[1:] / a_t[:-1])
    # A ratio of 1 is no shift (e.g. a cured sample), not a truncated one.
    log_bounds = [np.log10(b) for b in bounds if b != 1]
    at_bound = [
        [states[i], states[i + 1]]
        for i, log_ratio in enumerate(log_ratios)
        if any(abs(log_ratio - lb) <= _BOUND_TOL_DECADES for lb in log_bounds)
    ]

    overlap = []
    blocks = [np.asarray(b, float) for b in master_curve.xtransformed]
    for b1, b2 in zip(blocks[:-1], blocks[1:], strict=False):
        span = min(np.ptp(b1), np.ptp(b2)) if b1.size and b2.size else 0.0
        if span > 0:
            overlap.append(float((min(b1.max(), b2.max()) - max(b1.min(), b2.min())) / span))
        else:
            overlap.append(float("nan"))

    master_curve.shift_bounds = [float(b) for b in bounds]
    master_curve.shifts_at_bound = at_bound
    master_curve.neighbour_overlap = overlap

    if at_bound:
        pairs = ", ".join(f"{s1:g} and {s2:g}" for s1, s2 in at_bound)
        warnings.warn(
            f"'{y}' master curve: the shift between neighbouring {state} states "
            f"{pairs} sits on shift_bounds={tuple(bounds)}, so the true shift may be "
            "larger. Widen shift_bounds (e.g. (1e-4, 1) for time-temperature "
            "superposition near Tg) and check the result.",
            UserWarning,
            stacklevel=2,
        )
    if min_overlap is not None:
        low = [
            f"{states[i]:g} and {states[i + 1]:g} ({o:.2f})"
            for i, o in enumerate(overlap)
            if o < min_overlap
        ]
        if low:
            warnings.warn(
                f"'{y}' master curve: shifted curves of neighbouring {state} states "
                f"{', '.join(low)} overlap by less than min_overlap={min_overlap:g} of "
                "the narrower curve's range, so their shift is poorly constrained by "
                "the data.",
                UserWarning,
                stacklevel=2,
            )


class MasterCurveMeasurement(Measurement):
    """Piblin measurement holding a superposed master curve.

    Datasets
    --------
    0. Master curve: one-dimensional composite dataset with the shifted
       abscissa (``x``), shifted ordinate (``y``) and the ``state`` of each
       point, in linear scale and sorted by ``x``.
    1. Shift factors: horizontal shift factor (and vertical shift factor if
       fitted) against the state.

    Details hold the method, reference state, shift parameters and
    uncertainties, and software. The fitted :class:`mastercurves.MasterCurve`
    is available as :attr:`master_curve`.

    Parameters
    ----------
    master_curve : MasterCurveExtended
        The fitted master curve (log-transformed data).
    state, x, y : str
        Names of the shift variable, abscissa and ordinate arrays.
    units : dict of str to str
        Units by array name, as found on the source datasets.
    conditions, details : dict, optional
        Metadata copied from the source measurements.
    reference_state : float, optional
        Reference state. Defaults to the state whose shift factor is closest
        to one.
    """

    def __init__(
        self, master_curve, state, x, y, units, conditions=None, details=None, reference_state=None
    ):
        self.master_curve = master_curve
        self._build_args = (state, x, y, units, conditions, details)
        x_all = np.exp(np.concatenate([np.asarray(b, float) for b in master_curve.xtransformed]))
        y_all = np.exp(np.concatenate([np.asarray(b, float) for b in master_curve.ytransformed]))
        s_all = np.repeat(
            np.asarray(master_curve.states, float),
            [len(b) for b in master_curve.xtransformed],
        )
        order = np.argsort(x_all, kind="stable")
        curve = OneDimensionalCompositeDataset(
            data_arrays=[x_all[order], y_all[order], s_all[order]],
            data_array_names=[x, y, state],
            data_array_units=[units.get(x, ""), units.get(y, ""), units.get(state, "")],
            default_independent_name=x,
            default_dependent_name=y,
        )

        arrays = [
            np.asarray(master_curve.states, float),
            np.asarray(master_curve.hparams[0], float),
        ]
        names = [state, "horizontal shift factor"]
        shift_units = [units.get(state, ""), ""]
        if master_curve.vparams:
            arrays.append(np.asarray(master_curve.vparams[0], float))
            names.append("vertical shift factor")
            shift_units.append("")
        shifts = OneDimensionalCompositeDataset(
            data_arrays=arrays,
            data_array_names=names,
            data_array_units=shift_units,
            default_independent_name=state,
            default_dependent_name="horizontal shift factor",
        )

        a_t = np.asarray(master_curve.hparams[0], float)
        states = np.asarray(master_curve.states, float)
        meta = dict(details or {})
        meta.update(
            {
                "method": METHOD,
                "reference": "https://doi.org/10.1017/dce.2023.3",
                "software": f"hermes-rheo {__version__}; mastercurves",
                "state": state,
                "x": x,
                "y": y,
                "reference_state": float(
                    states[np.argmin(np.abs(np.log(a_t)))]
                    if reference_state is None
                    else reference_state
                ),
                "horizontal_shift_factors": a_t.tolist(),
                "horizontal_shift_uncertainties": np.asarray(
                    master_curve.huncertainties[0], float
                ).tolist(),
                "vertical_shift": (
                    getattr(master_curve, "vertical_shift_mode", True)
                    if master_curve.vparams
                    else False
                ),
                "shift_mode": getattr(master_curve, "shift_mode", "independent"),
                "shift_source": getattr(master_curve, "shift_source", y),
            }
        )
        meta.update(_diagnostic_details(master_curve))
        if hasattr(master_curve, "hstep_uncertainties"):
            meta["horizontal_step_uncertainties"] = [
                float(v) for v in master_curve.hstep_uncertainties
            ]
        if master_curve.vparams:
            meta["vertical_shift_factors"] = np.asarray(master_curve.vparams[0], float).tolist()
            meta["vertical_shift_uncertainties"] = np.asarray(
                master_curve.vuncertainties[0], float
            ).tolist()
            if hasattr(master_curve, "vstep_uncertainties"):
                meta["vertical_step_uncertainties"] = [
                    float(v) for v in master_curve.vstep_uncertainties
                ]
        super().__init__(datasets=[curve, shifts], conditions=conditions, details=meta)

    @property
    def states(self):
        """States of the superposed data, in superposition order."""
        return self.master_curve.states

    @property
    def hparams(self):
        """Horizontal shift parameters (``hparams[0]`` holds the shift factors)."""
        return self.master_curve.hparams

    @property
    def vparams(self):
        """Vertical shift parameters."""
        return self.master_curve.vparams

    @property
    def xtransformed(self):
        """Log-scale shifted abscissa blocks, one per state."""
        return self.master_curve.xtransformed

    @property
    def ytransformed(self):
        """Log-scale shifted ordinate blocks, one per state."""
        return self.master_curve.ytransformed

    def change_ref(self, state):
        """Change the reference state and refresh the piblin datasets and details.

        *state* must be one of :attr:`states`. Shift factors are divided by
        those of *state* and their uncertainties are accumulated again from
        it.

        Raises
        ------
        ValueError
            If *state* is not one of :attr:`states`.
        """
        states = np.asarray(self.master_curve.states, float)
        match = np.flatnonzero(np.isclose(states, float(state)))
        if match.size == 0:
            nearest = states[np.argmin(np.abs(states - float(state)))]
            raise ValueError(
                f"Reference state {state} is not one of the master-curve states "
                f"(nearest: {nearest:g}). Pick one of .states, e.g. "
                "min(mc.states, key=lambda s: abs(s - target))."
            )
        state = self.master_curve.states[int(match[0])]
        self.master_curve.change_ref(state)
        self.__init__(self.master_curve, *self._build_args, reference_state=state)

    def _refresh(self):
        """Rebuild datasets and details after attributes of ``master_curve`` changed."""
        self.__init__(
            self.master_curve,
            *self._build_args,
            reference_state=self.details["reference_state"],
        )

    def plot(self, *args, **kwargs):
        """Plot the master curve; see :meth:`mastercurves.MasterCurve.plot`."""
        return self.master_curve.plot(*args, **kwargs)

    def to_excel(self, filename):
        """Export original and shifted data; see :meth:`MasterCurveExtended.to_excel`."""
        self.master_curve.to_excel(filename)


class MasterCurveSet(MeasurementSet):
    """Piblin measurement set of master curves, one per quantity.

    Provides :meth:`get_mastercurve` and :attr:`available_quantities` for
    downstream steps such as :class:`~hermes_rheo.transforms.fit_model.FitModel`.
    """

    def __init__(self, measurements=None, quantities=None):
        super().__init__(measurements=measurements, merge_redundant=False)
        self.quantities = list(quantities or [])

    def get_mastercurve(self, quantity):
        """Return the master-curve measurement for *quantity* (case-insensitive), or None."""
        q_norm = str(quantity).strip().lower()
        for name, measurement in zip(self.quantities, self.measurements, strict=False):
            if str(name).strip().lower() == q_norm:
                return measurement
        return None

    @property
    def available_quantities(self):
        """Lower-cased names of the quantities with a master curve."""
        return [str(q).strip().lower() for q in self.quantities]


class AutomatedMasterCurve(MeasurementSetTransform):
    r"""Superpose a measurement set into a master curve (Gaussian-process method).

    Wraps the ``mastercurves`` package, which learns a Gaussian-process model
    of the data and finds shift factors by maximum a posteriori estimation
    [1]_. Data are log-transformed; horizontal shifts (and optionally
    vertical shifts) are multiplicative.

    ``mastercurves`` is GPL-3.0 licensed and therefore an optional
    dependency, imported only when shift factors are fitted or applied.
    Install it with ``pip install "hermes-rheo[mastercurves]"``.

    Parameters
    ----------
    state : str, default "temperature"
        Name of the data array used as the shift variable. Its value per
        measurement is summarized with
        :func:`~hermes_rheo.transforms.states_to_conditions.summarize_state`
        and stored as a condition.
    state_mode : {"average", "first point", "last point"}, default "average"
        How each measurement's state value is computed from its array.
    x : str, default "angular frequency"
        Name of the abscissa array.
    y : str, default "storage modulus"
        Name of the ordinate array.
    vertical_shift : bool or "entropic", default False
        ``True`` also fits multiplicative vertical shift factors.
        ``"entropic"`` instead applies the fixed factor
        :math:`b_T = T_\mathrm{ref}/T` (absolute temperatures) to ``y``, the
        entropic correction of rubber elasticity with density changes
        neglected [2]_, and fits only the horizontal shifts. It needs a
        temperature ``state`` in °C or K and cannot be used for dimensionless
        quantities (``"tan(delta)"``, ``"phase angle"``, ``"loss factor"``).
    reverse_data : bool, default False
        Reverse the (sorted) data order before superposition.
    measurements : list of int, optional
        Indices of measurements to use. All are used if None.
    sort_states : bool, default True
        Sort the measurements by ascending state value.
    ref_state_idx : int, optional
        Index into the ordered states of the reference state; if given, the
        shift factors are re-referenced to it.
    shift_factors : sequence of float or dict, optional
        Horizontal shift factors to apply instead of fitting them, e.g. the
        shift factors of another quantity. Either one factor per state in the
        final state order (after ``sort_states``/``reverse_data``) or a
        ``{state: factor}`` dict. When given, no superposition is run.
    vertical_shift_factors : sequence of float or dict, optional
        Vertical shift factors to apply with ``shift_factors``. Only used
        when ``shift_factors`` is given.
    shift_uncertainties, vertical_shift_uncertainties : sequence of float or dict, optional
        Uncertainties to report with the applied shift factors (zeros if
        None).
    shift_source : str, optional
        Label of the quantity the applied shift factors come from; stored in
        ``details["shift_source"]``.
    shift_bounds : tuple of float, default (1e-2, 1)
        Lower and upper bounds on the ratio between the horizontal shift
        factors of neighbouring states, in superposition order (the
        ``bounds`` of ``mastercurves.transforms.Multiply``). The default
        allows each step to shift by up to two decades, in one direction
        only; an upper bound above 1 allows non-monotonic shifts. For
        time-temperature superposition through the glass transition, where
        one 10 °C step can exceed two decades, use ``(1e-4, 1)``.
        Vertical shifts are solved analytically and are not bounded.
    min_overlap : float or None, default 0.1
        Warn when the shifted curves of two neighbouring states share less
        than this fraction of the narrower curve's (log) abscissa range, so
        that their shift is poorly constrained by the data. Negative
        overlaps are gaps. ``None`` disables the check.

    Notes
    -----
    If ``y="complex modulus"`` is not in the data, it is computed from
    ``"storage modulus"`` and ``"loss modulus"`` and a warning is raised.

    For fitted shift factors, a warning is raised when a neighbour shift
    sits on a ``shift_bounds`` limit other than 1 (the shift may be
    truncated) or when neighbouring curves overlap less than
    ``min_overlap``. ``details["horizontal_shift_bounds"]``,
    ``details["shifts_at_bound"]`` (pairs of neighbouring states) and
    ``details["neighbour_overlap"]`` (one value per pair) record the checks.

    Shift-factor uncertainties come from mastercurves: each neighbour shift
    gets an uncertainty from the curvature of the Gaussian-process
    objective, and these are accumulated from the reference state.
    ``details["horizontal_shift_uncertainties"]`` holds the accumulated
    absolute uncertainties; ``details["horizontal_step_uncertainties"]``
    holds the relative uncertainty of each shift factor with respect to the
    previous state in superposition order (first entry 0), which does not
    depend on the reference state (likewise ``vertical_*``).
    :meth:`MasterCurveMeasurement.change_ref` accumulates the uncertainties
    again from the new reference.

    Returns
    -------
    MasterCurveMeasurement
        From ``apply_to``: a piblin measurement with the master-curve
        dataset (shifted ``x``, ``y`` and ``state``) and a shift-factor
        dataset (state against horizontal/vertical shift factors). Details
        hold the method, reference state, shift factors and uncertainties,
        and software. The ``mastercurves`` object is ``result.master_curve``.

    References
    ----------
    .. [1] Lennon, K. R., McKinley, G. H. and Swan, J. W. "A data-driven
       method for automated data superposition with applications in soft
       matter science", Data-Centric Engineering 4, e13 (2023).
       https://doi.org/10.1017/dce.2023.3
       Code: https://github.com/krlennon/mastercurves
    .. [2] Ferry, J. D. Viscoelastic Properties of Polymers, 3rd ed., Wiley,
       New York (1980), Chapter 11.
    """

    def __init__(
        self,
        state="temperature",
        state_mode="average",
        x="angular frequency",
        y="storage modulus",
        vertical_shift=False,
        reverse_data=False,
        measurements=None,
        sort_states=True,
        ref_state_idx=None,
        shift_factors=None,
        vertical_shift_factors=None,
        shift_uncertainties=None,
        vertical_shift_uncertainties=None,
        shift_source=None,
        shift_bounds=(1e-2, 1),
        min_overlap=0.1,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        lo, hi = (float(b) for b in shift_bounds)
        if not 0 < lo < hi:
            raise ValueError(f"shift_bounds must satisfy 0 < lower < upper, got {shift_bounds}.")
        self.shift_bounds = (lo, hi)
        _check_vertical_shift(vertical_shift)
        if vertical_shift == "entropic" and y in _DIMENSIONLESS:
            raise ValueError(
                f"vertical_shift='entropic' scales moduli; '{y}' is dimensionless and is "
                "not shifted vertically."
            )
        self.min_overlap = min_overlap
        self.shift_factors = shift_factors
        self.vertical_shift_factors = vertical_shift_factors
        self.shift_uncertainties = shift_uncertainties
        self.vertical_shift_uncertainties = vertical_shift_uncertainties
        self.shift_source = shift_source
        self.state = state
        self.state_mode = state_mode
        self.x = x
        self.y = y
        self.vertical_shift = vertical_shift
        self.reverse_data = reverse_data
        self.measurements = measurements
        self.sort_states = sort_states
        self.ref_state_idx = ref_state_idx

    def _apply(self, target, **kwargs):
        """Superpose the selected measurements.

        Returns
        -------
        MasterCurveMeasurement
            The superposed master curve.

        Raises
        ------
        ValueError
            If the state is missing from a measurement or ``state_mode`` is invalid.
        """
        for measurement in target.measurements:
            measurement.add_condition(
                self.state, summarize_state(measurement, self.state, self.state_mode)
            )

        states = []
        x_data = []
        y_data = []

        measurements_to_use = target.measurements
        if self.measurements is not None:
            measurements_to_use = [target.measurements[i] for i in self.measurements]

        for measurement in measurements_to_use:
            x_values, y_values = _xy_arrays(measurement.datasets[0], self.x, self.y)

            # Only NaNs in log(y) (non-positive y) are dropped.
            log_x_values = np.log(x_values)
            log_y_values = np.log(y_values)

            valid_indices = ~np.isnan(log_y_values)

            states.append(measurement.conditions[self.state])
            x_data.append(log_x_values[valid_indices])
            y_data.append(log_y_values[valid_indices])

        if self.sort_states:
            order = np.argsort(states)
            states = [states[i] for i in order]
            x_data = [x_data[i] for i in order]
            y_data = [y_data[i] for i in order]

        if self.reverse_data:
            states = states[::-1]
            x_data = x_data[::-1]
            y_data = y_data[::-1]

        units = _units_by_name(measurements_to_use[0])
        entropic = self.vertical_shift == "entropic"
        if entropic:
            kelvin = _kelvin(states, units.get(self.state, ""), self.state)

        _, Multiply = _import_mastercurves()
        master_curve = _master_curve_class()()
        master_curve.add_data(x_data, y_data, states)
        master_curve.add_htransform(Multiply(bounds=self.shift_bounds))

        if self.shift_factors is None:
            apply_vertical = bool(self.vertical_shift) and not entropic
        else:
            apply_vertical = self.vertical_shift_factors is not None
        if apply_vertical:
            master_curve.add_vtransform(Multiply())

        if self.shift_factors is None:
            if entropic:
                # Fit the horizontal shifts to the entropy-corrected data (reference:
                # first state), then restore the measured data and its GP fits.
                master_curve.ydata = [
                    y + np.log(kelvin[0] / t) for y, t in zip(y_data, kelvin, strict=True)
                ]
            master_curve.superpose()
            if entropic:
                master_curve.ydata = y_data
                master_curve._fit_gps(overwrite=True)
            master_curve.shift_mode = "independent"
            master_curve.shift_source = self.y
            _shift_diagnostics(
                master_curve, self.shift_bounds, self.min_overlap, self.y, self.state
            )
        else:
            self._apply_fixed_shifts(master_curve, states)
        if entropic and not apply_vertical:
            _set_entropic_shifts(master_curve, kelvin)
        _store_step_uncertainties(master_curve)

        if self.ref_state_idx is not None:
            master_curve.change_ref(master_curve.states[self.ref_state_idx])

        conditions = _shared_items([m.conditions for m in measurements_to_use])
        conditions.pop(self.state, None)
        details = _shared_items([m.details for m in measurements_to_use])
        return MasterCurveMeasurement(
            master_curve, self.state, self.x, self.y, units, conditions, details
        )

    def _apply_fixed_shifts(self, master_curve, states):
        """Set user-supplied shift factors on *master_curve* without fitting."""
        zeros = [0.0] * len(states)

        def aligned(values, name, default):
            return default if values is None else _align_shifts(values, states, name)

        master_curve.hparams = [aligned(self.shift_factors, "shift_factors", None)]
        master_curve.huncertainties = [
            aligned(self.shift_uncertainties, "shift_uncertainties", list(zeros))
        ]
        if master_curve.vtransforms:
            master_curve.vparams = [
                aligned(self.vertical_shift_factors, "vertical_shift_factors", None)
            ]
            master_curve.vuncertainties = [
                aligned(
                    self.vertical_shift_uncertainties, "vertical_shift_uncertainties", list(zeros)
                )
            ]
        master_curve._shift_data()
        master_curve.shift_mode = "shared"
        master_curve.shift_source = self.shift_source or "user"


class CompositeMasterCurve(MeasurementSetTransform):
    r"""Build one master curve per y-quantity.

    By default all quantities share one set of shift factors, fitted on
    ``shift_source`` (the complex modulus): under time-temperature (or
    time-cure) superposition G', G'' and tan(delta) at a given state share
    the same shift factor. Pass ``shift_source=None`` to fit each quantity
    independently instead.

    Returns a :class:`MasterCurveSet` (a piblin measurement set) holding one
    :class:`MasterCurveMeasurement` per quantity, usable by downstream steps
    such as ``FitModel`` through :attr:`MasterCurveSet.available_quantities`
    and :meth:`MasterCurveSet.get_mastercurve`.

    Parameters
    ----------
    n_curves : int, default 2
        Number of quantities; must equal ``len(y_quantities)``.
    y_quantities : list of str
        Ordinate arrays to superpose (e.g. ``["storage modulus", "loss modulus"]``).
    quantities : list of str, optional
        Alias for ``y_quantities``, used when that is None.
    x, state, state_mode, vertical_shift, reverse_data, measurements, sort_states
        See :class:`AutomatedMasterCurve`.
    ref_temp_idx : int, optional
        Index into the sorted states of the reference state; if given, each
        master curve is re-referenced to it.
    shift_source : str or None, default "complex modulus"
        Quantity whose fitted shift factors are applied to every quantity in
        ``y_quantities``. It need not be one of ``y_quantities``; if it is
        ``"complex modulus"`` and missing from the data, it is computed from
        the storage and loss moduli (with a warning). With
        ``vertical_shift=True`` the source's vertical shift factors are also
        shared, except for dimensionless quantities (``"tan(delta)"``,
        ``"phase angle"``, ``"loss factor"``), which are not shifted
        vertically. With ``vertical_shift="entropic"`` every quantity except
        the dimensionless ones gets :math:`b_T = T_\mathrm{ref}/T`; shifting
        on ``"tan(delta)"`` then gives horizontal shift factors that are
        independent of any vertical shift. If None, each quantity is
        superposed independently, so each gets its own shift factors.
    shift_bounds, min_overlap
        See :class:`AutomatedMasterCurve`; apply to every fitted master
        curve (the ``shift_source`` curve, or each quantity if
        ``shift_source`` is None).

    Notes
    -----
    ``details["shift_mode"]`` (``"shared"`` or ``"independent"``) and
    ``details["shift_source"]`` of each master curve record which shift
    factors were used.

    References
    ----------
    .. [1] Lennon, K. R., McKinley, G. H. and Swan, J. W. "A data-driven
       method for automated data superposition with applications in soft
       matter science", Data-Centric Engineering 4, e13 (2023).
       https://doi.org/10.1017/dce.2023.3
    """

    def __init__(
        self,
        n_curves=2,
        y_quantities=None,
        quantities=None,
        x="angular frequency",
        state="temperature",
        state_mode="average",
        vertical_shift=False,
        reverse_data=False,
        measurements=None,
        sort_states=True,
        ref_temp_idx=None,
        shift_source="complex modulus",
        shift_bounds=(1e-2, 1),
        min_overlap=0.1,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        if y_quantities is None:
            y_quantities = quantities

        if y_quantities is None or len(y_quantities) != n_curves:
            raise ValueError("y_quantities must be a list of length n_curves")
        _check_vertical_shift(vertical_shift)

        self.n_curves = n_curves
        self.y_quantities = y_quantities
        self.x = x
        self.state = state
        self.state_mode = state_mode
        self.vertical_shift = vertical_shift
        self.reverse_data = reverse_data
        self.measurements = measurements
        self.sort_states = sort_states
        self.ref_temp_idx = ref_temp_idx
        self.shift_source = shift_source
        self.shift_bounds = shift_bounds
        self.min_overlap = min_overlap

    def _curve(self, target, y, **settings):
        return AutomatedMasterCurve(
            state=self.state,
            state_mode=self.state_mode,
            x=self.x,
            y=y,
            vertical_shift=(
                False
                if self.vertical_shift == "entropic" and y in _DIMENSIONLESS
                else self.vertical_shift
            ),
            reverse_data=self.reverse_data,
            measurements=self.measurements,
            sort_states=self.sort_states,
            shift_bounds=self.shift_bounds,
            min_overlap=self.min_overlap,
            **settings,
        ).apply_to(target, make_copy=False)

    def _apply(self, target, **kwargs):
        if self.shift_source is None:
            curves = [
                self._curve(target, yq, ref_state_idx=self.ref_temp_idx) for yq in self.y_quantities
            ]
            return MasterCurveSet(curves, quantities=self.y_quantities)

        source = self._curve(target, self.shift_source, ref_state_idx=self.ref_temp_idx)
        mc = source.master_curve
        mc.shift_mode = "shared"
        source._refresh()
        curves = []
        for yq in self.y_quantities:
            if str(yq).strip().lower() == str(self.shift_source).strip().lower():
                curves.append(source)
                continue
            # Entropic factors follow from the states, so each curve sets its own.
            vertical = (
                bool(mc.vparams) and yq not in _DIMENSIONLESS and self.vertical_shift != "entropic"
            )
            curve = self._curve(
                target,
                yq,
                shift_factors=list(mc.hparams[0]),
                shift_uncertainties=list(mc.huncertainties[0]),
                vertical_shift_factors=list(mc.vparams[0]) if vertical else None,
                vertical_shift_uncertainties=(list(mc.vuncertainties[0]) if vertical else None),
                shift_source=self.shift_source,
            )
            # The fit checks and neighbour-step uncertainties of the source also hold
            # for the shared curves.
            for key in _DIAGNOSTICS + ("hstep_uncertainties",):
                setattr(curve.master_curve, key, getattr(mc, key))
            if vertical:
                curve.master_curve.vstep_uncertainties = mc.vstep_uncertainties
            curve._refresh()
            curves.append(curve)
        return MasterCurveSet(curves, quantities=self.y_quantities)
