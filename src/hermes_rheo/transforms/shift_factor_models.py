"""Temperature models for time-temperature-superposition shift factors.

Fits the horizontal shift factors :math:`a_T` of a master curve built by
:class:`~hermes_rheo.transforms.automated_mastercurve.AutomatedMasterCurve`
(``master_curve.hparams[0]`` at ``master_curve.states``) with

* the Williams-Landel-Ferry (WLF) equation [WLF1955]_, and
* the Arrhenius equation.

:class:`ShiftFactorModel` is a pipeline-style wrapper around
:class:`WLFModel` or :class:`ArrheniusModel`, analogous to
:class:`~hermes_rheo.transforms.fit_model.FitModel`.
"""

import numpy as np
from scipy.optimize import curve_fit, minimize

_R = 8.314462618  # J mol^-1 K^-1
_LN10 = np.log(10.0)
_CELSIUS_TO_KELVIN = 273.15


def _finite_pairs(temperatures, log_shift_factors):
    """Return both arrays as float with non-finite pairs removed."""
    temperatures = np.asarray(temperatures, dtype=float)
    log_shift_factors = np.asarray(log_shift_factors, dtype=float)
    mask = np.isfinite(temperatures) & np.isfinite(log_shift_factors)
    return temperatures[mask], log_shift_factors[mask]


def _neighbour_steps(temperatures, log_shift_factors, step_uncertainties):
    """Return ``(T_prev, T, dlog10_aT, sigma)`` for each finite neighbour step.

    *step_uncertainties* are the standard deviations of
    ``log10(a_T[i]) - log10(a_T[i - 1])`` (the first entry is ignored).
    Steps with zero uncertainty get the smallest positive one.
    """
    temperatures = np.asarray(temperatures, dtype=float)
    log_shift_factors = np.asarray(log_shift_factors, dtype=float)
    sigma = np.asarray(step_uncertainties, dtype=float)
    if sigma.shape != temperatures.shape:
        raise ValueError("step_uncertainties needs one entry per temperature.")
    sigma = sigma[1:]
    finite = np.isfinite(temperatures) & np.isfinite(log_shift_factors)
    keep = finite[1:] & finite[:-1] & np.isfinite(sigma)
    positive = sigma[keep & (sigma > 0)]
    if positive.size == 0:
        raise ValueError(
            "A weighted fit needs positive shift uncertainties; fit unweighted instead."
        )
    sigma = np.where(sigma > 0, sigma, positive.min())
    return (
        temperatures[:-1][keep],
        temperatures[1:][keep],
        np.diff(log_shift_factors)[keep],
        sigma[keep],
    )


class WLFModel:
    r"""WLF equation for the temperature dependence of shift factors.

    .. math::

        \log_{10} a_T = -\frac{C_1 (T - T_\mathrm{ref})}
                              {C_2 + (T - T_\mathrm{ref})}

    :math:`C_1` is dimensionless; :math:`C_2` has the unit of the input
    temperatures (conventionally degC). Both are constrained positive.

    Parameters
    ----------
    reference_temperature : float, optional
        Reference temperature where :math:`a_T = 1`. If None (default), the
        temperature whose shift factor is closest to unity is used.

    References
    ----------
    .. [WLF1955] Williams, M. L., Landel, R. F. and Ferry, J. D., "The
       temperature dependence of relaxation mechanisms in amorphous polymers
       and other glass-forming liquids", J. Am. Chem. Soc. 77(14),
       3701-3707 (1955). https://doi.org/10.1021/ja01619a008
    """

    model = "WLF"

    def __init__(self, reference_temperature=None):
        self.reference_temperature = reference_temperature
        self.C1 = None
        self.C2 = None
        self.parameters = None
        self._temperatures = None
        self._log_shift_factors = None
        self._log_shift_pred = None
        self.rss = None

    @staticmethod
    def _equation(temperature, c1, c2, reference_temperature):
        delta = temperature - reference_temperature
        return -c1 * delta / (c2 + delta)

    def fit(
        self, temperatures, log_shift_factors, reference_temperature=None, step_uncertainties=None
    ):
        """Fit the WLF constants to shift-factor data.

        Parameters
        ----------
        temperatures : array_like
            Temperatures of each state (conventionally in Celsius).
        log_shift_factors : array_like
            Base-10 logarithm of the horizontal shift factors, ``log10(a_T)``.
        reference_temperature : float, optional
            Overrides the value supplied at construction.
        step_uncertainties : array_like, optional
            Standard deviations of ``log10(a_T)`` differences between
            consecutive states (first entry ignored). If given, the model is
            fitted to these differences, each weighted by ``1/sigma``.

        Returns
        -------
        WLFModel
            ``self``, with fitted attributes populated.
        """
        if step_uncertainties is not None:
            steps = _neighbour_steps(temperatures, log_shift_factors, step_uncertainties)
        temperatures, log_shift_factors = _finite_pairs(temperatures, log_shift_factors)

        if reference_temperature is not None:
            self.reference_temperature = reference_temperature
        if self.reference_temperature is None:
            self.reference_temperature = float(temperatures[np.argmin(np.abs(log_shift_factors))])

        t_ref = self.reference_temperature

        # WLF is ill-conditioned (C1 and C2 trade off); a single start can
        # stall at the flat C1 = 0 solution on near-Arrhenius data, so take
        # the best of several starts.
        def _sse(params):
            c1, c2 = params
            if step_uncertainties is not None:
                t_prev, t_next, d_log, sigma = steps
                d_model = self._equation(t_next, c1, c2, t_ref) - self._equation(
                    t_prev, c1, c2, t_ref
                )
                return float(np.sum(((d_log - d_model) / sigma) ** 2))
            return float(
                np.sum((log_shift_factors - self._equation(temperatures, c1, c2, t_ref)) ** 2)
            )

        guesses = [
            [17.44, 51.6],  # universal WLF constants
            [10.0, 98.0],
            [5.0, 100.0],
            [50.0, 200.0],
            [1.0, 50.0],
        ]
        best = None
        for guess in guesses:
            res = minimize(
                _sse,
                guess,
                bounds=[(0.0, None), (1e-6, None)],
                method="SLSQP",
            )
            if best is None or res.fun < best.fun:
                best = res

        self.C1, self.C2 = float(best.x[0]), float(best.x[1])
        self.parameters = {"C1": self.C1, "C2": self.C2, "reference_temperature": t_ref}
        self._temperatures = temperatures
        self._log_shift_factors = log_shift_factors
        self._log_shift_pred = self._equation(temperatures, self.C1, self.C2, t_ref)
        self.rss = float(np.sum((log_shift_factors - self._log_shift_pred) ** 2))
        return self

    def predict(self, temperatures):
        """Return ``log10(a_T)`` predicted by the fitted WLF equation."""
        temperatures = np.asarray(temperatures, dtype=float)
        return self._equation(temperatures, self.C1, self.C2, self.reference_temperature)

    def print_parameters(self):
        """Print the fitted WLF constants."""
        print(
            f"WLF: C1 = {self.C1:.4g}, C2 = {self.C2:.4g}, Tref = {self.reference_temperature:.4g}"
        )


class ArrheniusModel:
    r"""Arrhenius equation for the temperature dependence of shift factors.

    .. math::

        \ln a_T = \frac{E_a}{R}
                  \left(\frac{1}{T} - \frac{1}{T_\mathrm{ref}}\right)

    with :math:`T` in kelvin, gas constant :math:`R` and activation energy
    :math:`E_a` in J/mol. The fit is performed on :math:`\log_{10} a_T`,
    like the WLF model.

    Parameters
    ----------
    reference_temperature : float, optional
        Reference temperature, in the unit of the input data. If None
        (default), the temperature whose shift factor is closest to unity
        is used.
    temperature_unit : {"C", "K"}, default "C"
        Unit of the input temperatures; Celsius is converted to kelvin.

    References
    ----------
    .. [Arrhenius1889] Arrhenius, S., "Über die Reaktionsgeschwindigkeit bei
       der Inversion von Rohrzucker durch Säuren", Z. Phys. Chem. 4,
       226-248 (1889).
    """

    model = "Arrhenius"

    def __init__(self, reference_temperature=None, temperature_unit="C"):
        if temperature_unit not in ("C", "K"):
            raise ValueError("temperature_unit must be 'C' or 'K'")
        self.reference_temperature = reference_temperature
        self.temperature_unit = temperature_unit
        self.activation_energy = None
        self.parameters = None
        self._temperatures = None
        self._log_shift_factors = None
        self._log_shift_pred = None
        self.rss = None

    def _to_kelvin(self, temperatures):
        if self.temperature_unit == "C":
            return temperatures + _CELSIUS_TO_KELVIN
        return temperatures

    def fit(
        self, temperatures, log_shift_factors, reference_temperature=None, step_uncertainties=None
    ):
        """Fit the activation energy to shift-factor data.

        Parameters
        ----------
        temperatures : array_like
            Temperatures of each state, in the unit given by
            ``temperature_unit``.
        log_shift_factors : array_like
            Base-10 logarithm of the horizontal shift factors, ``log10(a_T)``.
        reference_temperature : float, optional
            Overrides the value supplied at construction.
        step_uncertainties : array_like, optional
            Standard deviations of ``log10(a_T)`` differences between
            consecutive states (first entry ignored). If given, the model is
            fitted to these differences, each weighted by ``1/sigma``.

        Returns
        -------
        ArrheniusModel
            ``self``, with fitted attributes populated.
        """
        if step_uncertainties is not None:
            steps = _neighbour_steps(temperatures, log_shift_factors, step_uncertainties)
        temperatures, log_shift_factors = _finite_pairs(temperatures, log_shift_factors)

        if reference_temperature is not None:
            self.reference_temperature = reference_temperature
        if self.reference_temperature is None:
            self.reference_temperature = float(temperatures[np.argmin(np.abs(log_shift_factors))])

        t_kelvin = self._to_kelvin(temperatures)
        t_ref_kelvin = self._to_kelvin(np.asarray(self.reference_temperature, dtype=float))
        x = 1.0 / t_kelvin - 1.0 / t_ref_kelvin

        def _model(_x, ea):
            return (ea / (_R * _LN10)) * _x

        if step_uncertainties is None:
            popt, _ = curve_fit(_model, x, log_shift_factors, p0=[1.0e5], maxfev=100000)
        else:
            t_prev, t_next, d_log, sigma = steps
            dx = 1.0 / self._to_kelvin(t_next) - 1.0 / self._to_kelvin(t_prev)
            popt, _ = curve_fit(_model, dx, d_log, p0=[1.0e5], sigma=sigma, maxfev=100000)
        self.activation_energy = float(popt[0])
        self.parameters = {
            "activation_energy": self.activation_energy,
            "reference_temperature": self.reference_temperature,
        }
        self._temperatures = temperatures
        self._log_shift_factors = log_shift_factors
        self._log_shift_pred = _model(x, self.activation_energy)
        self.rss = float(np.sum((log_shift_factors - self._log_shift_pred) ** 2))
        return self

    def predict(self, temperatures):
        """Return ``log10(a_T)`` predicted by the fitted Arrhenius equation."""
        temperatures = np.asarray(temperatures, dtype=float)
        t_kelvin = self._to_kelvin(temperatures)
        t_ref_kelvin = self._to_kelvin(np.asarray(self.reference_temperature, dtype=float))
        x = 1.0 / t_kelvin - 1.0 / t_ref_kelvin
        return (self.activation_energy / (_R * _LN10)) * x

    def print_parameters(self):
        """Print the fitted activation energy."""
        print(
            f"Arrhenius: Ea = {self.activation_energy:.4g} J/mol "
            f"({self.activation_energy / 1000.0:.4g} kJ/mol), "
            f"Tref = {self.reference_temperature:.4g}"
        )


_MODELS = {"WLF": WLFModel, "Arrhenius": ArrheniusModel}


class ShiftFactorModel:
    r"""Fit a WLF or Arrhenius model to master-curve shift factors.

    Reads :math:`a_T` (``master_curve.hparams[0]``) and the states
    (``master_curve.states``) from a master curve, or a
    ``(temperatures, shift_factors)`` pair, and fits :math:`\log_{10} a_T`.

    By default all shift factors count equally. With ``weighted=True`` the
    model is fitted to the shifts between neighbouring states,
    :math:`\Delta \log_{10} a_T`, each weighted by :math:`1/\sigma` from
    the master curve's neighbour-step uncertainties
    (``details["horizontal_step_uncertainties"]``). The steps are
    independent, so this accounts for the uncertainties accumulating away
    from the reference state, and poorly constrained steps (e.g. curves that
    barely overlap) count less. Only relative uncertainties matter: scaling
    all of them by one factor gives the same fit.

    Parameters
    ----------
    model : {"WLF", "Arrhenius"}, default "WLF"
        Temperature model.
    reference_temperature : float, optional
        Reference temperature where :math:`a_T = 1`. If None, the state
        closest to :math:`a_T = 1` is used.
    temperature_unit : {"C", "K"}, default "C"
        Unit of the state temperatures (used by the Arrhenius model).
    weighted : bool, default False
        Weight the fit by the shift-factor uncertainties (see above). Needs a
        master curve from
        :class:`~hermes_rheo.transforms.automated_mastercurve.AutomatedMasterCurve`
        or :class:`~hermes_rheo.transforms.automated_mastercurve.CompositeMasterCurve`.

    Examples
    --------
    >>> from hermes_rheo.transforms.automated_mastercurve import AutomatedMasterCurve
    >>> from hermes_rheo.transforms.shift_factor_models import ShiftFactorModel
    >>> mc = AutomatedMasterCurve(y='storage modulus').apply_to(experiment)  # doctest: +SKIP
    >>> wlf = ShiftFactorModel(model='WLF')(mc)  # doctest: +SKIP
    >>> wlf.print_parameters()  # doctest: +SKIP
    """

    def __init__(
        self, model="WLF", reference_temperature=None, temperature_unit="C", weighted=False
    ):
        if model not in _MODELS:
            raise ValueError(f"model must be one of {sorted(_MODELS)}")
        self.model = model
        self.reference_temperature = reference_temperature
        self.temperature_unit = temperature_unit
        self.weighted = weighted
        self.fitted_model = None
        self.parameters = None
        self.temperatures = None
        self.log_shift_factors = None

    @staticmethod
    def _extract(target):
        """Return ``(temperatures, log10(a_T))`` from a master curve or arrays."""
        if hasattr(target, "hparams") and hasattr(target, "states"):
            states = np.asarray(target.states, dtype=float)
            shift_factors = np.asarray(target.hparams[0], dtype=float)
        else:
            states, shift_factors = target
            states = np.asarray(states, dtype=float)
            shift_factors = np.asarray(shift_factors, dtype=float)
        with np.errstate(divide="ignore"):
            log_shift = np.log10(shift_factors)
        return states, log_shift

    @staticmethod
    def _step_uncertainties(target):
        """Return the neighbour-step standard deviations of ``log10(a_T)`` of a master curve."""
        master_curve = getattr(target, "master_curve", target)
        steps = getattr(master_curve, "hstep_uncertainties", None)
        if steps is None:
            raise ValueError(
                "weighted=True needs a master curve from AutomatedMasterCurve or "
                "CompositeMasterCurve, which stores the shift-factor uncertainties."
            )
        return np.asarray(steps, dtype=float) / _LN10

    def __call__(self, target):
        temperatures, log_shift_factors = self._extract(target)
        step_uncertainties = self._step_uncertainties(target) if self.weighted else None

        model_cls = _MODELS[self.model]
        if self.model == "Arrhenius":
            model = model_cls(
                reference_temperature=self.reference_temperature,
                temperature_unit=self.temperature_unit,
            )
        else:
            model = model_cls(reference_temperature=self.reference_temperature)
        model.fit(temperatures, log_shift_factors, step_uncertainties=step_uncertainties)
        temperatures, log_shift_factors = _finite_pairs(temperatures, log_shift_factors)

        self.fitted_model = model
        self.parameters = model.parameters
        self.reference_temperature = model.reference_temperature
        self.temperatures = temperatures
        self.log_shift_factors = log_shift_factors
        return self

    def apply_to(self, target, make_copy=False, **kwargs):
        """Fit the model to *target*; ``make_copy`` is ignored (API symmetry with FitModel)."""
        return self.__call__(target)

    def predict(self, temperatures):
        """Return ``log10(a_T)`` predicted by the fitted model."""
        if self.fitted_model is None:
            raise RuntimeError("ShiftFactorModel has not been fitted yet.")
        return self.fitted_model.predict(temperatures)

    def plot(self, *args, **kwargs):
        """Plot ``log10(a_T)`` versus temperature with the fitted curve.

        Delegates to :func:`hermes_rheo.visualization.fit.plot_shift_factors`
        and returns ``(figure, axes)``. Pass ``show=False`` to skip
        ``plt.show``.
        """
        from hermes_rheo.visualization.fit import plot_shift_factors

        show = kwargs.pop("show", True)
        fig, ax = plot_shift_factors(self, show=False, **kwargs)
        if show:
            import matplotlib.pyplot as plt

            plt.show()
        return fig, ax

    def print_parameters(self):
        """Print the fitted model parameters."""
        if self.fitted_model is None:
            raise RuntimeError("ShiftFactorModel has not been fitted yet.")
        self.fitted_model.print_parameters()
