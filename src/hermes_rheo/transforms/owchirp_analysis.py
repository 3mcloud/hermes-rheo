"""Optimally windowed chirp (OWCh) analysis of transient rheological data.

An OWCh is a strain or stress signal whose frequency sweeps exponentially
between two bounds under a tapered window, so the linear viscoelastic
spectrum is obtained from a single short measurement [Geri2018]_.

:class:`OWChirpAnalysis` is a piblin
:class:`~piblin.transform.abc.measurement_transform.MeasurementTransform`
for measurements containing either:

* an Arbitrary Wave step (chirp programmed in the TRIOS arbitrary-wave
  generator; TA Instruments ARES-G2/G3, DHR and HR series), or
* a Frequency Chirp step (built-in TRIOS OWCh; ARES-G3 and HR series, enabled
  by an instrument-specific activation key purchased from TA Instruments).

The same instrument correction is applied to both step types.

Strain-controlled instruments (separate motor and transducer, e.g. ARES-G2/G3)
are analysed from the stress and strain transforms and corrected for the
instrument compliance; the torque is measured on the stationary transducer
side, so no inertia correction is applied. Stress-controlled instruments (combined
motor-transducer, e.g. TA HR/DHR) are analysed from the strain-rate transform
and corrected for instrument inertia and bearing friction
[HudsonKershaw2024]_, then for the instrument compliance [Hossain2025]_.
A stress-to-strain time delay can be removed before the inertia correction
[Angerman2026]_.

References
----------
.. [Geri2018] Geri, M., Keshavarz, B., Divoux, T., Clasen, C., Curtis, D. J.
   and McKinley, G. H., *Time-Resolved Mechanical Spectroscopy of Soft
   Materials via Optimally Windowed Chirps*, Phys. Rev. X 8, 041042 (2018).
   DOI: `10.1103/PhysRevX.8.041042
   <https://doi.org/10.1103/PhysRevX.8.041042>`_.
.. [Perego2025] Perego, A., Vadillo, D. C., Mills, M. J. L., Das, M. and
   McKinley, G. H., *Evaluation of Optimally Windowed Chirp Signals in
   Industrial Rheological Measurements: Method Development and Data
   Processing*, Rheologica Acta **64**, 391--406 (2025).
   DOI: `10.1007/s00397-025-01511-0
   <https://doi.org/10.1007/s00397-025-01511-0>`_.
.. [HudsonKershaw2024] Hudson-Kershaw, R. E., Das, M., McKinley, G. H. and
   Curtis, D. J., *σOWCh: Optimally Windowed Chirp rheometry using combined
   motor transducer/single head rheometers*, J. Non-Newton. Fluid Mech.
   **333**, 105307 (2024). DOI: `10.1016/j.jnnfm.2024.105307
   <https://doi.org/10.1016/j.jnnfm.2024.105307>`_.
.. [Hossain2025] Hossain, M. T., Macosko, C. W., McKinley, G. H. and
   Ewoldt, R. H., *Instrument stiffness artifacts: avoiding bad data with
   operational limit lines of G_max and E_max*, Rheologica Acta **64**,
   67--79 (2025). DOI: `10.1007/s00397-024-01481-9
   <https://doi.org/10.1007/s00397-024-01481-9>`_.
.. [Angerman2026] Angerman, P., Faulhammer, L., Bauer, L., Haeberle, J. and
   Curtis, D. J., *Instrument phase errors and inertial leakage in optimally
   windowed chirp (OWCh) rheometry*, Rheologica Acta **65**, 735--744
   (2026). DOI: `10.1007/s00397-026-01580-9
   <https://doi.org/10.1007/s00397-026-01580-9>`_.

"""

from __future__ import annotations

import copy
import logging
import math
import re
import warnings
from typing import Any

import numpy as np
import piblin.data.datasets.abc.split_datasets.one_dimensional_composite_dataset as one_d_composite_dataset
from piblin.transform.abc.measurement_transform import MeasurementTransform
from scipy.fftpack import fft, fftshift
from scipy.optimize import least_squares

_logger = logging.getLogger(__name__)


_UNIT_PREFIXES: dict[str, float] = {
    "m": 1e-3,
    "µ": 1e-6,
    "u": 1e-6,  # ASCII substitute for µ
    "n": 1e-9,
    "k": 1e3,
    "M": 1e6,
}


#: Accepted values of ``OWChirpAnalysis(control_mode=...)``.
_CONTROL_MODES = ("auto", "stress", "strain")

#: Newton-metres per gram-force centimetre (older TRIOS stress constants are in Pa/g.cm).
_NM_PER_GCM = 9.80665e-5

#: Hossain et al. (2025): measured moduli above this fraction of G_max must be
#: corrected for the instrument compliance.
_G_MAX_FRACTION = 0.1

#: Hudson-Kershaw et al. (2024): above this raw phase angle (degrees) a
#: stress-controlled measurement is inertia dominated.
_RAW_PHASE_LIMIT_DEG = 175.0

#: Arbitrary-wave look-up-table length of TA HR/DHR rheometers and the minimum
#: oversampling ratio R = pi*N / (omega_2 * duration) recommended for it
#: (Hudson-Kershaw et al. 2024).
_DHR_LOOKUP_TABLE_SIZE = 1024
_MIN_OVERSAMPLING_RATIO = 4.0

#: Largest |strain rate| at the end of the record, relative to its maximum,
#: below which the sample is taken as at rest after the chirp.
_END_STRAIN_RATE_LIMIT = 0.01


def _canonicalise_method(method_line: str) -> str:
    """Return the canonical, lower-cased form of a TRIOS step-name line.

    Parameters
    ----------
    method_line : str
        Raw value from ``measurement.conditions["method"]``.

    Returns
    -------
    str
        Lower-cased method name with ``"Step name\\t"`` prefix, ``" Repeat"``
        tag, and trailing ``- N`` counter removed.

    Examples
    --------
    >>> _canonicalise_method("Step name\\tArbitrary Wave - 3")
    'arbitrary wave'
    >>> _canonicalise_method("Frequency Chirp Repeat - 1")
    'frequency chirp'
    """
    s = str(method_line).strip()
    if s.lower().startswith("step name"):
        parts = s.split("\t", 1)
        if len(parts) == 2:
            s = parts[1]
    s = s.replace(" Repeat", "")
    s = re.sub(r"\s*-\s*\d+\s*$", "", s)
    return s.strip().lower()


class OWChirpAnalysis(MeasurementTransform):
    """Compute time-resolved moduli from an OWCh (Arbitrary Wave / Frequency Chirp) step.

    Applies to a :class:`~piblin.data.data_collections.measurement.Measurement`
    whose ``conditions["method"]`` contains ``"Arbitrary Wave"`` or
    ``"Frequency Chirp"`` (Geri *et al.* [Geri2018]_; Perego *et al.*
    [Perego2025]_). The raw time-domain strain and stress are processed as
    follows:

    1. Optionally trimmed to a region of the signal (``owchirp_waiting_time``).
    2. Baseline-corrected with the filter chosen by ``filter_criterion``.
    3. Zero-padded and Fourier-transformed to give the complex modulus:

       * strain control:
         :math:`G^{*}(\\omega) = \\tilde{\\sigma}(\\omega) / \\tilde{\\gamma}(\\omega)`
         (:meth:`moduli_owchirp_strain_controlled`);
       * stress control:
         :math:`G^{*}(\\omega) = i\\omega\\,\\tilde{\\sigma}(\\omega) / \\tilde{\\dot\\gamma}(\\omega)`
         ([HudsonKershaw2024]_).

       Unless ``instrument_correction=False``, the moduli are then corrected
       with :meth:`correct_instrument_effects`: for instrument compliance
       under strain control ([Hossain2025]_), and for inertia, bearing
       friction ([HudsonKershaw2024]_) and instrument compliance under stress
       control.
    4. Split into :math:`G'`, :math:`G''`, :math:`|G^{*}|`, ``tan(delta)``
       and :math:`|\\eta^{*}| = |G^{*}| / \\omega`.

    The uncorrected modulus is kept in the ``raw storage modulus``,
    ``raw loss modulus`` and ``raw phase angle`` (degrees, 0--360) columns;
    none of the corrections, including the phase delay, is applied to them.
    For stress control, a raw phase angle above 175° means the measurement is
    inertia dominated and the corrected moduli are unreliable; this is logged
    as a warning [HudsonKershaw2024]_.

    The result replaces ``datasets`` with two datasets: a frequency-domain
    :class:`~piblin.data.datasets.abc.split_datasets.one_dimensional_composite_dataset.OneDimensionalCompositeDataset`
    at index 0, and the raw data combined with the baseline-corrected time
    series at index 1. The chirp parameters and the filters used are added
    to the measurement details.

    Parameters
    ----------
    owchirp_waiting_time : {"before_signal", "after_signal", "all_signal", \
                           "inside_signal", "before_and_after"}, default \
                          "before_signal"
        Region of the signal used for the FFT. ``"before_signal"`` drops the
        pre-chirp waiting window; ``"inside_signal"`` keeps only the chirp;
        ``"all_signal"`` keeps everything. Arbitrary Wave steps support only
        ``"before_signal"``, ``"after_signal"`` and ``"all_signal"``.
    cutoff_points : float, default 0
        Discard samples with ``step time`` below this value (s), e.g. to
        remove instrument transients.
    filter_criterion : {"symmetry", "endpoints"}, default "endpoints"
        Criterion used by :meth:`select_best_filter_method` to choose among
        the ``tw``, ``chirp``, ``all`` and ``none`` baseline filters.
    control_mode : {"auto", "stress", "strain"}, default "auto"
        Analysis used for both Arbitrary Wave and Frequency Chirp steps.
        ``"auto"`` picks the stress-controlled analysis when the instrument
        serial number starts with one of ``_STRESS_CONTROLLED_SERIALS``
        (TA HR/DHR) and the strain-controlled analysis otherwise;
        ``"stress"`` and ``"strain"`` force it.
    instrument_correction : bool, default True
        Correct the moduli with :meth:`correct_instrument_effects`: compliance only under
        strain control; inertia, bearing friction and compliance under stress
        control.
    phase_delay_ms : float, default 0.0
        Optional time delay :math:`\\varepsilon` (ms) between the recorded
        stress and strain of stress-controlled (HR/DHR) steps, removed before
        the inertia correction [Angerman2026]_. It depends on the instrument
        and the chirp protocol, not on the sample: calibrate it once with
        :meth:`calibrate_phase_delay` against a discrete frequency sweep and
        reuse the value. The default 0 applies no delay correction. Applied
        only to stress-controlled steps with ``instrument_correction=True``.

    Notes
    -----
    The correction uses the instrument compliance, geometry and instrument
    inertia, bearing friction and stress constant from the TRIOS header, with
    the exception of the strain constant, which is recorded with the step (the ``strain constant``
    column, computed by TRIOS from the actual gap, which can differ from the
    nominal gap in the header). The compliance is ``Compliance`` (HR/DHR) or
    ``Upper`` + ``Lower Compliance`` (ARES-G2/G3); inertia, friction or
    compliance values absent from the header are taken as zero. ARES headers
    have no bearing friction (their ``Friction Enabled`` setting is stored as
    ``details["geometry_friction_enabled"]``) and none is needed under strain
    control. Without a usable stress or strain constant the moduli are not
    corrected.

    The compliance caps the compliance-free measurable modulus at
    :math:`G_{max} = K_{stress}/(c\\,K_{strain})` [Hossain2025]_. Measured
    moduli above :math:`0.1\\,G_{max}` must be corrected to include the
    instrument and geometry compliance contribution and are logged as a
    warning.

    Under strain control the geometry inertia is not corrected. On ARES-G2
    and ARES-G3 test data the compliance-corrected chirp moduli agree with a
    TRIOS discrete frequency sweep of the same sample within about 3 %, while
    adding the geometry term :math:`I\\omega^{2}` overestimates :math:`G'` at
    high frequency.

    The analysis used is stored in ``details["control_mode"]``,
    ``details["instrument_correction"]``, ``details["correction_constants"]`` (SI),
    ``details["correction_constants_missing"]`` (header constants taken as
    zero), ``details["instrument_compliance"]`` (:math:`1/G_{max}`, 1/Pa),
    ``details["G_max"]`` (Pa), ``details["phase_delay_ms"]`` (applied delay),
    ``details["inertia_coefficient"]`` (:math:`I K_{stress}/K_{strain}`, Pa s²),
    ``details["strain_constant"]``,
    ``details["strain_constant_source"]`` and ``details["recorded_gap"]``.
    Stress-controlled Arbitrary Wave steps also record the protocol checks of
    [HudsonKershaw2024]_:
    ``details["post_chirp_rest"]`` (s), ``details["end_strain_rate_ratio"]``
    (a warning is logged above 1 %) and ``details["oversampling_ratio"]``
    (logged below 4).

    Examples
    --------
    >>> from hermes_rheo.file_readers.trios_rheo_txt import TriosRheoReader
    >>> from hermes_rheo.transforms.owchirp_analysis import OWChirpAnalysis
    >>> mset = TriosRheoReader().data_from_filepath(
    ...     "owchirp_experiment.txt", create_composite_datasets=True
    ... )  # doctest: +SKIP
    >>> processed = OWChirpAnalysis()(mset)  # doctest: +SKIP
    >>> fspace = processed.measurements[0].datasets[0]  # doctest: +SKIP
    >>> fspace.independent_variable_name, fspace.dependent_variable_name  # doctest: +SKIP
    ('angular frequency', 'storage modulus')
    """

    def __init__(
        self,
        owchirp_waiting_time: str = "before_signal",
        cutoff_points: float = 0,
        filter_criterion: str = "endpoints",
        control_mode: str = "auto",
        instrument_correction: bool = True,
        phase_delay_ms: float = 0.0,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if control_mode not in _CONTROL_MODES:
            raise ValueError(f"control_mode must be one of {_CONTROL_MODES}, got {control_mode!r}.")
        self.owchirp_waiting_time = owchirp_waiting_time
        self.cutoff_points = cutoff_points
        self.filter_criterion = filter_criterion
        self.control_mode = control_mode
        self.instrument_correction = instrument_correction
        self.phase_delay_ms = float(phase_delay_ms)

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------

    @staticmethod
    def parse_value_with_prefix(text: str | None) -> float:
        """Parse a numeric string with an SI unit prefix into SI base units.

        Handles strings such as ``"2.02 mrad/N.m"`` or ``"1.85 µN.m.s²"``.
        Only the number and the SI prefix of the first unit are used; the rest
        of the unit string is ignored.

        Parameters
        ----------
        text : str or None
            The raw string to parse.  ``None`` returns ``nan``.

        Returns
        -------
        float
            The value scaled by the prefix multiplier (unscaled if none).

        Examples
        --------
        >>> OWChirpAnalysis.parse_value_with_prefix('2.5 mrad')
        0.0025
        >>> OWChirpAnalysis.parse_value_with_prefix('1e3 N.m')
        1000.0
        """
        if text is None:
            return float("nan")

        s = str(text).strip()

        num_match = re.match(r"([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)", s)
        if not num_match:
            return float("nan")
        value = float(num_match.group(1))

        unit_part = s[num_match.end() :].strip().replace(" ", "")
        m = re.match(r"([mµunkM])([A-Za-z])", unit_part)
        multiplier = 1.0
        if m:
            prefix = m.group(1)
            if prefix in _UNIT_PREFIXES:
                multiplier = _UNIT_PREFIXES[prefix]

        return value * multiplier

    @staticmethod
    def prepare_owchirp_data(
        dataset: one_d_composite_dataset.OneDimensionalCompositeDataset,
        time: str,
        strain: str,
        stress: str,
        temperature: str,
        cutoff_points: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract time, strain, stress and temperature arrays from a raw dataset.

        Strain is converted from ``%`` to unitless and stress from ``MPa``
        to Pa when needed. Samples before the sample nearest ``cutoff_points``
        are discarded. The dataset's coordinates and units are modified
        in place.

        Parameters
        ----------
        dataset : OneDimensionalCompositeDataset
            The raw time-domain OWChirp dataset.
        time, strain, stress, temperature : str
            Names of the columns to pull.
        cutoff_points : float
            Time (in seconds) below which samples are discarded.

        Returns
        -------
        time_values, strain_values, stress_values, temperature_values : np.ndarray
            The four aligned arrays starting from the cutoff index.

        Raises
        ------
        ValueError
            If *cutoff_points* exceeds the maximum time value or an unknown
            stress unit is encountered.
        """
        dataset.switch_coordinates(independent_name=time, dependent_name=strain)
        time_values = dataset.x_values

        if cutoff_points > time_values.max():
            raise ValueError(
                f"Cutoff point {cutoff_points} is greater than the maximum "
                f"time value {time_values.max()}."
            )

        cutoff_index = (np.abs(time_values - cutoff_points)).argmin()

        if dataset.y_unit == "%":
            strain_values = copy.deepcopy(dataset.y_values[cutoff_index:]) * 0.01
            dataset.y_unit = "unitless"
        else:
            strain_values = copy.deepcopy(dataset.y_values[cutoff_index:])

        if strain_values is None:
            raise ValueError("Strain values not set after switching coordinates to strain.")

        dataset.switch_coordinates(independent_name=time, dependent_name=stress)

        if dataset.y_unit == "MPa":
            stress_values = copy.deepcopy(dataset.y_values[cutoff_index:]) * 1e6
            dataset.y_unit = "Pa"
        elif dataset.y_unit == "Pa":
            stress_values = copy.deepcopy(dataset.y_values[cutoff_index:])
        else:
            raise ValueError(f"Unsupported stress unit '{dataset.y_unit}'. Expected 'Pa' or 'MPa'.")

        if stress_values is None:
            raise ValueError("Stress values not set after switching coordinates to stress.")

        dataset.switch_coordinates(independent_name=time, dependent_name=temperature)
        temperature_values = copy.deepcopy(dataset.y_values[cutoff_index:])

        temperature_values = np.asarray(temperature_values)
        time_values = np.asarray(time_values[cutoff_index:])

        return (
            time_values,
            strain_values,
            stress_values,
            temperature_values,
        )

    # ------------------------------------------------------------------
    # Baseline-subtraction
    # ------------------------------------------------------------------

    @staticmethod
    def _find_tw_index(t_w: float, time: np.ndarray) -> int:
        """Return the largest index i with ``time[i] <= t_w`` (raises IndexError otherwise)."""
        time = np.asarray(time)
        try:
            return int(np.where(time <= t_w)[0][-1])
        except IndexError as exc:
            raise IndexError(
                f"No values in the time array are less than or equal to t_w = {t_w}"
            ) from exc

    @staticmethod
    def average_until_tw(t_w: float, time: list[float], signal: list[float]) -> np.ndarray:
        """Subtract the mean of *signal* over ``time <= t_w`` from *signal*.

        Suited to strain, which should be zero during the waiting window.
        """
        signal = np.asarray(signal)
        index_tw = OWChirpAnalysis._find_tw_index(t_w, time)
        initial_value = np.mean(signal[: index_tw + 1])
        return signal - initial_value

    @staticmethod
    def average_over_chirp(t_w: float, time: list[float], signal: list[float]) -> np.ndarray:
        """Subtract the mean of *signal* over ``time > t_w``.

        Suited to stress-controlled instruments.
        """
        signal = np.asarray(signal)
        index_tw = OWChirpAnalysis._find_tw_index(t_w, time)
        avg_signal = np.mean(signal[index_tw + 1 :])
        return signal - avg_signal

    @staticmethod
    def average_over_all(t_w: float, time: list[float], signal: list[float]) -> np.ndarray:
        """Subtract both the ``time <= t_w`` mean and the ``time > t_w`` mean from *signal*."""
        signal = np.asarray(signal)
        index_tw = OWChirpAnalysis._find_tw_index(t_w, time)
        return signal - np.mean(signal[: index_tw + 1]) - np.mean(signal[index_tw + 1 :])

    def filter_signal(
        self,
        t_w: float,
        time: list[float],
        signal: list[float],
        method: str = "tw",
    ) -> np.ndarray | None:
        """Return *signal* baseline-corrected with the chosen *method*.

        Parameters
        ----------
        t_w : float
            Waiting time before the chirp begins (seconds).
        time, signal : list of float
            The raw time and signal arrays.
        method : {"tw", "chirp", "all", "none"}, default "tw"
            ``"tw"`` — subtract mean over ``time <= t_w``.
            ``"chirp"`` — subtract mean over ``time > t_w``.
            ``"all"`` — subtract both means.
            ``"none"`` — return the signal unchanged.

        Returns
        -------
        np.ndarray or None
            The corrected signal, or ``None`` when *method* is invalid.
        """
        if method == "tw":
            return self.average_until_tw(t_w, time, signal)
        if method == "chirp":
            return self.average_over_chirp(t_w, time, signal)
        if method == "all":
            return self.average_over_all(t_w, time, signal)
        if method in ("none", "None"):
            return np.asarray(signal)
        _logger.warning("Invalid filter method %r; choose 'tw', 'chirp', 'all' or 'none'.", method)
        return None

    def select_best_filter_method(
        self,
        t_w: float,
        time: list[float],
        signal: list[float],
        criterion: str = "symmetry",
    ) -> tuple[np.ndarray, str]:
        """Apply every baseline filter and return the one with the lowest *criterion* score.

        Parameters
        ----------
        t_w, time, signal :
            See :meth:`filter_signal`.
        criterion : {"symmetry", "endpoints"}
            ``"symmetry"`` scores by :math:`\\sum |signal|` (smaller is
            better).  ``"endpoints"`` scores by
            :math:`(|s_0| + |s_{-1}|)/2 + \\sigma_s`.

        Returns
        -------
        best_corrected_signal : np.ndarray
        best_method : str
            One of ``"tw"``, ``"chirp"``, ``"all"``, ``"none"``.

        Raises
        ------
        ValueError
            If *criterion* is not one of the accepted values.
        """
        valid_criteria = ("symmetry", "endpoints")
        if criterion not in valid_criteria:
            raise ValueError(f"Invalid criterion {criterion!r}. Must be one of {valid_criteria}.")

        methods = ("tw", "chirp", "all", "none")
        best_method = None
        min_score = float("inf")

        for method in methods:
            corrected_signal = self.filter_signal(t_w, time, signal, method)
            if corrected_signal is None:
                continue

            if criterion == "symmetry":
                score = np.sum(np.abs(corrected_signal))
            else:  # endpoints
                start_end_avg = (abs(corrected_signal[0]) + abs(corrected_signal[-1])) / 2
                std_dev = np.std(corrected_signal)
                score = start_end_avg + std_dev

            if score < min_score:
                min_score = score
                best_method = method

        best_corrected_signal = self.filter_signal(t_w, time, signal, best_method)
        return best_corrected_signal, best_method

    # ------------------------------------------------------------------
    # Wave-parameter parsing (Arbitrary Wave)
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_wave_parameters(
        wave_data: dict[str, dict],
    ) -> tuple[float, float, float, float, float]:
        """Extract ``(tw, T, r, w0, w1)`` from a TRIOS Arbitrary Wave block.

        Parameters
        ----------
        wave_data : dict
            The per-step dict stored in ``target.details["Arbitrary Wave - N"]``.
            Contains sub-dicts ``wave 1``, ``wave 2``, ... each with keys
            ``"duration (s)"`` and ``"coef"``.

        Returns
        -------
        tw : float
            Waiting time before the chirp starts.
        T : float
            Duration of the chirp signal (seconds).
        r : float
            Tapering parameter (0 = no tapering).
        w0 : float
            Initial (lowest) angular frequency (rad/s).
        w1 : float
            Final (highest) angular frequency (rad/s).
        """
        duration_values = [wave_data[f"wave {i}"]["duration (s)"] for i in range(1, len(wave_data))]
        coef_values = [wave_data[f"wave {i}"]["coef"] for i in range(1, len(wave_data))]

        if len(duration_values) == 1:
            tw = 0
            T = duration_values[0]
            r = 0
            alpha = coef_values[1][2]
            w0_alpha = coef_values[1][3]

        elif len(duration_values) == 2:  # Split if tw is in front or back
            if coef_values[0] == [0.0]:  # tw is in front
                tw = duration_values[0]
                T = duration_values[1]
                r = 0
                alpha = coef_values[1][2]
                w0_alpha = coef_values[1][3]
            else:  # tw is in the back
                tw = duration_values[1]
                T = duration_values[0]
                r = 0
                alpha = coef_values[1][2]
                w0_alpha = coef_values[1][3]

        elif len(duration_values) == 3:
            tw = 0
            T = sum(duration_values)
            pirT = coef_values[0][1]
            alpha = coef_values[0][4]
            w0_alpha = coef_values[0][5]
            r = round(math.pi / (pirT * T), 4)

        else:
            if coef_values[0] == [0.0]:
                tw = duration_values[0]
                T = sum(duration_values[1:])
                pirT = coef_values[1][1]
                alpha = coef_values[1][4]
                w0_alpha = coef_values[1][5]
                r = round(math.pi / (pirT * T), 4)
            else:
                tw = duration_values[3]
                T = sum(duration_values) - tw
                pirT = coef_values[0][1]
                alpha = coef_values[0][4]
                w0_alpha = coef_values[0][5]
                r = round(math.pi / (pirT * T), 4)

        w0 = round(alpha * w0_alpha, 3)
        w1 = round(w0 * math.exp(alpha * T), 3)
        return tw, T, r, w0, w1

    # ------------------------------------------------------------------
    # FFT moduli extraction
    # ------------------------------------------------------------------

    @staticmethod
    def moduli_owchirp_strain_controlled(
        strain: np.ndarray,
        stress: np.ndarray,
        fs: float,
        om1: float,
        om2: float,
    ) -> tuple[np.ndarray, ...]:
        """Compute :math:`G'`, :math:`G''` and :math:`G^{*}` from strain-controlled data.

        Both signals are zero-padded to the next power of two above the signal
        length, and the complex modulus is the ratio of their transforms
        within ``[om1, om2]``:

        .. math:: G^{*}(\\omega) = \\tilde{\\sigma}(\\omega) / \\tilde{\\gamma}(\\omega)

        Parameters
        ----------
        strain, stress : np.ndarray
            The baseline-corrected time-domain signals (units: unitless / Pa).
        fs : float
            Sampling frequency (samples per second).
        om1, om2 : float
            Lower and upper angular-frequency bounds of the analysis band
            (rad/s).

        Returns
        -------
        frequency : np.ndarray
            Angular frequencies in the analysis band (rad/s).
        strain_final, stress_final : np.ndarray
            Fourier coefficients of strain and stress in the analysis band.
        elastic_modulus_final : np.ndarray
            The storage modulus :math:`G'(\\omega)` (Pa).
        loss_modulus_final : np.ndarray
            The loss modulus :math:`G''(\\omega)` (Pa).
        complex_modulus : np.ndarray
            The complex modulus :math:`G^{*}(\\omega)`.

        References
        ----------
        Implementation follows the OWChirp method of Geri et al. (2018) and Perego et al. (2025).
        """
        f1 = om1 / (2 * np.pi)
        f2 = om2 / (2 * np.pi)
        m = len(strain)
        n = 2 ** (int(np.log2(m)) + 1)

        strain_padded = np.pad(strain, (0, n - m), "constant")
        stress_padded = np.pad(stress, (0, n - m), "constant")

        strain_fft = fft(strain_padded, n)
        stress_ftt = fft(stress_padded, n)

        f = (-n / 2 + np.arange(n)) * (fs / n)
        shifted_strain = fftshift(strain_fft)
        shifted_stress = fftshift(stress_ftt)

        moduli = shifted_stress[int(n / 2) :] / shifted_strain[int(n / 2) :]
        frequency_range = f[int(n / 2) :]
        upper_frequency = frequency_range[frequency_range <= f2]
        lower_frequency = upper_frequency[upper_frequency >= f1]
        frequency = 2 * np.pi * lower_frequency
        if np.size(frequency) == 1:
            frequency = frequency[np.newaxis]
        l1 = len(upper_frequency)
        l2 = len(lower_frequency)
        elastic_modulus = np.real(moduli)
        loss_modulus = np.imag(moduli)
        complex_modulus = moduli[l1 - l2 : l1]
        elastic_modulus_final = elastic_modulus[l1 - l2 : l1]
        loss_modulus_final = loss_modulus[l1 - l2 : l1]
        if np.size(complex_modulus) == 1:
            complex_modulus = complex_modulus[np.newaxis]
        if np.size(elastic_modulus_final) == 1:
            elastic_modulus_final = elastic_modulus_final[np.newaxis]
        if np.size(loss_modulus_final) == 1:
            loss_modulus_final = loss_modulus_final[np.newaxis]

        stress_corrected = shifted_stress[int(n / 2) :] / fs
        strain_corrected = shifted_strain[int(n / 2) :] / fs
        stress_final = stress_corrected[l1 - l2 : l1]
        strain_final = strain_corrected[l1 - l2 : l1]
        if np.size(stress_final) == 1:
            stress_final = stress_final[np.newaxis]
        if np.size(strain_final) == 1:
            strain_final = strain_final[np.newaxis]

        return (
            frequency,
            strain_final,
            stress_final,
            elastic_modulus_final,
            loss_modulus_final,
            complex_modulus,
        )

    @staticmethod
    def moduli_owchirp_stress_controlled_corrected(
        time: np.ndarray,
        strain: np.ndarray,
        stress: np.ndarray,
        fs: float,
        om1: float,
        om2: float,
        K_stress: float,
        K_strain: float,
        I: float,
        c: float,
        mu: float,
        phase_delay: float = 0.0,
    ) -> tuple[np.ndarray, ...]:
        r"""Inertia- and compliance-corrected stress-controlled OWChirp moduli.

        For stress-controlled instruments (e.g. TA HR/DHR series), the moduli
        are obtained from the strain-rate transform [HudsonKershaw2024]_

        .. math::

           G^{*}_{raw}(\omega) = i\omega\,
              \frac{\tilde{\sigma}(\omega)}{\tilde{\dot{\gamma}}(\omega)}

        and corrected for phase delay, inertia, bearing friction and instrument
        compliance with :meth:`correct_instrument_effects`.

        The strain rate is the second-order central difference of the strain
        (first order at the end points), as in [HudsonKershaw2024]_; a forward
        difference would lag by half a sampling interval,
        :math:`\Delta t/2 = 1/(2f_s)`, and shift the phase by
        :math:`\omega\Delta t/2`.

        Parameters
        ----------
        time : np.ndarray
            Time array (s) used to compute the strain rate.
        strain : np.ndarray
            Strain array (unitless).
        stress : np.ndarray
            Stress array (Pa).
        fs : float
            Sampling frequency (Hz).
        om1, om2 : float
            Angular-frequency (rad/s).
        K_stress : float
            Torque-to-stress conversion factor.
        K_strain : float
            Displacement-to-strain conversion factor.
        I : float
            Total system inertia (instrument + geometry).
        c : float
            Geometry compliance coefficient.
        mu : float
            Bearing-friction coefficient.
        phase_delay : float, default 0.0
            Stress-to-strain time delay (s), see :meth:`correct_instrument_effects`.

        Returns
        -------
        frequency, strain_final, stress_final : np.ndarray
        elastic_modulus_final, loss_modulus_final : np.ndarray
        complex_modulus, complex_viscosity : np.ndarray
        """
        strain_rate = np.gradient(strain, time)

        f1 = om1 / (2 * np.pi)
        f2 = om2 / (2 * np.pi)
        m = len(strain_rate)
        n = 2 ** (int(np.log2(m)) + 1)

        strain_rate_padded = np.pad(strain_rate, (0, n - m), "constant")
        stress_padded = np.pad(stress, (0, n - m), "constant")
        strain_padded = np.pad(strain, (0, n - m), "constant")

        stress_padded_fft = fft(stress_padded, n)
        strain_padded_fft = fft(strain_padded, n)
        strain_rate_padded_fft = fft(strain_rate_padded, n)

        f = (-n / 2 + np.arange(n)) * (fs / n)
        shifted_strain_rate = fftshift(strain_rate_padded_fft)
        shifted_stress = fftshift(stress_padded_fft)
        shifted_strain = fftshift(strain_padded_fft)

        frequency_range = f[int(n / 2) :]
        upper_frequency = frequency_range[frequency_range <= f2]
        lower_frequency = upper_frequency[upper_frequency >= f1]
        frequency = 2 * np.pi * lower_frequency

        if np.size(frequency) == 1:
            frequency = frequency[np.newaxis]
        l1 = len(upper_frequency)
        l2 = len(lower_frequency)

        raw_modulus = (shifted_stress[int(n / 2) :] / shifted_strain_rate[int(n / 2) :]) * (
            1j * frequency_range * 2 * np.pi
        )
        elastic_modulus_final, loss_modulus_final = OWChirpAnalysis.correct_instrument_effects(
            frequency, raw_modulus[l1 - l2 : l1], K_stress, K_strain, I, c, mu, phase_delay
        )
        complex_modulus = (elastic_modulus_final**2 + loss_modulus_final**2) ** 0.5
        complex_viscosity = complex_modulus / frequency

        stress_corrected = shifted_stress[int(n / 2) :] / fs
        strain_corrected = shifted_strain[int(n / 2) :] / fs
        stress_final = stress_corrected[l1 - l2 : l1]
        strain_final = strain_corrected[l1 - l2 : l1]
        if np.size(stress_final) == 1:
            stress_final = stress_final[np.newaxis]
        if np.size(strain_final) == 1:
            strain_final = strain_final[np.newaxis]

        return (
            frequency,
            strain_final,
            stress_final,
            elastic_modulus_final,
            loss_modulus_final,
            complex_modulus,
            complex_viscosity,
        )

    @staticmethod
    def moduli_owchirp_stress_controlled_IC(*args: Any, **kwargs: Any) -> tuple[np.ndarray, ...]:
        """Deprecated alias of :meth:`moduli_owchirp_stress_controlled_corrected`."""
        warnings.warn(
            "moduli_owchirp_stress_controlled_IC is deprecated; use "
            "moduli_owchirp_stress_controlled_corrected.",
            DeprecationWarning,
            stacklevel=2,
        )
        return OWChirpAnalysis.moduli_owchirp_stress_controlled_corrected(*args, **kwargs)

    @staticmethod
    def moduli_owchirp_strain_controlled_corrected(
        strain: np.ndarray,
        stress: np.ndarray,
        fs: float,
        om1: float,
        om2: float,
        K_stress: float,
        K_strain: float,
        c: float,
    ) -> tuple[np.ndarray, ...]:
        r"""Compliance-corrected strain-controlled OWChirp moduli.

        The measured modulus
        :math:`G^{*}_{m} = \tilde{\sigma}(\omega)/\tilde{\gamma}(\omega)` from
        :meth:`moduli_owchirp_strain_controlled` is corrected for the
        instrument compliance with :meth:`correct_instrument_effects`
        [Hossain2025]_. Inertia and bearing friction are not corrected: on a
        separate motor-transducer instrument (ARES-G2/G3) the torque is
        measured on the stationary transducer side. On ARES-G2/G3 test data
        the compliance-corrected moduli match a discrete frequency sweep
        within about 3 %, while adding the geometry inertia overestimates
        :math:`G'`.

        Parameters
        ----------
        strain, stress : np.ndarray
            Baseline-corrected strain (unitless) and stress (Pa).
        fs : float
            Sampling frequency (Hz).
        om1, om2 : float
            Angular-frequency band (rad/s).
        K_stress, K_strain, c : float
            See :meth:`correct_instrument_effects`.

        Returns
        -------
        frequency, strain_final, stress_final : np.ndarray
        elastic_modulus_final, loss_modulus_final : np.ndarray
        complex_modulus, complex_viscosity : np.ndarray
        """
        frequency, strain_final, stress_final, _, _, raw_modulus = (
            OWChirpAnalysis.moduli_owchirp_strain_controlled(strain, stress, fs, om1, om2)
        )
        storage, loss = OWChirpAnalysis.correct_instrument_effects(
            frequency, raw_modulus, K_stress, K_strain, 0.0, c, 0.0
        )
        complex_modulus = np.sqrt(storage**2 + loss**2)
        return (
            frequency,
            strain_final,
            stress_final,
            storage,
            loss,
            complex_modulus,
            complex_modulus / frequency,
        )

    @staticmethod
    def correct_instrument_effects(
        omega: np.ndarray,
        raw_modulus: np.ndarray,
        K_stress: float,
        K_strain: float,
        I: float,
        c: float,
        mu: float,
        phase_delay: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""Correct a measured modulus for phase delay, inertia, bearing friction and compliance.

        A time delay :math:`\varepsilon` between the recorded stress and strain
        rotates the measured modulus, :math:`G^{*}_{m}e^{j\omega\varepsilon}`.
        It is removed first, :math:`G^{*}_{m} \leftarrow G^{*}_{m}e^{-j\omega\varepsilon}`
        [Angerman2026]_; applied after the inertia correction, the rotation would
        leak part of the large inertia term :math:`I\omega^{2}` into :math:`G''`.

        Inertia and friction are then removed, in stiffness units
        :math:`K = G^{*}_{raw} K_{strain}/K_{stress}` [HudsonKershaw2024]_:

        .. math::

           G'_{m} &= \frac{K_{stress}}{K_{strain}}
                     \left(\operatorname{Re}K + I\omega^{2}\right), \\
           G''_{m} &= \frac{K_{stress}}{K_{strain}}
                      \left(\operatorname{Im}K - \mu\omega\right)

        The instrument compliance :math:`c = 1/K_{\theta}` acts in series with
        the sample, so the largest modulus that can be measured without a
        compliance correction is :math:`G_{max} = K_{stress}/(c\,K_{strain})`.
        The correction is applied to the dynamic compliances
        :math:`J' = G'/(G'^{2} + G''^{2})` and
        :math:`J'' = G''/(G'^{2} + G''^{2})`, where the instrument only adds
        the elastic compliance :math:`1/G_{max}` (Eqs. 15--19 of Hossain
        *et al.* [Hossain2025]_):

        .. math::

           J'_{c} = J'_{m} - \frac{1}{G_{max}}, \qquad J''_{c} = J''_{m},

        and the corrected moduli follow from
        :math:`G'_{c} = J'_{c}/(J'^{2}_{c} + J''^{2}_{c})` and
        :math:`G''_{c} = J''_{c}/(J'^{2}_{c} + J''^{2}_{c})`. This is
        equivalent to Eqs. 8--9 of [Hossain2025]_. The correction is
        necessary once :math:`G'_{m}` or :math:`G''_{m}` exceeds
        :math:`0.1\,G_{max}`; as :math:`G'_{m}` approaches :math:`G_{max}`,
        small errors in the measured moduli or in :math:`c` are strongly
        amplified. With ``I = c = mu = phase_delay = 0``
        the measured moduli are returned.

        Parameters
        ----------
        omega : np.ndarray
            Angular frequency (rad/s).
        raw_modulus : np.ndarray
            Measured complex modulus (Pa).
        K_stress : float
            Geometry stress constant (Pa/(N.m)).
        K_strain : float
            Geometry strain constant (1/rad).
        I : float
            Inertia (instrument + geometry, N.m.s²).
        c : float
            Instrument compliance :math:`c = 1/K_{\theta}` (rad/(N.m)).
        mu : float
            Bearing friction (N.m.s/rad).
        phase_delay : float, default 0.0
            Stress-to-strain time delay :math:`\varepsilon` (s).

        Returns
        -------
        storage_modulus, loss_modulus : np.ndarray
            Corrected :math:`G'` and :math:`G''` (Pa).
        """
        omega = np.asarray(omega, dtype=float)
        rotated = np.asarray(raw_modulus) * np.exp(-1j * omega * phase_delay)
        stiffness = rotated * K_strain / K_stress
        stiffness = (stiffness.real + I * omega**2) + 1j * (stiffness.imag - mu * omega)
        # 1/K* = C' - iC'': subtracting the real compliance c only changes C'.
        # K/(1 - cK) equals 1/(1/K - c) and stays finite for K = 0.
        stiffness = stiffness / (1 - c * stiffness)
        modulus = stiffness * K_stress / K_strain
        return modulus.real, modulus.imag

    @staticmethod
    def phase_correct(
        omega: np.ndarray,
        storage_modulus: np.ndarray,
        loss_modulus: np.ndarray,
        inertia_coefficient: float,
        phase_delay: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""Remove a phase delay from moduli that are already inertia corrected.

        Follows the ``PhaseCorrect`` sequence of [Angerman2026]_: the inertia
        term is added back, the modulus is rotated, and the inertia term is
        removed again,

        .. math::

           G^{*}_{sm} = (G' - I_{val}\omega^{2}) + jG'', \quad
           G^{*}_{s} = G^{*}_{sm}\,e^{-j\omega\varepsilon}, \quad
           G'_{c} = \operatorname{Re}G^{*}_{s} + I_{val}\omega^{2}, \quad
           G''_{c} = \operatorname{Im}G^{*}_{s}

        Use it for moduli that the instrument software has already inertia
        corrected (e.g. TRIOS-exported chirp results). Raw moduli are
        corrected in one step by :meth:`correct_instrument_effects` with
        ``phase_delay``, which gives the same result.

        Parameters
        ----------
        omega : np.ndarray
            Angular frequency (rad/s).
        storage_modulus, loss_modulus : np.ndarray
            Inertia-corrected :math:`G'` and :math:`G''` (Pa).
        inertia_coefficient : float
            :math:`I_{val} = I K_{stress}/K_{strain}` (Pa s²), as stored in
            ``details["inertia_coefficient"]``.
        phase_delay : float
            Stress-to-strain time delay :math:`\varepsilon` (s).

        Returns
        -------
        storage_modulus, loss_modulus : np.ndarray
            Phase-corrected :math:`G'` and :math:`G''` (Pa).
        """
        omega = np.asarray(omega, dtype=float)
        inertia_term = inertia_coefficient * omega**2
        sample_modulus = (np.asarray(storage_modulus) - inertia_term) + 1j * np.asarray(
            loss_modulus
        )
        shifted = sample_modulus * np.exp(-1j * omega * phase_delay)
        return shifted.real + inertia_term, shifted.imag

    @staticmethod
    def calibrate_phase_delay(
        measurement: Any,
        reference_frequency: np.ndarray,
        reference_storage_modulus: np.ndarray,
        reference_loss_modulus: np.ndarray,
        max_frequency: float | None = None,
        initial_guess_ms: float = 0.0,
    ) -> float:
        r"""Calibrate the stress-to-strain phase delay against a discrete frequency sweep.

        Finds the delay :math:`\varepsilon` that, applied by
        :meth:`correct_instrument_effects` together with the inertia, friction
        and compliance corrections, makes the chirp moduli match a reference
        discrete frequency sweep (DFS) on the same sample, by minimising
        [Angerman2026]_

        .. math:: \sum_i \left(\frac{G'_{c} - G'_{DFS}}{G'_{DFS}}\right)^{2}
                  + \left(\frac{G''_{c} - G''_{DFS}}{G''_{DFS}}\right)^{2}

        The DFS is interpolated linearly in :math:`\log\omega` onto the chirp
        frequencies; chirp points outside the DFS range (or above
        ``max_frequency``) are excluded rather than extrapolated. Calibrate
        once per instrument and chirp protocol (not for every test), then pass
        the result to ``OWChirpAnalysis(phase_delay_ms=...)``.

        Parameters
        ----------
        measurement : Measurement
            A stress-controlled chirp measurement already processed by
            :class:`OWChirpAnalysis` (it needs the ``raw storage modulus`` and
            ``raw loss modulus`` columns and ``details["correction_constants"]``).
        reference_frequency, reference_storage_modulus, reference_loss_modulus : np.ndarray
            DFS angular frequency (rad/s), :math:`G'` and :math:`G''` (Pa).
        max_frequency : float, optional
            Ignore chirp points above this angular frequency (rad/s).
        initial_guess_ms : float, default 0.0
            Starting value of :math:`\varepsilon` (ms).

        Returns
        -------
        float
            The calibrated phase delay :math:`\varepsilon` (ms).

        Raises
        ------
        ValueError
            If the measurement was analysed as strain controlled, has no raw
            moduli, or fewer than two chirp frequencies overlap the reference.
        """
        if measurement.details.get("control_mode") == "strain":
            raise ValueError(
                "calibrate_phase_delay applies to stress-controlled measurements; "
                "OWChirpAnalysis ignores phase_delay_ms under strain control."
            )
        dataset = measurement.datasets[0]
        columns = dict(zip(dataset.data_array_names, dataset.data_arrays))
        if "raw storage modulus" not in columns:
            raise ValueError(
                "calibrate_phase_delay needs a measurement processed by OWChirpAnalysis "
                "(missing 'raw storage modulus')."
            )
        omega = np.asarray(columns["angular frequency"], dtype=float)
        raw_modulus = np.asarray(columns["raw storage modulus"]) + 1j * np.asarray(
            columns["raw loss modulus"]
        )
        constants = measurement.details.get("correction_constants") or {
            "K_stress": 1.0,
            "K_strain": 1.0,
            "I": 0.0,
            "c": 0.0,
            "mu": 0.0,
        }

        ref_omega = np.asarray(reference_frequency, dtype=float)
        order = np.argsort(ref_omega)
        log_ref = np.log(ref_omega[order])
        keep = (omega >= ref_omega.min()) & (omega <= ref_omega.max())
        if max_frequency is not None:
            keep &= omega <= max_frequency
        if keep.sum() < 2:
            raise ValueError("Fewer than two chirp frequencies overlap the reference sweep.")
        omega, raw_modulus = omega[keep], raw_modulus[keep]
        ref_gp = np.interp(np.log(omega), log_ref, np.asarray(reference_storage_modulus)[order])
        ref_gpp = np.interp(np.log(omega), log_ref, np.asarray(reference_loss_modulus)[order])

        def residuals(eps_ms: np.ndarray) -> np.ndarray:
            gp, gpp = OWChirpAnalysis.correct_instrument_effects(
                omega, raw_modulus, **constants, phase_delay=eps_ms[0] * 1e-3
            )
            return np.concatenate([(gp - ref_gp) / ref_gp, (gpp - ref_gpp) / ref_gpp])

        result = least_squares(residuals, x0=[initial_guess_ms], xtol=1e-12, ftol=1e-12)
        return float(result.x[0])

    # ------------------------------------------------------------------
    # Frequency Chirp parameter extraction (structured + legacy fallback)
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_frequency_chirp_params(details: dict[str, Any]) -> dict[str, float]:
        """Parse a Frequency Chirp step's parameters from a measurement's details dict.

        Newer exports provide a structured dict at
        ``details["Frequency Chirp - N"]`` (keys ``waiting_time``,
        ``chirp_length``, ``f_lo_hz``, ``f_hi_hz``, ``tapering_percent``,
        ``fs``, ...). Older exports are parsed from free-form step text with
        regular expressions.

        Parameters
        ----------
        details : dict
            The ``target.details`` dict of a Frequency Chirp measurement.

        Returns
        -------
        dict
            Chirp parameters keyed by the names ``waiting_time``,
            ``chirp_length``, ``oscillation_period``, ``initial_frequency``
            (rad/s), ``final_frequency`` (rad/s), ``tapering_parameter`` (%),
            ``sampling_frequency`` (pts/s), plus any extra step metadata and
            geometry / inertia parameters that were present.
        """

        def _to_float(val: Any) -> float:
            if val is None:
                return float("nan")
            if isinstance(val, (int, float)):
                return float(val)
            s = str(val).strip().replace("\u00a0", "").replace(" ", "")
            if s == "":
                return float("nan")
            if "," in s and "." in s:
                s = s.replace(".", "").replace(",", ".")
            elif "," in s:
                s = s.replace(",", ".")
            try:
                return float(s)
            except Exception:
                return float("nan")

        def _to_bool_flag(s: str) -> bool | None:
            if not isinstance(s, str):
                return None
            s_norm = s.strip().lower()
            if s_norm in {"on", "yes", "true"}:
                return True
            if s_norm in {"off", "no", "false"}:
                return False
            return None

        def _attach_geometry_metadata(result: dict[str, Any], details: dict[str, Any]) -> None:
            extra_keys = [
                "geometry_compliance",
                "geometry_inertia",
                "geometry_friction",
                "geometry_stress_constant",
                "instrument_inertia",
                "geometry_strain_constant",
            ]
            for key in extra_keys:
                if key in details and key not in result:
                    result[key] = details[key]

        step_items: list[tuple[str, dict[str, Any]]] = []
        for k, v in details.items():
            if isinstance(k, str) and re.search(
                r"^Frequency\s*Chirp\s*-\s*\d+\s*$", k, flags=re.IGNORECASE
            ):
                if isinstance(v, dict) and any(
                    x in v for x in ("waiting_time", "chirp_length", "f_lo_hz", "f_hi_hz")
                ):
                    step_items.append((k, v))

        if step_items:

            def _step_num(key: str) -> int:
                m = re.search(r"(\d+)\s*$", key)
                return int(m.group(1)) if m else -1

            step_items.sort(key=lambda kv: _step_num(kv[0]))
            _, step = step_items[-1]

            waiting_time = _to_float(step.get("waiting_time"))
            chirp_length = _to_float(step.get("chirp_length"))
            f_lo_hz = _to_float(step.get("f_lo_hz"))
            f_hi_hz = _to_float(step.get("f_hi_hz"))
            taper_pct = _to_float(step.get("tapering_percent"))
            fs = _to_float(step.get("fs"))

            result: dict[str, Any] = {
                "waiting_time": waiting_time,
                "chirp_length": chirp_length,
                "oscillation_period": chirp_length,
                "initial_frequency": 2 * np.pi * f_lo_hz if np.isfinite(f_lo_hz) else float("nan"),
                "final_frequency": 2 * np.pi * f_hi_hz if np.isfinite(f_hi_hz) else float("nan"),
                "tapering_parameter": taper_pct,
                "sampling_frequency": fs,
            }
            for key, val in step.items():
                if key not in result:
                    result[key] = val
            _attach_geometry_metadata(result, details)
            return result

        # Legacy exports: scrape the free-form step text.
        blob_parts = [v for v in details.values() if isinstance(v, str)]
        blob = " ".join(blob_parts)

        m_baseline = re.search(r"Baseline\s*time\s*([\d.,]+)\s*s", blob, flags=re.IGNORECASE)
        m_len = re.search(r"Total\s*length\s*of\s*chirp\s*([\d.,]+)\s*s", blob, flags=re.IGNORECASE)
        m_freq = re.search(
            r"Frequency\s*([\d.,]+)\s*Hz\s*to\s*([\d.,]+)\s*Hz", blob, flags=re.IGNORECASE
        )
        m_angular = re.search(
            r"Angular\s*frequency\s*([\d.,]+)\s*rad/s\s*to\s*([\d.,]+)\s*rad/s",
            blob,
            flags=re.IGNORECASE,
        )
        m_taper = re.search(r"Tapering\s*parameter\s*%?\s*([\d.,]+)", blob, flags=re.IGNORECASE)
        m_fs = re.search(r"\(([\d.,]+)\s*points/s\s*approximately\)", blob, flags=re.IGNORECASE)

        if not (m_baseline and m_len and (m_freq or m_angular)):
            raise ValueError(
                "Could not parse Frequency Chirp metadata (Baseline time / chirp length / frequency range)."
            )

        waiting_time = _to_float(m_baseline.group(1))
        chirp_length = _to_float(m_len.group(1))
        if m_freq:
            f_lo_hz = _to_float(m_freq.group(1))
            f_hi_hz = _to_float(m_freq.group(2))
        else:
            f_lo_hz = _to_float(m_angular.group(1)) / (2 * np.pi)
            f_hi_hz = _to_float(m_angular.group(2)) / (2 * np.pi)
        tapering_percent = _to_float(m_taper.group(1)) if m_taper else float("nan")
        fs = _to_float(m_fs.group(1)) if m_fs else float("nan")

        m_mode = re.search(
            r"Oscillation-Frequency\s*Chirp\s*:\s*([A-Za-z]+)\s+is\s+selected",
            blob,
            flags=re.IGNORECASE,
        )
        m_temp = re.search(r"Temperature\s*([-\d.,]+)\s*°C", blob, flags=re.IGNORECASE)
        m_end_temp = re.search(r"End\s*temperature\s*([-\d.,]+)\s*°C", blob, flags=re.IGNORECASE)
        m_soak = re.search(r"Soak\s*time\s*([\d.,]+)\s*s", blob, flags=re.IGNORECASE)
        m_soak2 = re.search(
            r"Soak\s*time\s*after\s*ramp\s*([\d.,]+)\s*s", blob, flags=re.IGNORECASE
        )
        m_ramp = re.search(r"Ramp\s*rate\s*([\d.,]+)\s*°C/min", blob, flags=re.IGNORECASE)
        m_stress = re.search(r"Stress\s*([-\d.,]+)\s*Pa", blob, flags=re.IGNORECASE)
        m_ppd = re.search(r"Points\s*per\s*decade\s*([\d.,]+)", blob, flags=re.IGNORECASE)
        m_cf = re.search(r"Control\s*frequency\s*([\d.,]+)\s*Hz", blob, flags=re.IGNORECASE)
        m_maxfrac = re.search(
            r"Maximum\s*frequency\s*fraction\s*([\d.,]+)", blob, flags=re.IGNORECASE
        )
        m_phase = re.search(r"Phase\s*angle\s*shift\s*([-\d.,]+)\s*°", blob, flags=re.IGNORECASE)
        m_eqvel = re.search(
            r"Equilibration\s*angular\s*velocity\s*tolerance\s*([\d.,]+)\s*rad/s",
            blob,
            flags=re.IGNORECASE,
        )
        m_relax = re.search(r"Relaxation\s*time\s*([\d.,]+)\s*s", blob, flags=re.IGNORECASE)
        m_limit = re.search(r"Limit\s*checking\s*Enabled:\s*(\w+)", blob, flags=re.IGNORECASE)
        m_equil = re.search(r"Equilibrium\s*Enabled:\s*(\w+)", blob, flags=re.IGNORECASE)

        result = {
            "waiting_time": waiting_time,
            "chirp_length": chirp_length,
            "oscillation_period": chirp_length,
            "initial_frequency": 2 * np.pi * f_lo_hz,
            "final_frequency": 2 * np.pi * f_hi_hz,
            "tapering_parameter": tapering_percent,
            "sampling_frequency": fs,
            "mode": m_mode.group(1) if m_mode else None,
            "start_temperature_c": _to_float(m_temp.group(1)) if m_temp else float("nan"),
            "end_temperature_c": _to_float(m_end_temp.group(1)) if m_end_temp else float("nan"),
            "ramp_rate_c_per_min": _to_float(m_ramp.group(1)) if m_ramp else float("nan"),
            "soak_time_s": _to_float(m_soak.group(1)) if m_soak else float("nan"),
            "soak_time_after_ramp_s": _to_float(m_soak2.group(1)) if m_soak2 else float("nan"),
            "stress_pa": _to_float(m_stress.group(1)) if m_stress else float("nan"),
            "points_per_decade": _to_float(m_ppd.group(1)) if m_ppd else float("nan"),
            "control_frequency_hz": _to_float(m_cf.group(1)) if m_cf else float("nan"),
            "max_frequency_fraction": _to_float(m_maxfrac.group(1)) if m_maxfrac else float("nan"),
            "phase_angle_shift_deg": _to_float(m_phase.group(1)) if m_phase else float("nan"),
            "equilibration_velocity_tol_rad_per_s": _to_float(m_eqvel.group(1))
            if m_eqvel
            else float("nan"),
            "relaxation_time_s": _to_float(m_relax.group(1)) if m_relax else float("nan"),
            "limit_checking_enabled": _to_bool_flag(m_limit.group(1)) if m_limit else None,
            "equilibrium_enabled": _to_bool_flag(m_equil.group(1)) if m_equil else None,
        }
        _attach_geometry_metadata(result, details)
        return result

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    #: Serial-number prefixes of TA combined motor-transducer (stress-controlled)
    #: rheometers; used when ``control_mode="auto"``.
    _STRESS_CONTROLLED_SERIALS = frozenset({"5343", "5332", "5333", "0850"})

    def _is_stress_controlled(self, target: Any) -> bool:
        """Return whether *target* is analysed with the stress-controlled method."""
        if self.control_mode != "auto":
            return self.control_mode == "stress"
        serial = str(target.details.get("instrument_serial_number") or "")
        return serial.startswith(tuple(self._STRESS_CONTROLLED_SERIALS))

    @classmethod
    def _correction_constants(cls, target: Any, dataset: Any) -> dict[str, Any]:
        """Constants for the inertia, friction and compliance correction of one step.

        Geometry and instrument constants come from the TRIOS header. The
        strain constant is the median of the ``strain constant`` column
        recorded with the step (it reflects the actual gap), falling back to
        the header value when that column is missing. Missing inertia,
        friction or compliance values are taken as zero; the compliance is
        ``Compliance`` or, when absent (ARES-G2/G3), ``Upper Compliance`` +
        ``Lower Compliance``. The friction is the HR/DHR ``Friction`` value; ARES
        headers have none (their ``Friction Enabled`` setting is read as
        ``geometry_friction_enabled``).

        Parameters
        ----------
        target : Measurement
            The measurement whose ``details`` hold the header constants.
        dataset : OneDimensionalCompositeDataset
            The raw time-domain dataset of the step.

        Returns
        -------
        dict
            ``K_stress``, ``K_strain``, ``I``, ``c`` and ``mu`` in SI units,
            plus ``valid`` (both geometry constants usable),
            ``missing`` (header constants taken as zero),
            ``strain_constant_source`` (``"recorded"`` or ``"header"``) and
            ``recorded_gap`` (median of the ``gap`` column, or NaN).
        """
        details = target.details
        parse = cls.parse_value_with_prefix

        def value(key: str) -> float:
            return parse(details.get(key)) if details.get(key) is not None else float("nan")

        stress_text = details.get("geometry_stress_constant")
        k_stress = parse(stress_text)
        if isinstance(stress_text, str) and "g.cm" in stress_text:
            k_stress /= _NM_PER_GCM

        columns = dict(zip(dataset.data_array_names, dataset.data_arrays))
        recorded = np.asarray(columns.get("strain constant", []), dtype=float)
        recorded = recorded[np.isfinite(recorded) & (recorded > 0)]
        if recorded.size:
            k_strain, source = float(np.median(recorded)), "recorded"
        else:
            k_strain, source = value("geometry_strain_constant"), "header"

        gap = np.asarray(columns.get("gap", []), dtype=float)
        gap = gap[np.isfinite(gap)]
        recorded_gap = float(np.median(gap)) if gap.size else float("nan")

        compliance = value("geometry_compliance")
        if not np.isfinite(compliance):
            parts = [value("geometry_upper_compliance"), value("geometry_lower_compliance")]
            parts = [x for x in parts if np.isfinite(x)]
            compliance = sum(parts) if parts else float("nan")
        friction = parse(details.get("geometry_friction"))
        terms = {
            "geometry_inertia": value("geometry_inertia"),
            "instrument_inertia": value("instrument_inertia"),
            "geometry_compliance": compliance,
            "geometry_friction": friction,
        }
        missing = [k for k, v in terms.items() if not np.isfinite(v)]
        terms = {k: (v if np.isfinite(v) else 0.0) for k, v in terms.items()}

        return {
            "K_stress": k_stress,
            "K_strain": k_strain,
            "I": terms["geometry_inertia"] + terms["instrument_inertia"],
            "c": terms["geometry_compliance"],
            "mu": terms["geometry_friction"],
            "valid": bool(np.isfinite(k_stress) and np.isfinite(k_strain))
            and k_stress > 0
            and k_strain > 0,
            "missing": missing,
            "strain_constant_source": source,
            "recorded_gap": recorded_gap,
        }

    def _compute_moduli(
        self,
        target: Any,
        dataset: Any,
        time: np.ndarray,
        strain: np.ndarray,
        stress: np.ndarray,
        fs: float,
        om1: float,
        om2: float,
    ) -> tuple[np.ndarray, ...]:
        """Run the stress- or strain-controlled analysis and record what was used.

        Returns the corrected moduli and, last, the uncorrected (raw) complex
        modulus. Strain control is corrected for compliance only (torque measured on the
        stationary transducer side). Stress control is corrected for inertia and friction,
        then compliance.
        """
        stress_controlled = self._is_stress_controlled(target)
        mode = "stress" if stress_controlled else "strain"
        k = self._correction_constants(target, dataset)
        if not stress_controlled:
            k["I"] = k["mu"] = 0.0
            k["missing"] = [m for m in k["missing"] if m == "geometry_compliance"]
        corrected = self.instrument_correction and k["valid"]
        if self.instrument_correction and not k["valid"]:
            log = _logger.warning if stress_controlled else _logger.info
            log(
                "%s-controlled analysis: stress/strain constants unavailable (K_stress=%r, "
                "K_strain=%r); moduli are not corrected.",
                mode.capitalize(),
                k["K_stress"],
                k["K_strain"],
            )
        elif corrected and k["missing"]:
            _logger.debug(
                "%s-controlled correction: %s not in the TRIOS header, taken as zero.",
                mode.capitalize(),
                ", ".join(k["missing"]),
            )
        if corrected:
            constants = (k["K_stress"], k["K_strain"], k["I"], k["c"], k["mu"])
        else:
            constants = (1.0, 1.0, 0.0, 0.0, 0.0)

        phase_delay_ms = self.phase_delay_ms if (stress_controlled and corrected) else 0.0
        if self.phase_delay_ms and not phase_delay_ms:
            _logger.info(
                "phase_delay_ms=%g ignored: it applies only to stress-controlled steps "
                "with instrument_correction=True.",
                self.phase_delay_ms,
            )

        if stress_controlled:
            result = self.moduli_owchirp_stress_controlled_corrected(
                time, strain, stress, fs, om1, om2, *constants, phase_delay=phase_delay_ms * 1e-3
            )
        else:
            result = self.moduli_owchirp_strain_controlled_corrected(
                strain, stress, fs, om1, om2, constants[0], constants[1], constants[3]
            )
        frequency, strain_ft, stress_ft, storage, loss, _, _ = result
        if corrected:
            identity = (1.0, 1.0, 0.0, 0.0, 0.0)
            if stress_controlled:
                raw = self.moduli_owchirp_stress_controlled_corrected(
                    time, strain, stress, fs, om1, om2, *identity
                )
            else:
                raw = self.moduli_owchirp_strain_controlled_corrected(
                    strain, stress, fs, om1, om2, 1.0, 1.0, 0.0
                )
            raw_modulus = raw[3] + 1j * raw[4]
        else:
            raw_modulus = storage + 1j * loss

        if stress_controlled and frequency.size:
            inertia_dominated = np.degrees(np.angle(raw_modulus)) % 360.0 > _RAW_PHASE_LIMIT_DEG
            if inertia_dominated.any():
                _logger.warning(
                    "%s: raw phase angle exceeds %.0f° (inertia dominated) above %.3g rad/s; "
                    "corrected moduli there are unreliable (Hudson-Kershaw et al. 2024).",
                    target.conditions.get("method", "OWChirp step"),
                    _RAW_PHASE_LIMIT_DEG,
                    frequency[inertia_dominated].min(),
                )

        compliance_j = constants[3] * constants[1] / constants[0] if corrected else 0.0
        g_max = 1 / compliance_j if compliance_j > 0 else float("inf")
        if np.isfinite(g_max) and frequency.size:
            measured = 1 / (1 / (storage + 1j * loss) + compliance_j)
            beyond = np.maximum(measured.real, measured.imag) > _G_MAX_FRACTION * g_max
            if beyond.any():
                _logger.warning(
                    "%s: measured moduli exceed %.0f%% of G_max = %.3g Pa at %d of %d "
                    "frequencies (%.3g-%.3g rad/s); the compliance correction is "
                    "necessary there (Hossain et al. 2025).",
                    target.conditions.get("method", "OWChirp step"),
                    100 * _G_MAX_FRACTION,
                    g_max,
                    int(beyond.sum()),
                    beyond.size,
                    frequency[beyond].min(),
                    frequency[beyond].max(),
                )

        target.add_detail("control_mode", mode)
        target.add_detail("instrument_correction", corrected)
        target.add_detail("strain_constant", k["K_strain"])
        target.add_detail("strain_constant_source", k["strain_constant_source"])
        target.add_detail("recorded_gap", k["recorded_gap"])
        target.add_detail(
            "correction_constants",
            dict(zip(("K_stress", "K_strain", "I", "c", "mu"), constants)) if corrected else None,
        )
        target.add_detail("correction_constants_missing", k["missing"] if corrected else None)
        target.add_detail("instrument_compliance", compliance_j if corrected else None)
        target.add_detail("G_max", g_max if corrected else None)
        target.add_detail("phase_delay_ms", phase_delay_ms)
        target.add_detail(
            "inertia_coefficient", constants[2] * constants[0] / constants[1] if corrected else 0.0
        )
        return frequency, strain_ft, stress_ft, storage, loss, storage + 1j * loss, raw_modulus

    def _apply(self, target: Any, **kwargs: Any) -> Any:
        """Analyse Arbitrary Wave and Frequency Chirp steps; return others unchanged."""
        method_raw = target.conditions.get("method", "")
        m = _canonicalise_method(method_raw)

        if "arbitrary wave" in m:
            return self._apply_arbitrary_wave(target, method_raw=method_raw)
        if "frequency chirp" in m:
            return self._apply_frequency_chirp(target)

        return target

    # ------------------------------------------------------------------
    # Arbitrary Wave path
    # ------------------------------------------------------------------

    def _apply_arbitrary_wave(self, target: Any, method_raw: str) -> Any:
        """Analyse an Arbitrary Wave step using the wave definition in ``details``."""
        method_key = method_raw.split("\t")[-1].replace(" Repeat", "").strip()
        if method_key not in target.details and "Arbitrary Wave - 1" in target.details:
            # Repeated steps without their own definition reuse the first one.
            method_key = "Arbitrary Wave - 1"

        if method_key not in target.details:
            serial = target.details.get("instrument_serial_number")
            raise ValueError(
                f"OWChirpAnalysis: Arbitrary Wave metadata for step "
                f"{method_key!r} was not extracted by the reader.  This "
                f"usually means the instrument serial number is missing or "
                f"unrecognised (got {serial!r}); supported prefixes are "
                f"5343/5332/5333 (HR/DHR), 4020/4010 (ARES-G2), 4060 "
                f"(ARES-G3) and 0850 (Discovery HR).  Non-OWChirp "
                f"measurements are unaffected by this."
            )
        wave_data = target.details[method_key]

        strain_applied = wave_data["wave 2"]["coef"][0]
        (
            waiting_time,
            oscillation_period,
            tapering_parameter,
            initial_frequency,
            final_frequency,
        ) = self.calculate_wave_parameters(wave_data)

        sampling_frequency = wave_data["rate (pts/s)"]
        original_dataset = target.datasets[0]

        time, strain, stress, _ = self.prepare_owchirp_data(
            original_dataset,
            "step time",
            "strain",
            "stress",
            "temperature",
            self.cutoff_points,
        )
        strain_filtered, filter_used_strain = self.select_best_filter_method(
            waiting_time,
            time,
            strain,
            criterion=self.filter_criterion,
        )
        stress_filtered, filter_used_stress = self.select_best_filter_method(
            waiting_time,
            time,
            stress,
            criterion=self.filter_criterion,
        )

        if self.owchirp_waiting_time == "before_signal":
            mask = time > waiting_time
        elif self.owchirp_waiting_time == "after_signal":
            signal_end_time = oscillation_period
            signal_start_time = time[0] + 0.1
            mask = (time > signal_start_time) & (time < signal_end_time)
        else:
            mask = slice(None)

        strain_rate = np.gradient(strain_filtered, time)

        (
            frequency_radians,
            fourier_transform_strain,
            fourier_transform_stress,
            storage_modulus,
            loss_modulus,
            complex_modulus,
            raw_modulus,
        ) = self._compute_moduli(
            target,
            original_dataset,
            time[mask],
            strain_filtered[mask],
            stress_filtered[mask],
            sampling_frequency,
            initial_frequency,
            final_frequency,
        )
        if target.details["control_mode"] == "stress":
            leading_wait = wave_data["wave 1"]["coef"] == [0.0]
            self._check_stress_controlled_protocol(
                target,
                method_key,
                time,
                strain_rate[mask],
                (waiting_time if leading_wait else 0.0) + oscillation_period,
                oscillation_period,
                final_frequency,
            )

        target.datasets = self._build_output_datasets(
            original_dataset,
            time,
            strain_filtered,
            stress_filtered,
            strain_rate,
            frequency_radians,
            fourier_transform_strain,
            fourier_transform_stress,
            storage_modulus,
            loss_modulus,
            complex_modulus,
            raw_modulus,
        )

        target.add_detail("strain_applied", strain_applied)
        target.add_detail("waiting_time", waiting_time)
        target.add_detail("tapering_parameter", tapering_parameter)
        target.add_detail("filter_used_strain", filter_used_strain)
        target.add_detail("filter_used_stress", filter_used_stress)
        target.add_detail("initial_frequency", initial_frequency)
        target.add_detail("final_frequency", final_frequency)
        target.add_detail("oscillation_period", oscillation_period)
        target.add_detail("sampling_frequency", sampling_frequency)

        return target

    @staticmethod
    def _check_stress_controlled_protocol(
        target: Any,
        step: str,
        time: np.ndarray,
        strain_rate_window: np.ndarray,
        chirp_end: float,
        oscillation_period: float,
        final_frequency: float,
    ) -> None:
        r"""Record and log the σOWCh protocol checks of Hudson-Kershaw et al. (2024).

        ``post_chirp_rest`` is the record length after the chirp (s);
        ``end_strain_rate_ratio`` is the final |strain rate| relative to its
        maximum (a moving sample at the end of the record gives truncation
        ripples); ``oversampling_ratio`` is
        :math:`R = \pi N/(\omega_{2}(T + t_{rest}))` for the
        :math:`N = 1024`-point arbitrary-wave look-up table.
        """
        post_chirp_rest = max(float(time[-1] - chirp_end), 0.0)
        rate = np.abs(strain_rate_window)
        end_rate_ratio = float(rate[-1] / rate.max()) if rate.size and rate.max() > 0 else 0.0
        if end_rate_ratio > _END_STRAIN_RATE_LIMIT:
            _logger.warning(
                "%s: the strain is still moving at the end of the record "
                "(|dγ/dt| = %.1f %% of its maximum, post-chirp rest %.2f s). Add a "
                "zero-stress rest of about 1 s after the chirp to avoid truncation ripples.",
                step,
                100 * end_rate_ratio,
                post_chirp_rest,
            )

        oversampling_ratio = float(
            np.pi
            * _DHR_LOOKUP_TABLE_SIZE
            / (final_frequency * (oscillation_period + post_chirp_rest))
        )
        if oversampling_ratio < _MIN_OVERSAMPLING_RATIO:
            _logger.info(
                "%s: wave look-up-table oversampling ratio R = %.2f < %.0f; consider a "
                "shorter chirp or a lower final frequency.",
                step,
                oversampling_ratio,
                _MIN_OVERSAMPLING_RATIO,
            )

        target.add_detail("post_chirp_rest", post_chirp_rest)
        target.add_detail("end_strain_rate_ratio", end_rate_ratio)
        target.add_detail("oversampling_ratio", oversampling_ratio)

    @staticmethod
    def _build_output_datasets(
        raw_dataset: Any,
        time: np.ndarray,
        strain: np.ndarray,
        stress: np.ndarray,
        strain_rate: np.ndarray,
        frequency_radians: np.ndarray,
        fourier_transform_strain: np.ndarray,
        fourier_transform_stress: np.ndarray,
        storage_modulus: np.ndarray,
        loss_modulus: np.ndarray,
        complex_modulus: np.ndarray,
        raw_modulus: np.ndarray,
    ) -> list[Any]:
        """Build the frequency-domain dataset and the raw + baseline-corrected time dataset."""
        raw_phase_angle = np.degrees(np.angle(raw_modulus)) % 360.0
        complex_viscosity = np.sqrt(storage_modulus**2 + loss_modulus**2) / frequency_radians

        dataset_fourier_space = one_d_composite_dataset.OneDimensionalCompositeDataset(
            data_arrays=[
                frequency_radians,
                fourier_transform_strain,
                fourier_transform_stress,
                storage_modulus,
                loss_modulus,
                np.abs(complex_modulus),
                frequency_radians / (2 * np.pi),
                loss_modulus / storage_modulus,
                complex_viscosity,
                raw_modulus.real,
                raw_modulus.imag,
                raw_phase_angle,
            ],
            data_array_names=[
                "angular frequency",
                "fourier_transform_strain",
                "fourier_transform_stress",
                "storage modulus",
                "loss modulus",
                "complex modulus",
                "frequency_hz",
                "tan(delta)",
                "complex viscosity",
                "raw storage modulus",
                "raw loss modulus",
                "raw phase angle",
            ],
            data_array_units=[
                "rad/s",
                "a.u.",
                "a.u.",
                "Pa",
                "Pa",
                "Pa",
                "Hz",
                "",
                "Pa s",
                "Pa",
                "Pa",
                "°",
            ],
            default_independent_name="angular frequency",
            default_dependent_name="storage modulus",
            source="Dataset in frequency space",
        )

        dataset_time_space = one_d_composite_dataset.OneDimensionalCompositeDataset(
            data_arrays=[time, strain, stress, strain_rate],
            data_array_names=[
                "adjusted time",
                "adjusted strain",
                "adjusted stress",
                "adjusted strain rate",
            ],
            data_array_units=["s", "a.u.", "Pa", "1/s"],
            default_independent_name="adjusted time",
            default_dependent_name="adjusted stress",
            source="Dataset in time space",
        )

        combined_dataset = one_d_composite_dataset.OneDimensionalCompositeDataset.from_datasets(
            [raw_dataset, dataset_time_space]
        )
        return [dataset_fourier_space, combined_dataset]

    # ------------------------------------------------------------------
    # Frequency Chirp path
    # ------------------------------------------------------------------

    def _apply_frequency_chirp(self, target: Any) -> Any:
        """Analyse a Frequency Chirp step using the parameters in ``details``."""
        params = self._extract_frequency_chirp_params(target.details)

        waiting_time = params["waiting_time"]
        oscillation_period = params["oscillation_period"]
        initial_frequency = params["initial_frequency"]
        final_frequency = params["final_frequency"]
        tapering_parameter = params["tapering_parameter"] / 100
        sampling_frequency = params["sampling_frequency"]

        original_dataset = target.datasets[0]
        time, strain, stress, _ = self.prepare_owchirp_data(
            original_dataset,
            "step time",
            "strain",
            "stress",
            "temperature",
            self.cutoff_points,
        )
        if not np.isfinite(sampling_frequency):
            sampling_frequency = float(round(1 / np.median(np.diff(time))))
        strain_filtered, filter_used_strain = self.select_best_filter_method(
            waiting_time,
            time,
            strain,
            criterion=self.filter_criterion,
        )
        stress_filtered, filter_used_stress = self.select_best_filter_method(
            waiting_time,
            time,
            stress,
            criterion=self.filter_criterion,
        )

        chirp_start = waiting_time
        chirp_end = oscillation_period

        if self.owchirp_waiting_time == "before_signal":
            mask = time > chirp_start
        elif self.owchirp_waiting_time == "after_signal":
            mask = (time > chirp_start + 1e-1) & (time < chirp_end)
        elif self.owchirp_waiting_time == "inside_signal":
            mask = (time > chirp_start) & (time < chirp_end)
        elif self.owchirp_waiting_time == "before_and_after":
            mask = (time <= chirp_start) | (time >= chirp_end)
        else:  # 'all_signal'
            mask = slice(None)

        strain_rate = np.gradient(strain_filtered, time)

        (
            frequency_radians,
            fourier_transform_strain,
            fourier_transform_stress,
            storage_modulus,
            loss_modulus,
            complex_modulus,
            raw_modulus,
        ) = self._compute_moduli(
            target,
            original_dataset,
            time[mask],
            strain_filtered[mask],
            stress_filtered[mask],
            sampling_frequency,
            initial_frequency,
            final_frequency,
        )

        target.datasets = self._build_output_datasets(
            original_dataset,
            time,
            strain_filtered,
            stress_filtered,
            strain_rate,
            frequency_radians,
            fourier_transform_strain,
            fourier_transform_stress,
            storage_modulus,
            loss_modulus,
            complex_modulus,
            raw_modulus,
        )

        target.add_detail("waiting_time", waiting_time)
        target.add_detail("tapering_parameter", tapering_parameter)
        target.add_detail("initial_frequency", initial_frequency)
        target.add_detail("final_frequency", final_frequency)
        target.add_detail("oscillation_period", oscillation_period)
        target.add_detail("sampling_frequency", sampling_frequency)
        target.add_detail("filter_used_strain", filter_used_strain)
        target.add_detail("filter_used_stress", filter_used_stress)

        return target
