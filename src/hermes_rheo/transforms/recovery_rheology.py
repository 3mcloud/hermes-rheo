r"""
Recovery rheology transform.

Recovery rheology decomposes the total shear strain of a viscoelastic
material into a **recoverable** (elastic) part and an **unrecoverable**
(viscous / plastic) part,

.. math:: \gamma(t) = \gamma_{rec}(t) + \gamma_{unrec}(t).

The recoverable strain is measured directly from the material's
perspective: a strain- or stress-controlled deformation is applied and,
after a prescribed time, the shear stress is set to zero, allowing the material to
recover to its equilibrium state at the time of interest. Each component
defines its own material function. For step-function recovery, these are the
recoverable modulus :math:`G_{rec} = \sigma / \gamma_{rec}`, the inverse of
the steady-state (recoverable) compliance, and the flow viscosity
:math:`\eta_{flow} = \sigma / \dot\gamma_{unrec}` [2]_ [4]_. For oscillatory
recovery, the material functions are the decomposed moduli
:math:`G'_{solid}`, :math:`G''_{solid}` and :math:`G''_{fluid}`. Similar to
the traditional dynamic moduli :math:`G'` and :math:`G''`, in which
:math:`G'` represents the total energy stored per cycle and :math:`G''` the
total energy dissipated per cycle [5]_, the decomposed moduli have their own
time-averaged energetic definitions. Instead of looking at the deformation in
a total representation described by the dynamic moduli, the decomposition of
strain allows experimentalists to decompose the energy exchange into more
detailed representations of energy storage and dissipation due to
viscoelastic solid-like (:math:`G'_{solid}`, :math:`G''_{solid}`) and
fluid-like (:math:`G''_{fluid}`) contributions [1]_ [3]_.
The transform supports two protocols and returns piblin datasets: a
:class:`RecoveryRheologyMeasurementSet` whose measurements hold the computed
curves and whose ``details`` hold the parameters and scalar results.

Symbols
-------
:math:`t` time [s]; :math:`\omega` angular frequency [rad/s];
:math:`\gamma` shear strain [-]; :math:`\dot\gamma` shear rate [1/s];
:math:`\sigma` shear stress [Pa]; :math:`G'`, :math:`G''` storage and loss
moduli [Pa]; :math:`t_{exp}` duration of the deformation [s];
:math:`t_{rec}` recovery time [s]. Subscripts: tot (total), rec (recoverable),
unrec (unrecoverable), solid (= rec), fluid (= unrec), FT (Fourier
transform of the stress response).

Oscillatory method (oscillatory recovery, OCR)
----------------------------------------------
The derivations follow Donley et al. [3]_.

Recovery tests interrupt an oscillation of amplitude :math:`\gamma_0` and
angular frequency :math:`\omega` at different points of the cycle, after
ensuring steady alternance.

1. Consecutive measurements are paired as forward (:math:`\gamma_0^{[+]}`)
   and reverse (:math:`\gamma_0^{[-]}`) runs with input positive and
   negative strain amplitude and the same experimental duration: (1, 2),
   (3, 4), ... An unpaired last measurement is used alone.
2. The sign-corrected responses of a pair are averaged as (A - B) / 2,
   where A is the forward and B the reverse raw data, which removes
   potential material drift and directional artifacts: the response that is
   odd in strain is kept and drift that does not change sign cancels. The result is centred on the mean of the final oscillation
   interval.
3. The averaged stress response is converted into the frequency-domain
   moduli :math:`G'_{FT}` and :math:`G''_{FT}` by a Fourier transform (FFT,
   harmonic bin ``n_osc``).
4. A closed half-period loop is built from the paired strain, recoverable
   strain and stress. The half-cycle period is mirrored
   (:math:`x(t + \pi/\omega) = -x(t)`), owing to the prior confirmation of
   steady alternance through the application of sinusoidal oscillation, to
   complete the cycle and calculate the decomposed moduli. After periodic
   differentiation, the cycle-averaged energies give the traditional
   dynamic moduli :math:`G'_{tot}` and :math:`G''_{tot}`, determined from
   the total strain [5]_, and the decomposed
   moduli :math:`G'_{solid} = G'_{rec}`, :math:`G''_{solid} = G''_{rec}`
   and :math:`G''_{fluid} = G''_{unrec}`, determined from the recoverable
   (elastic) and unrecoverable (fluid) contributions. With
   :math:`\gamma_0` the total-strain amplitude and :math:`\langle\cdot\rangle`
   the average over one period, :math:`G'_x = 2 \langle \gamma_x \sigma
   \rangle / \gamma_0^2` and :math:`G''_x = 2 \langle \dot\gamma_x \sigma
   \rangle / (\omega \gamma_0^2)` for :math:`x` in {tot, solid, fluid}
   [1]_ [6]_.
   :math:`G'_{solid}` measures solid-like energy storage, :math:`G''_{solid}`
   returns solid-like dissipation and :math:`G''_{fluid}` gives fluid-like
   dissipation. The total moduli reproduce the values determined from
   Fourier analysis, :math:`G'_{FT}` and :math:`G''_{FT}`.
5. The transient total, recoverable and unrecoverable strains give the
   traditional and recovery Lissajous curves.

Step-function method
--------------------
Each step is a strain- or stress-controlled deformation of duration
:math:`t_{exp}` followed by a stress-controlled (zero-stress) recovery step.
Iterating :math:`t_{exp}` maps the recoverable and unrecoverable responses
and their rates throughout the experimental period, which give
:math:`G_{rec}(t) = \sigma(t) / \gamma_{rec}(t)` and
:math:`\eta_{flow}(t) = \sigma(t) / \dot\gamma_{unrec}(t)` [2]_ [4]_. Step
strain, creep and start-up shear differ only in the controlled variable.

1. Strain- or stress-controlled deformation blocks (non-zero stress) are
   identified in a stepwise measurement and classified as positive or
   negative steps.
2. Positive and negative blocks of the same duration are averaged to obtain
   total, unrecoverable and recoverable strain and strain rates as a
   function of the experimental time of the input deformation; a duration
   measured in one direction only is used alone. The recoverable strain of a
   step is :math:`\gamma_{rec} = \gamma_{tot} - \gamma_{unrec}`, where
   :math:`\gamma_{unrec}` is the strain left after recovery at zero stress.
   During recovery,
   :math:`\gamma_{rec}(t_{rec}) = \gamma(t_{exp}) - \gamma(t_{exp} + t_{rec})`.

References
----------
.. [1] Lee, J. C.-W., Weigandt, K. M., Kelley, E. G. and Rogers, S. A.
   (2019). Structure-Property Relationships via Recovery Rheology in
   Viscoelastic Materials. Physical Review Letters 122, 248003.
   doi:10.1103/PhysRevLett.122.248003.
.. [2] Singh, P. K., Lee, J. C.-W., Patankar, K. A. and Rogers, S. A.
   (2021). Revisiting the basis of transient rheological material functions:
   Insights from recoverable strain measurements. Journal of Rheology 65(2),
   129-144.
.. [3] Donley, G. J., Singh, P. K., Shetty, A. and Rogers, S. A. (2020).
   Elucidating the G'' overshoot in soft materials with a yield transition
   via a time-resolved experimental strain decomposition. Proceedings of the
   National Academy of Sciences 117(36), 21945-21952.
.. [4] Shi, J. and Rogers, S. A. (2023). The benefits of a formalism built
   on recovery: Theory, experiments, and modeling. Journal of Non-Newtonian
   Fluid Mechanics 321, 105113. doi:10.1016/j.jnnfm.2023.105113.
.. [5] Tschoegl, N. W. (1989). The Phenomenological Theory of Linear
   Viscoelastic Behavior. Springer, Berlin. doi:10.1007/978-3-642-73602-5.
.. [6] Burgeson, E. M. and Rogers, S. A. (2024). The mathematics of
   oscillatory recovery rheology with applications to experiments, the
   Cox-Merz rules, and the nonlinear modeling of common amplitude sweep
   behaviors. Rheologica Acta 63, 423-442. doi:10.1007/s00397-024-01448-w.

Examples
--------
>>> from hermes_rheo.transforms.recovery_rheology import RecoveryRheology
>>> out = RecoveryRheology(method="oscillatory")(experiment)  # doctest: +SKIP
>>> out.measurements[0].details["energy_storage_modulus_recoverable"]  # doctest: +SKIP
"""

from __future__ import annotations

import math
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import piblin.data.data_collections.experiment_set as experiment_set
import piblin.data.datasets.abc.split_datasets.one_dimensional_composite_dataset as one_d_composite_dataset
from piblin.data import Measurement, MeasurementSet
from piblin.transform.abc.measurement_set_transform import MeasurementSetTransform

from hermes_rheo.visualization import style


def _drop_invalid(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Drop rows where any array is not finite, e.g. points flagged invalid."""
    keep = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    return tuple(a[keep] for a in arrays)


def _average_by_duration(
    arr_pos: np.ndarray, arr_neg: np.ndarray, rtol: float = 0.05
) -> np.ndarray:
    """Average positive and negative step blocks that have the same duration.

    Blocks are grouped by step duration (column 1) within ``rtol``, so a
    pair is never formed from steps of different length, even if a step was
    repeated or recorded with a different duration. Within a group, each
    direction is averaged first and the directions are then averaged, so a
    direction with an extra repeat does not dominate. A duration measured in
    one direction only is kept on its own.

    Returns
    -------
    numpy.ndarray
        Columns ``[time, total strain, stress, recovery time, unrecoverable
        strain, recoverable strain]``, one row per duration, sorted by time.
    """
    rows = [r for r in (*arr_pos, *arr_neg) if np.isfinite(r[1])]
    rows.sort(key=lambda r: r[1])
    groups: list[list[np.ndarray]] = []
    for r in rows:
        if groups and abs(r[1] - groups[-1][0][1]) <= rtol * abs(groups[-1][0][1]):
            groups[-1].append(r)
        else:
            groups.append([r])

    out = np.full((len(groups), 6), np.nan, dtype=float)
    for j, group in enumerate(groups):
        by_sign = [np.array([r for r in group if np.sign(r[0]) == sgn]) for sgn in (1, -1)]
        means = [np.nanmean(np.abs(g[:, [1, 2, 3, 4, 5]]), axis=0) for g in by_sign if g.size]
        t, tot_strain, tot_stress, rec_time, unrec_strain = np.nanmean(means, axis=0)
        out[j] = [t, tot_strain, tot_stress, rec_time, unrec_strain, tot_strain - unrec_strain]
    return out


def _step_strain_rates(step_data: np.ndarray) -> np.ndarray:
    """Total, unrecoverable and recoverable strain rates versus experimental time.

    The strains of the pair-averaged step results (columns 1, 4 and 5 of the
    output of `_average_by_duration`) are differentiated with respect to the
    experimental time (column 0) with second-order finite differences.

    Returns
    -------
    numpy.ndarray
        Columns ``[total rate, unrecoverable rate, recoverable rate]`` [1/s],
        one row per step duration; NaN if fewer than two durations are
        available.
    """
    t = step_data[:, 0]
    if t.size < 2:
        return np.full((t.size, 3), np.nan)
    return np.column_stack([np.gradient(step_data[:, col], t) for col in (1, 4, 5)])


def _find_step_columns(names_lower: list[str]) -> tuple[int | None, int | None, int | None]:
    """Return indices of the time, strain and stress columns (None if absent)."""

    def _find(candidates):
        for c in candidates:
            for i, n in enumerate(names_lower):
                if c == n:
                    return i
        return None

    return (
        _find(["time", "step time", "interval time", "average time"]),
        _find(["strain", "shear strain", "strain (step)"]),
        _find(["stress", "shear stress", "stress (step)"]),
    )


@dataclass
class RecoveryRheologyResult:
    """
    Array-level container for the outputs of a recovery-rheology analysis.

    Attributes
    ----------
    method : str
        "oscillatory" or "step".
    recov_anal_data : numpy.ndarray
        Pair-averaged data. Oscillatory: columns ``[t, gamma_tot, gamma_unrec,
        gamma_rec, sigma]`` (s, -, -, -, Pa). Step: columns ``[t,
        gamma_tot, sigma_tot, t_rec, gamma_unrec, gamma_rec, rate_tot,
        rate_unrec, rate_rec]`` (s, -, Pa, s, -, -, 1/s, 1/s, 1/s), where the
        rates are derivatives of the strains with respect to the experimental
        time ``t``.
    pair_indices : numpy.ndarray
        Index of each forward/reverse pair (oscillatory) or step pair (step).
    mod_fft : numpy.ndarray or None
        ``[G'_FT, G''_FT]`` in Pa from the Fourier transform of the paired
        stress response (oscillatory).
    amplitudes : numpy.ndarray or None
        Maximum absolute value of total/unrecoverable/recoverable strain
        [-], their rates [1/s] and the stress [Pa] over the loop (7 values).
    trad_mod : numpy.ndarray or None
        Energy-based moduli [Pa] normalised by the total-strain amplitude:
        ``[G'_tot, G'_unrec, G'_rec, G''_tot, G''_unrec, G''_rec]``.
    raw_mod : numpy.ndarray or None
        The same six moduli [Pa], each normalised by the amplitude of its own
        strain.
    decomp_waveform : numpy.ndarray or None
        Closed decomposition loop with columns ``[t, gamma_tot, gamma_unrec,
        gamma_rec, rate_tot, rate_unrec, rate_rec, sigma]`` (s, -, -, -, 1/s,
        1/s, 1/s, Pa).
    omega : float or None
        Angular frequency [rad/s].
    metadata : dict or None
        Additional scalars and, for step data, the transient curves.
    """

    method: str
    recov_anal_data: np.ndarray
    pair_indices: np.ndarray
    mod_fft: np.ndarray | None = None
    amplitudes: np.ndarray | None = None
    trad_mod: np.ndarray | None = None
    raw_mod: np.ndarray | None = None
    decomp_waveform: np.ndarray | None = None
    omega: float | None = None
    metadata: dict[str, Any] | None = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return all fields as a dict (``metadata`` is ``{}`` if None)."""
        return {
            "method": self.method,
            "recov_anal_data": self.recov_anal_data,
            "pair_indices": self.pair_indices,
            "mod_fft": self.mod_fft,
            "amplitudes": self.amplitudes,
            "trad_mod": self.trad_mod,
            "raw_mod": self.raw_mod,
            "decomp_waveform": self.decomp_waveform,
            "omega": self.omega,
            "metadata": self.metadata or {},
        }

    def to_excel(self, path: str) -> str:
        """
        Write transient data and moduli to an Excel file.

        Sheets: "transient data" (oscillatory), "moduli" (oscillatory) and
        "step_results" (step).

        Parameters
        ----------
        path : str
            Output file path (.xlsx).

        Returns
        -------
        str
            Path written.
        """
        sheets: dict[str, pd.DataFrame] = {}

        if self.decomp_waveform is not None:
            sheets["transient data"] = pd.DataFrame(
                {
                    "t": self.decomp_waveform[:, 0],
                    "total_strain": self.decomp_waveform[:, 1],
                    "unrec_strain": self.decomp_waveform[:, 2],
                    "rec_strain": self.decomp_waveform[:, 3],
                    "total_rate": self.decomp_waveform[:, 4],
                    "unrec_rate": self.decomp_waveform[:, 5],
                    "rec_rate": self.decomp_waveform[:, 6],
                    "stress": self.decomp_waveform[:, 7],
                }
            )

        if self.mod_fft is not None and self.trad_mod is not None:
            # mod_fft is the windowed average [G'_FT, G''_FT]
            if self.mod_fft.ndim == 1:
                Gp_FT = float(self.mod_fft[0])
                Gpp_FT = float(self.mod_fft[1])
            else:
                Gp_FT = float(np.nanmean(self.mod_fft[:, 0]))
                Gpp_FT = float(np.nanmean(self.mod_fft[:, 1]))

            trad = self.trad_mod
            raw = self.raw_mod
            amp = self.amplitudes
            meta = self.metadata or {}

            row: dict[str, float] = {
                "G'_FT": Gp_FT,
                "G''_FT": Gpp_FT,
                # Energy-based moduli, normalised by total-strain amplitude
                "trad_G'_tot": float(trad[0]),
                "trad_G'_unrec": float(trad[1]),
                "trad_G'_rec": float(trad[2]),
                "trad_G''_tot": float(trad[3]),
                "trad_G''_unrec": float(trad[4]),
                "trad_G''_rec": float(trad[5]),
                # Raw moduli, each component normalised by its own amplitude
                "raw_G'_tot": float(raw[0]),
                "raw_G'_unrec": float(raw[1]),
                "raw_G'_rec": float(raw[2]),
                "raw_G''_tot": float(raw[3]),
                "raw_G''_unrec": float(raw[4]),
                "raw_G''_rec": float(raw[5]),
                "amp_total_strain": float(amp[0]),
                "amp_unrec_strain": float(amp[1]),
                "amp_rec_strain": float(amp[2]),
                "amp_total_rate": float(amp[3]),
                "amp_unrec_rate": float(amp[4]),
                "amp_rec_rate": float(amp[5]),
                "amp_stress": float(amp[6]),
                "n_halfp_auto": meta.get("n_halfp_auto", np.nan),
                "n_halfp_est": meta.get("n_halfp_est", np.nan),
                "n_use_auto": meta.get("n_use_auto", np.nan),
                "join_score": meta.get("join_score", np.nan),
                "dt_auto": meta.get("dt_auto", np.nan),
            }

            sheets["moduli"] = pd.DataFrame([row])

        if self.method == "step":
            sheets["step_results"] = pd.DataFrame(
                self.recov_anal_data,
                columns=[
                    "time",
                    "total_strain",
                    "total_stress",
                    "rec_time",
                    "unrec_strain",
                    "rec_strain",
                    "total_rate",
                    "unrec_rate",
                    "rec_rate",
                ],
            )

        try:
            with pd.ExcelWriter(path, engine="xlsxwriter") as xw:
                for name, df in sheets.items():
                    df.to_excel(xw, sheet_name=name, index=False)
        except Exception:
            with pd.ExcelWriter(path, engine="openpyxl") as xw:
                for name, df in sheets.items():
                    df.to_excel(xw, sheet_name=name, index=False)

        return path

    def plot_lissajous(self, figsize=style.FIGSIZE):
        """
        Plot stress versus total, recoverable, and unrecoverable responses.

        Produces three figures with forward and reverse half-periods. The
        unrecoverable plot uses strain rate instead of strain.

        Parameters
        ----------
        figsize : tuple of float, default ``style.FIGSIZE``
            Size of each figure.

        Returns
        -------
        figs : list of matplotlib.figure.Figure
        axes : list of matplotlib.axes.Axes

        Raises
        ------
        ValueError
            If no decomposition waveform is available (step results).
        """
        if self.decomp_waveform is None:
            raise ValueError(
                "No decomposition waveform available. "
                "plot_lissajous() is only valid for method='oscillatory'. "
                "For step-function results use plot_step_results() instead."
            )

        decomp = self.decomp_waveform
        n_halfp = (decomp.shape[0] - 1) // 2
        f_idx = np.arange(0, n_halfp + 1)
        r_idx = np.arange(n_halfp, min(2 * n_halfp + 1, decomp.shape[0]))

        titles = [
            "Stress vs total strain",
            "Stress vs unrecoverable strain rate",
            "Stress vs recoverable strain",
        ]
        labels = [
            ("Total (forward)", "Total (reverse)"),
            ("Unrecoverable (forward)", "Unrecoverable (reverse)"),
            ("Recoverable (forward)", "Recoverable (reverse)"),
        ]
        cols = [1, 5, 3]
        xlabels = ["Total strain [-]", "Unrecoverable strain rate [1/s]", "Recoverable strain [-]"]
        color_pairs = [("C0", "C1"), ("C2", "C3"), ("C4", "C5")]

        figs, axes = [], []
        for col, xlabel, title, (lf, lr), (cf, cr) in zip(
            cols, xlabels, titles, labels, color_pairs
        ):
            fig, ax = plt.subplots(figsize=figsize)
            ax.plot(decomp[f_idx, col], decomp[f_idx, 7], lw=style.LINEWIDTH, color=cf, label=lf)
            ax.plot(decomp[r_idx, col], decomp[r_idx, 7], lw=style.LINEWIDTH, color=cr, label=lr)
            _style_recovery_axes(ax, xlabel, "Stress [Pa]", title)
            fig.tight_layout()
            figs.append(fig)
            axes.append(ax)

        return figs, axes

    def plot_step_results(self, figsize=style.FIGSIZE, quantity="strain"):
        """
        Plot total, unrecoverable and recoverable strain (or strain rate) versus experimental time.

        Parameters
        ----------
        figsize : tuple of float, default ``style.FIGSIZE``
            Figure size.
        quantity : {"strain", "rate"}, default "strain"
            Plot the strains or their rates with respect to experimental time.

        Returns
        -------
        fig : matplotlib.figure.Figure
        ax : matplotlib.axes.Axes
        """
        if self.method != "step":
            raise ValueError("plot_step_results is only for method='step'.")
        if quantity not in ("strain", "rate"):
            raise ValueError(f"quantity must be 'strain' or 'rate', got {quantity!r}.")
        data = self.recov_anal_data
        t = data[:, 0]
        if quantity == "strain":
            cols, name, unit = (4, 5, 1), "strain", "[-]"
        else:
            cols, name, unit = (7, 8, 6), "strain rate", "[1/s]"

        fig, ax = plt.subplots(figsize=figsize)
        line = {"lw": style.LINEWIDTH, "ms": style.MARKERSIZE}
        ax.plot(t, data[:, cols[0]], "o-", color="C0", label=f"Unrecoverable {name}", **line)
        ax.plot(t, data[:, cols[1]], "s-", color="C1", label=f"Recoverable {name}", **line)
        ax.plot(t, data[:, cols[2]], "^--", color="C2", alpha=0.5, label=f"Total {name}", **line)
        _style_recovery_axes(
            ax,
            "Experimental time [s]",
            f"{name.capitalize()} {unit}",
            f"Step-function recovery: {name} vs experimental time",
        )
        fig.tight_layout()
        return fig, ax

    def plot_transient(self, figsize=style.FIGSIZE, direction="both", logx=True):
        r"""
        Plot transient recovered strain versus recovery time.

        Shows how much strain has been recovered as a function of recovery
        time for each stepwise deformation,
        :math:`\gamma_{rec}(t_{rec}) = \gamma(t_{exp}) - \gamma(t_{exp} + t_{rec})`, where
        :math:`t_{exp}` is the end of the deformation and :math:`t_{rec}` the
        recovery time measured from it. It starts at 0 and approaches the
        recoverable strain of the step, so the instantaneous recoil before
        the first recovery point is included. Curves are coloured by
        deformation duration (colour bar); solid and dashed lines are the
        positive and negative steps.

        Parameters
        ----------
        figsize : tuple of float, default ``style.FIGSIZE``
            Figure size.
        direction : {"pos", "neg", "both"}, default "both"
            Step directions to include.
        logx : bool, default True
            Use a logarithmic x-axis.

        Returns
        -------
        fig : matplotlib.figure.Figure
        ax : matplotlib.axes.Axes

        Raises
        ------
        ValueError
            If the result is not a step result or has no transient curves.
        """
        if self.method != "step":
            raise ValueError("plot_transient is only for method='step'.")

        meta = self.metadata or {}
        curves = meta.get("transient_curves", [])
        if not curves:
            raise ValueError(
                "No transient curve data available. "
                "This data is only collected for RheoCompass step-function "
                "files via the merged extraction path."
            )

        if direction == "pos":
            curves = [c for c in curves if c["sign"] > 0]
        elif direction == "neg":
            curves = [c for c in curves if c["sign"] < 0]

        fig, ax = plt.subplots(figsize=figsize)

        cmap = plt.cm.viridis
        all_creep_durations = []
        for c in curves:
            if c["rec_time"].size > 0:
                ct = c["creep_time"][-1] - c["creep_time"][0] if c["creep_time"].size > 1 else 0
                all_creep_durations.append(ct)

        if not all_creep_durations:
            raise ValueError("No recovery transient data with finite length.")

        t_min = min(all_creep_durations)
        t_max = max(all_creep_durations)
        if t_max == t_min:
            t_max = t_min + 1.0

        for c in curves:
            rec_t = c["rec_time"]
            rec_g = c["rec_strain"]
            if rec_t.size == 0:
                continue

            if c["creep_time"].size:
                t_exp, gamma_exp = c["creep_time"][-1], c["creep_strain"][-1]
            else:
                t_exp, gamma_exp = rec_t[0], rec_g[0]
            rec_t_shifted = rec_t - t_exp
            gamma_rec_transient = c["sign"] * (gamma_exp - rec_g)
            if not logx:
                rec_t_shifted = np.r_[0.0, rec_t_shifted]
                gamma_rec_transient = np.r_[0.0, gamma_rec_transient]

            ct = c["creep_time"][-1] - c["creep_time"][0] if c["creep_time"].size > 1 else 0
            color = cmap((ct - t_min) / (t_max - t_min))

            linestyle = "-" if c["sign"] > 0 else "--"
            ax.plot(
                rec_t_shifted, gamma_rec_transient, color=color, ls=linestyle, lw=1.5, alpha=0.8
            )

        if logx:
            ax.set_xscale("log")
        mappable = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(t_min, t_max))
        colorbar = fig.colorbar(mappable, ax=ax, pad=0.02)
        colorbar.set_label(r"$t_\mathrm{exp}$ [s]", fontsize=style.LABEL_SIZE)
        colorbar.ax.tick_params(labelsize=style.LABEL_SIZE)
        signs = {c["sign"] > 0 for c in curves if c["rec_time"].size}
        for positive, linestyle, label in ((True, "-", "+ step"), (False, "--", "− step")):
            if positive in signs:
                ax.plot([], [], color="0.3", ls=linestyle, lw=1.5, label=label)
        _style_recovery_axes(
            ax,
            "Recovery time [s]",
            "Recovered strain [-]",
            "Transient recovered strain vs recovery time",
            loc="lower right",
        )
        fig.tight_layout()
        return fig, ax


class RecoveryRheologyMeasurementSet(MeasurementSet):
    """
    Measurements produced by :class:`RecoveryRheology`.

    Each measurement holds one or more piblin datasets; the analysis
    parameters and scalar results (moduli, amplitudes, angular frequency)
    are stored in the ``details`` of every measurement.

    Attributes
    ----------
    result : RecoveryRheologyResult or None
        Array-level view of the analysis with plotting and Excel export
        helpers. It is set by the transform that created this object.
    """

    result: RecoveryRheologyResult | None = None


class RecoveryRheology(MeasurementSetTransform):
    r"""
    Recovery rheology analysis of oscillatory or step-function data.

    The transform returns a :class:`RecoveryRheologyMeasurementSet`; the
    input is not modified.

    * Oscillatory: one measurement with the paired forward/reverse data
      (time [s], total, unrecoverable and recoverable strain [-], stress
      [Pa]) and one with the closed decomposition loop (time, the three
      strains, the three strain rates [1/s] and stress).
    * Step: one measurement with the pair-averaged strains, strain rates
      and stress versus experimental time, plus one measurement per
      deformation step holding the deformation and recovery strain curves.

    Parameters and scalar results (``omega``, ``storage_modulus_fft``,
    ``loss_modulus_fft``, ``energy_*`` and ``raw_*`` moduli, ``amplitude_*``
    values, loop-selection diagnostics) are stored in each measurement's
    ``details``. The same results are also available as arrays through the
    ``result`` attribute of the output and of the transform
    (:class:`RecoveryRheologyResult`), which provides Lissajous/transient
    plots and Excel export.

    Parameters
    ----------
    method : {"oscillatory", "step"}, default "oscillatory"
        "oscillatory" for oscillatory recovery (OCR); "step" for
        step-function recovery, i.e. any stepwise deformation (step strain,
        creep, start-up shear) followed by zero-stress recovery. "step
        strain" and "creep" are accepted as aliases of "step".
    n_osc : int, default 2
        Harmonic bin index of the FFT of the stress response used for
        :math:`G'_{FT}` and :math:`G''_{FT}` (oscillatory only).
    n_use : int, optional
        Initial guess of the 1-based row at which the half-period starts. If
        None, the start row is chosen by minimising the discontinuity at the
        joins of the mirrored loop.
    diff_state : int, default 4
        Stencil width of the periodic centred finite-difference derivative
        used for strain rates (1-4).
    k_step : int, default 1
        Sample spacing of the derivative stencil.
    omega : float, optional
        Angular frequency :math:`\omega` [rad/s]. If None, it is estimated
        from the FFT peak of the oscillation data; supply it when known.
    stress_zero_tol : float, default 1e-10
        Stress magnitude [Pa] below which stress is treated as zero, which
        marks the recovery blocks (step only).
    max_step_duration : float, optional
        Longest loading-step duration :math:`t_\mathrm{exp}` [s] to analyse
        (step only). Longer steps, and their transient recoveries, are
        excluded, for example when recovery was incomplete or the response
        is dominated by scatter. If None, all steps are used.

    References
    ----------
    Lee, J. C.-W., Weigandt, K. M., Kelley, E. G. and Rogers, S. A. (2019).
    Structure-Property Relationships via Recovery Rheology in Viscoelastic
    Materials. Physical Review Letters 122, 248003.

    Donley, G. J., Singh, P. K., Shetty, A. and Rogers, S. A. (2020).
    Elucidating the G'' overshoot in soft materials with a yield transition
    via a time-resolved experimental strain decomposition. Proceedings of
    the National Academy of Sciences 117(36), 21945-21952.

    Singh, P. K., Lee, J. C.-W., Patankar, K. A. and Rogers, S. A. (2021).
    Revisiting the basis of transient rheological material functions:
    Insights from recoverable strain measurements. Journal of Rheology
    65(2), 129-144.
    """

    def __init__(
        self,
        method: str = "oscillatory",
        n_osc: int = 2,
        n_use: int | None = None,
        diff_state: int = 4,
        k_step: int = 1,
        omega: float | None = None,
        stress_zero_tol: float = 1e-10,
        max_step_duration: float | None = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.method = method.lower()
        self.n_osc = n_osc
        self.n_use = n_use
        self.diff_state = diff_state
        self.k_step = k_step
        self.omega = omega
        self.stress_zero_tol = stress_zero_tol
        self.max_step_duration = max_step_duration
        self.result: RecoveryRheologyResult | None = None
        self._transient_curves: list[dict[str, Any]] = []

    def _apply(self, target, **kwargs):
        if self.method == "oscillatory":
            rr_result = self._run_oscillatory(target)
        elif self.method in ("step", "step strain", "creep"):
            rr_result = self._run_step(target)
        else:
            raise ValueError(f"method must be 'oscillatory' or 'step', got '{self.method}'")

        self.result = rr_result
        return self._build_output(rr_result)

    def _scalar_details(self, rr: RecoveryRheologyResult) -> dict[str, Any]:
        """Collect the parameters and scalar results of an analysis as plain values."""
        details: dict[str, Any] = {
            "method": rr.method,
            "n_pairs": int(rr.recov_anal_data.shape[0]),
        }
        meta = rr.metadata or {}
        if rr.method == "oscillatory":
            details.update(
                {
                    "angular_frequency": float(rr.omega),
                    "n_osc": self.n_osc,
                    "diff_state": self.diff_state,
                    "k_step": self.k_step,
                }
            )
            for key in ("n_halfp_auto", "n_halfp_est", "n_use_auto", "join_score", "dt_auto"):
                if key in meta:
                    details[key] = float(meta[key])
            mod_fft = np.asarray(rr.mod_fft, dtype=float)
            if mod_fft.ndim > 1:
                mod_fft = np.nanmean(mod_fft, axis=0)
            details["storage_modulus_fft"] = float(mod_fft[0])
            details["loss_modulus_fft"] = float(mod_fft[1])
            for prefix, values in (("energy", rr.trad_mod), ("raw", rr.raw_mod)):
                for name, value in zip(self._MODULUS_NAMES, values):
                    details[f"{prefix}_{name}"] = float(value)
            for name, value in zip(self._AMPLITUDE_NAMES, rr.amplitudes):
                details[f"amplitude_{name}"] = float(value)
        else:
            details.update(
                {
                    "n_positive_steps": int(meta.get("n_pos", 0)),
                    "n_negative_steps": int(meta.get("n_neg", 0)),
                    "stress_zero_tol": float(self.stress_zero_tol),
                }
            )
            if self.max_step_duration is not None:
                details["max_step_duration"] = float(self.max_step_duration)
        return details

    _MODULUS_NAMES = (
        "storage_modulus_total",
        "storage_modulus_unrecoverable",
        "storage_modulus_recoverable",
        "loss_modulus_total",
        "loss_modulus_unrecoverable",
        "loss_modulus_recoverable",
    )
    _AMPLITUDE_NAMES = (
        "total_strain",
        "unrecoverable_strain",
        "recoverable_strain",
        "total_strain_rate",
        "unrecoverable_strain_rate",
        "recoverable_strain_rate",
        "stress",
    )

    def _build_output(self, rr: RecoveryRheologyResult) -> RecoveryRheologyMeasurementSet:
        """Wrap an analysis result in piblin datasets, measurements and a measurement set."""
        details = self._scalar_details(rr)
        measurements: list[Measurement] = []

        if rr.method == "oscillatory":
            pair_data = rr.recov_anal_data
            pair_dataset = one_d_composite_dataset.OneDimensionalCompositeDataset(
                data_arrays=[pair_data[:, i] for i in range(5)],
                data_array_names=[
                    "time",
                    "total strain",
                    "unrecoverable strain",
                    "recoverable strain",
                    "stress",
                ],
                data_array_units=["s", "–", "–", "–", "Pa"],
                default_independent_name="time",
                default_dependent_name="stress",
                source="Recovery rheology paired oscillation data",
            )
            measurements.append(
                Measurement(
                    datasets=[pair_dataset],
                    details=details,
                    conditions={"omega": float(rr.omega), "component": "paired oscillation data"},
                )
            )
            measurements.append(
                Measurement(
                    datasets=[self._build_decomposition_dataset(rr.decomp_waveform)],
                    details=details,
                    conditions={"omega": float(rr.omega), "component": "decomposed waveform"},
                )
            )
        else:
            data = rr.recov_anal_data
            step_dataset = one_d_composite_dataset.OneDimensionalCompositeDataset(
                data_arrays=[data[:, i] for i in range(9)],
                data_array_names=[
                    "time",
                    "total strain",
                    "total stress",
                    "recovery time",
                    "unrecoverable strain",
                    "recoverable strain",
                    "total strain rate",
                    "unrecoverable strain rate",
                    "recoverable strain rate",
                ],
                data_array_units=["s", "–", "Pa", "s", "–", "–", "1/s", "1/s", "1/s"],
                default_independent_name="time",
                default_dependent_name="recoverable strain",
                source="Recovery rheology step results",
            )
            measurements.append(
                Measurement(
                    datasets=[step_dataset],
                    details=details,
                    conditions={"component": "step results"},
                )
            )
            for index, curve in enumerate((rr.metadata or {}).get("transient_curves", [])):
                creep_time = np.asarray(curve["creep_time"], dtype=float)
                creep_strain = np.asarray(curve["creep_strain"], dtype=float)
                rec_time = np.asarray(curve["rec_time"], dtype=float)
                rec_strain = np.asarray(curve["rec_strain"], dtype=float)
                creep_dataset = one_d_composite_dataset.OneDimensionalCompositeDataset(
                    data_arrays=[creep_time, creep_strain],
                    data_array_names=["time", "strain"],
                    data_array_units=["s", "–"],
                    default_independent_name="time",
                    default_dependent_name="strain",
                    source="Recovery rheology deformation step",
                )
                recovery_dataset = one_d_composite_dataset.OneDimensionalCompositeDataset(
                    data_arrays=[rec_time, rec_strain],
                    data_array_names=["recovery time", "strain"],
                    data_array_units=["s", "–"],
                    default_independent_name="recovery time",
                    default_dependent_name="strain",
                    source="Recovery rheology recovery step",
                )
                measurements.append(
                    Measurement(
                        datasets=[creep_dataset, recovery_dataset],
                        conditions={"component": f"transient curve {index}"},
                        details={
                            "curve_index": index,
                            "sign": float(curve["sign"]),
                            "method": "step",
                        },
                    )
                )

        output = RecoveryRheologyMeasurementSet(measurements=measurements)
        output.result = rr
        return output

    def _run_oscillatory(self, target) -> RecoveryRheologyResult:
        """
        Run the oscillatory pipeline.

        Accepts RheoCompass data, where intervals of the same run (e.g.
        "Forward - 17") are merged before pairing, and Trios data, where
        each measurement is one forward or reverse run.
        """
        measurements = self._get_measurements(target)

        # Data cube (max_rows, 4, n_meas); columns: interval_id, time, strain, stress.
        # RheoCompass gives one measurement per interval, so intervals of the
        # same run are stacked into one array.
        stacks: list[np.ndarray] = []

        # Group RheoCompass labels "Interval N (Forward - 17)" by the bracketed run
        grouped: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
        ungrouped: list[np.ndarray] = []

        for meas in measurements:
            arr = self._extract_oscillatory_arrays(meas)
            if arr is None or arr.shape[0] == 0:
                continue

            method = ""
            if hasattr(meas, "conditions") and meas.conditions and "method" in meas.conditions:
                method = str(meas.conditions["method"])

            m = re.match(
                r"Interval\s+(\d+)\s+\((.+)\)",
                method,
                flags=re.IGNORECASE,
            )
            if m:
                interval_id = int(m.group(1))
                run_key = m.group(2).strip()
                arr[:, 0] = float(interval_id)
                grouped[run_key].append((interval_id, arr))
            else:
                ungrouped.append(arr)

        if grouped:
            # Order runs as "Forward - 1", "Reverse - 1", "Forward - 2", ...
            def _run_sort_key(key: str):
                parts = key.split("-")
                try:
                    cycle = int(parts[-1].strip())
                except (ValueError, IndexError):
                    cycle = 0
                direction = parts[0].strip().lower()
                dir_order = 0 if direction.startswith("f") else 1
                return (cycle, dir_order)

            for run_key in sorted(grouped.keys(), key=_run_sort_key):
                intervals = grouped[run_key]
                intervals.sort(key=lambda x: x[0])
                merged = np.vstack([arr for _, arr in intervals])
                stacks.append(merged)
        else:
            stacks = ungrouped

        if not stacks:
            raise ValueError("No usable oscillatory measurements found.")

        num_meas = len(stacks)
        size_meas = np.array([s.shape[0] for s in stacks], dtype=int)
        mm = int(size_meas.max())

        data_in = np.full((mm, 4, num_meas), np.nan, dtype=float)
        for i, stk in enumerate(stacks):
            n = stk.shape[0]
            data_in[:n, :, i] = stk

        (avg_data, recov_anal_data, mod_tot_data, num_pairs, omega_list) = self._ocr_rec_anal_mcr(
            data_in,
            num_meas,
            size_meas,
            self.n_osc,
            omega_override=self.omega,
        )

        # Keep only pairs whose values are all finite
        valid = np.all(np.isfinite(recov_anal_data), axis=1)
        recov_anal_data = recov_anal_data[valid]
        mod_tot_data = mod_tot_data[valid]
        omega_list = omega_list[valid]
        num_pairs = int(valid.sum())

        if num_pairs == 0:
            raise ValueError(
                "No valid recovery-analysis pairs remain after filtering. "
                "Check that the data contains oscillation + recovery "
                "intervals and that strain/stress columns are present."
            )

        if self.omega is not None and np.isfinite(self.omega) and self.omega > 0:
            omega_energy = float(self.omega)
        else:
            finite_mask = np.isfinite(omega_list)
            omega_energy = (
                float(np.nanmedian(omega_list[finite_mask])) if finite_mask.any() else 1.0
            )
            if not np.isfinite(omega_energy) or omega_energy <= 0:
                omega_energy = 1.0

        anal_res = self._ocr_mcr_shift_deriv(
            rec_anal_mat=recov_anal_data,
            mod_anal_mat=mod_tot_data,
            omega=omega_energy,
        )

        return RecoveryRheologyResult(
            method="oscillatory",
            recov_anal_data=recov_anal_data,
            pair_indices=np.arange(num_pairs, dtype=int),
            mod_fft=anal_res["mod_fft"],
            amplitudes=anal_res["amp"],
            trad_mod=anal_res["trad_mod"],
            raw_mod=anal_res["raw_mod"],
            decomp_waveform=anal_res["decomp"],
            omega=omega_energy,
            metadata={
                "num_pairs": num_pairs,
                "n_osc": self.n_osc,
                "n_halfp_auto": anal_res["n_halfp_auto"],
                "n_halfp_est": anal_res["n_halfp_est"],
                "n_use_auto": anal_res["n_use_auto"],
                "join_score": anal_res["join_score"],
                "dt_auto": anal_res["dt_auto"],
                "diff_state": self.diff_state,
                "k_step": self.k_step,
                "omega_energy": omega_energy,
                "omega_per_pair": omega_list,
                "mod_tot_per_pair": mod_tot_data,
            },
        )

    def _extract_oscillatory_arrays(self, meas: Measurement) -> np.ndarray | None:
        """
        Return ``[interval_id, time, strain, stress]`` as an (N, 4) array.

        Columns are matched by name in ``meas.datasets[0]``; strain in % is
        converted to a fraction. Returns None if a column is missing.
        """
        ds = meas.datasets[0]
        names_lower = [n.lower() for n in ds.data_array_names]

        def _find(candidates):
            for c in candidates:
                for i, n in enumerate(names_lower):
                    if c == n:
                        return i
            return None

        idx_time = _find(["time", "interval time", "step time"])
        idx_strain = _find(["shear strain", "strain", "strain (step)"])
        idx_stress = _find(["shear stress", "stress", "stress (step)"])

        if idx_time is None or idx_strain is None or idx_stress is None:
            return None

        time_arr = np.asarray(ds.data_arrays[idx_time], dtype=float)
        strain_arr = np.asarray(ds.data_arrays[idx_strain], dtype=float)
        stress_arr = np.asarray(ds.data_arrays[idx_stress], dtype=float)

        strain_unit = (
            ds.data_array_units[idx_strain] if idx_strain < len(ds.data_array_units) else ""
        )
        if strain_unit == "%":
            strain_arr = strain_arr * 0.01

        idx_interval = _find(["interval", "interval id"])
        if idx_interval is not None:
            interval_arr = np.asarray(ds.data_arrays[idx_interval], dtype=float)
        else:
            interval_arr = np.ones_like(time_arr)

        n = min(len(time_arr), len(strain_arr), len(stress_arr), len(interval_arr))
        return np.column_stack(
            [
                interval_arr[:n],
                time_arr[:n],
                strain_arr[:n],
                stress_arr[:n],
            ]
        )

    def _ocr_rec_anal_mcr(
        self,
        data_in: np.ndarray,
        num_meas: int,
        size_meas: np.ndarray,
        n_osc: int,
        omega_override: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
        """
        Pair measurements as (1, 2), (3, 4), ... and compute per-pair
        recovery data and FFT moduli.

        Forward (A) and reverse (B) runs have opposite strain amplitude, so
        (A - B) / 2 retains the response odd in strain and cancels drift.

        Parameters
        ----------
        data_in : numpy.ndarray
            Data cube (max_rows, 4, num_meas).
        num_meas : int
            Number of measurements.
        size_meas : numpy.ndarray
            Valid row count of each measurement.
        n_osc : int
            Harmonic bin index of the FFT.
        omega_override : float, optional
            Angular frequency (rad/s) used for G'' instead of a per-pair
            estimate, if positive and finite.

        Returns
        -------
        avg_data : numpy.ndarray
            Averaged data, shape (max_rows, 4, num_pairs).
        recov_anal_data : numpy.ndarray
            Columns ``[t_n, total, unrec, rec, stress]``, shape (num_pairs, 5).
        mod_tot_data : numpy.ndarray
            Columns ``[G'_FT, G''_FT]``, shape (num_pairs, 2).
        num_pairs : int
            Number of pairs.
        omega_list : numpy.ndarray
            Angular frequency per pair in rad/s.
        """
        num_pairs = math.ceil(num_meas / 2)
        maxN = int(np.max(size_meas))

        avg_data = np.full((maxN, 4, num_pairs), np.nan, dtype=float)
        recov_anal_data = np.full((num_pairs, 5), np.nan, dtype=float)
        mod_tot_data = np.full((num_pairs, 2), np.nan, dtype=float)
        omega_list = np.full(num_pairs, np.nan, dtype=float)

        use_fixed_omega = (
            omega_override is not None and np.isfinite(omega_override) and omega_override > 0
        )

        for ii in range(num_pairs):
            meas_f = 2 * ii  # forward (0-based)
            meas_r = 2 * ii + 1  # reverse (0-based)
            has_reverse = meas_r < num_meas

            if has_reverse:
                N = min(int(size_meas[meas_f]), int(size_meas[meas_r]))
                avg_data[:N, 0:2, ii] = data_in[:N, 0:2, meas_f]
                avg_data[:N, 2:4, ii] = (data_in[:N, 2:4, meas_f] - data_in[:N, 2:4, meas_r]) / 2.0
            else:
                N = int(size_meas[meas_f])
                avg_data[:N, :, ii] = data_in[:N, :, meas_f]

            avg_block = avg_data[:N, :, ii]

            n_int = np.nanmax(avg_block[:, 0])

            # Final full oscillation interval is n_int - 2
            final_osc_idx = np.where(avg_block[:, 0] == (n_int - 2))[0]
            if final_osc_idx.size == 0:
                warnings.warn(
                    f"Pair {ii + 1}: final oscillation interval not found. Skipping pair.",
                    stacklevel=2,
                )
                continue

            center_gamma = float(np.nanmean(avg_block[final_osc_idx, 2]))
            center_sigma = float(np.nanmean(avg_block[final_osc_idx, 3]))
            avg_data[:N, 2, ii] -= center_gamma
            avg_data[:N, 3, ii] -= center_sigma

            # Refresh block after centering
            avg_block = avg_data[:N, :, ii]

            # End-of-oscillation and end-of-recovery indices
            osc_end_idx = np.where(avg_block[:, 0] == (n_int - 1))[0]
            rec_end_idx = np.where(avg_block[:, 0] == n_int)[0]

            if osc_end_idx.size == 0 or rec_end_idx.size == 0:
                warnings.warn(
                    f"Pair {ii + 1}: recovery interval endpoints not found. "
                    f"Skipping recovery extraction.",
                    stacklevel=2,
                )
            else:
                i_osc_end = osc_end_idx[-1]
                i_rec_end = rec_end_idx[-1]

                recov_anal_data[ii, :] = [
                    avg_block[i_osc_end, 1],  # time
                    avg_block[i_osc_end, 2],  # total strain
                    avg_block[i_rec_end, 2],  # unrec strain
                    avg_block[i_osc_end, 2] - avg_block[i_rec_end, 2],  # rec strain
                    avg_block[i_osc_end, 3],  # stress
                ]

            # FFT moduli: rotate the harmonic so the strain is purely in-phase
            g_osc = avg_block[final_osc_idx, 2]
            s_osc = avg_block[final_osc_idx, 3]
            n_f = final_osc_idx.size

            Gg = np.fft.fft(g_osc, n=n_f)
            Gs = np.fft.fft(s_osc, n=n_f)
            h = n_osc

            if h >= n_f:
                warnings.warn(
                    f"Pair {ii + 1}: n_osc={n_osc} too large for n_fosc={n_f}. "
                    f"Skipping modulus calculation.",
                    stacklevel=2,
                )
                continue

            strain_AB1 = np.array(
                [
                    2.0 * np.real(Gg[h]) / n_f,
                    -2.0 * np.imag(Gg[h]) / n_f,
                ]
            )
            stress_AB1 = np.array(
                [
                    2.0 * np.real(Gs[h]) / n_f,
                    -2.0 * np.imag(Gs[h]) / n_f,
                ]
            )

            if abs(strain_AB1[1]) < np.finfo(float).eps:
                warnings.warn(
                    f"Pair {ii + 1}: strain_AB1[1] too small for stable modulus calculation.",
                    stacklevel=2,
                )
                continue

            delta_strain = math.atan(strain_AB1[0] / strain_AB1[1])

            c_d, s_d = math.cos(delta_strain), math.sin(delta_strain)
            strain_AB = np.array(
                [
                    strain_AB1[0] * c_d - strain_AB1[1] * s_d,
                    strain_AB1[1] * c_d + strain_AB1[0] * s_d,
                ]
            )
            stress_AB = np.array(
                [
                    stress_AB1[0] * c_d - stress_AB1[1] * s_d,
                    stress_AB1[1] * c_d + stress_AB1[0] * s_d,
                ]
            )

            if abs(strain_AB[1]) < np.finfo(float).eps:
                warnings.warn(
                    f"Pair {ii + 1}: shifted strain amplitude too small for modulus calculation.",
                    stacklevel=2,
                )
                continue

            t_osc = avg_block[final_osc_idx, 1]
            if use_fixed_omega:
                omega_i = float(omega_override)
            else:
                omega_i = self._estimate_omega(t_osc, g_osc)
            omega_list[ii] = omega_i

            mod_tot_data[ii, 0] = stress_AB[1] / strain_AB[1]
            if np.isfinite(omega_i) and omega_i > 0:
                mod_tot_data[ii, 1] = stress_AB[0] / strain_AB[1]

        return avg_data, recov_anal_data, mod_tot_data, num_pairs, omega_list

    def _ocr_mcr_shift_deriv(
        self,
        rec_anal_mat: np.ndarray,
        mod_anal_mat: np.ndarray,
        omega: float,
    ) -> dict[str, Any]:
        """
        Build the closed half-period loop, differentiate it and compute
        energy-based moduli.

        The half-period length is ``pi / omega`` expressed in samples of the
        median time step.

        Parameters
        ----------
        rec_anal_mat : numpy.ndarray
            Columns ``[time, total_strain, unrec_strain, rec_strain, stress]``,
            shape (n_meas, 5).
        mod_anal_mat : numpy.ndarray
            Columns ``[G'_FT, G''_FT]`` per pair, shape (n_meas, 2).
        omega : float
            Angular frequency in rad/s.

        Returns
        -------
        dict
            Keys ``decomp``, ``amp``, ``trad_mod``, ``raw_mod``, ``mod_fft``,
            ``lump``, ``n_halfp_auto``, ``n_halfp_est``, ``n_use_auto``,
            ``join_score``, ``dt_auto``.

        Raises
        ------
        ValueError
            If there are too few rows or no valid time step.
        """
        rec_anal_mat = np.asarray(rec_anal_mat, dtype=float)
        mod_anal_mat = np.asarray(mod_anal_mat, dtype=float)
        n_meas = rec_anal_mat.shape[0]

        if rec_anal_mat.size == 0 or n_meas < 3:
            raise ValueError("rec_anal_mat must contain at least 3 rows.")

        # n_use is a 1-based row index
        if self.n_use is not None and np.isfinite(self.n_use):
            n_use_init = max(1, int(round(self.n_use)))
        else:
            n_use_init = 1

        dt_vec = np.diff(rec_anal_mat[:, 0])
        dt_vec = dt_vec[np.isfinite(dt_vec) & ~np.isinf(dt_vec) & (dt_vec > 0)]
        if dt_vec.size == 0:
            raise ValueError("Could not determine a valid positive dt from rec_anal_mat[:,0].")

        dt = float(np.median(dt_vec))
        half_period = math.pi / omega
        n_halfp_est = int(round(half_period / dt))
        if n_halfp_est < 1:
            n_halfp_est = 1

        max_halfp = n_meas - n_use_init
        if max_halfp < 1:
            raise ValueError(f"Not enough rows in rec_anal_mat for n_use = {n_use_init}.")

        n_halfp = min(n_halfp_est, max_halfp)

        n_opts = n_meas - n_halfp
        if n_opts < 1:
            raise ValueError("Not enough rows to construct half-period options.")

        meas_opts = np.full((n_meas, n_opts), np.nan, dtype=float)

        for nn in range(n_opts):
            diff_cyc = -rec_anal_mat[nn + n_halfp, 4] - rec_anal_mat[nn, 4]
            meas_opts[nn : nn + n_halfp + 1, nn] = (
                rec_anal_mat[nn : nn + n_halfp + 1, 4] + diff_cyc / 2.0
            )

        # Choose n_use that minimises the discontinuity at the loop joins
        best_score = np.inf
        best_use = min(max(1, n_use_init), n_opts)

        for cand0 in range(n_opts):
            idx = slice(cand0, cand0 + n_halfp)

            first_half = np.column_stack(
                [
                    rec_anal_mat[idx, 1:4],
                    meas_opts[cand0 : cand0 + n_halfp, cand0],
                ]
            )
            second_half = np.column_stack(
                [
                    -rec_anal_mat[idx, 1:4],
                    -meas_opts[cand0 : cand0 + n_halfp, cand0],
                ]
            )

            mid_jump = np.linalg.norm(first_half[-1, :] - second_half[0, :])
            close_jump = np.linalg.norm(second_half[-1, :] - first_half[0, :])
            score = mid_jump + close_jump

            if score < best_score:
                best_score = score
                best_use = cand0 + 1

        n_use = best_use

        n_use0 = n_use - 1

        idx = np.arange(n_use0, n_use0 + n_halfp)

        rec_anal_use = np.vstack(
            [
                np.column_stack(
                    [
                        rec_anal_mat[idx, 0],
                        rec_anal_mat[idx, 1:4],
                        np.zeros((n_halfp, 3)),
                        meas_opts[idx, n_use0],
                    ]
                ),
                np.column_stack(
                    [
                        rec_anal_mat[idx, 0] + dt * n_halfp,
                        -rec_anal_mat[idx, 1:4],
                        np.zeros((n_halfp, 3)),
                        -meas_opts[idx, n_use0],
                    ]
                ),
            ]
        )

        # nanmean so skipped pairs (NaN) do not blank G'_FT / G''_FT
        mod_anal_use = np.nanmean(mod_anal_mat[idx, :], axis=0)

        # Average the rows on either side of the mid-period join
        join_mid = (rec_anal_use[n_halfp - 1, 1:8] + rec_anal_use[n_halfp, 1:8]) / 2.0
        rec_anal_use[n_halfp - 1, 1:8] = join_mid
        rec_anal_use[n_halfp, 1:8] = join_mid

        # Same for the end/start closure
        join_end = (rec_anal_use[2 * n_halfp - 1, 1:8] + rec_anal_use[0, 1:8]) / 2.0
        rec_anal_use[2 * n_halfp - 1, 1:8] = join_end
        rec_anal_use[0, 1:8] = join_end

        for col in range(3):
            rec_anal_use[:, 4 + col] = self._centered_derivative_periodic(
                rec_anal_use[:, 1 + col],
                k=self.k_step,
                stencil=self.diff_state,
                dt=dt,
            )

        # Close the curve
        rec_anal_use = np.vstack([rec_anal_use, rec_anal_use[0, :][None, :]])

        npts = 2 * n_halfp
        rec_anal_nrg_s = np.zeros((npts, 3), dtype=float)
        rec_anal_nrg_d_dot = np.zeros((npts, 3), dtype=float)

        for q in range(3):
            rec_anal_nrg_s[:, q] = rec_anal_use[:npts, q + 1] * rec_anal_use[:npts, 7] / 2.0
            rec_anal_nrg_d_dot[:, q] = rec_anal_use[:npts, q + 4] * rec_anal_use[:npts, 7]

        avg_nrg_s = np.mean(rec_anal_nrg_s, axis=0)
        avg_nrg_d_dot = np.mean(rec_anal_nrg_d_dot, axis=0)

        rec_anal_amp = np.max(np.abs(rec_anal_use[:, 1:8]), axis=0)

        trad_mod = np.concatenate(
            [
                4.0 * avg_nrg_s / (rec_anal_amp[0] ** 2),
                2.0 * avg_nrg_d_dot / (omega * rec_anal_amp[0] ** 2),
            ]
        )

        raw_mod = np.concatenate(
            [
                4.0 * avg_nrg_s / (rec_anal_amp[0:3] ** 2),
                2.0 * avg_nrg_d_dot / (rec_anal_amp[0:3] ** 2 * omega),
            ]
        )

        lump = np.concatenate([mod_anal_use, trad_mod, raw_mod, rec_anal_amp])

        return {
            "decomp": rec_anal_use,
            "amp": rec_anal_amp,
            "trad_mod": trad_mod,
            "raw_mod": raw_mod,
            "mod_fft": mod_anal_use,
            "lump": lump,
            "n_halfp_auto": n_halfp,
            "n_halfp_est": n_halfp_est,
            "n_use_auto": n_use,
            "join_score": best_score,
            "dt_auto": dt,
        }

    def _run_step(self, target) -> RecoveryRheologyResult:
        """
        Run the step-function recovery analysis.

        Blocks are first detected per measurement (Trios). If none are found
        or their recovery data is all NaN, the measurements are merged into
        one time series (RheoCompass, one measurement per interval).
        Positive and negative blocks of the same duration are then averaged.
        """
        measurements = self._get_measurements(target)

        rows_pos: list[np.ndarray] = []
        rows_neg: list[np.ndarray] = []

        for meas in measurements:
            pos, neg = self._extract_step_blocks(meas)
            rows_pos.extend(pos)
            rows_neg.extend(neg)

        all_recovery_nan = (rows_pos or rows_neg) and all(
            np.isnan(r[4]) for r in rows_pos + rows_neg
        )
        if not rows_pos and not rows_neg or all_recovery_nan:
            rows_pos, rows_neg = self._extract_step_blocks_merged(measurements)

        if self.max_step_duration is not None:
            t_max = self.max_step_duration
            rows_pos = [r for r in rows_pos if r[1] <= t_max]
            rows_neg = [r for r in rows_neg if r[1] <= t_max]
            self._transient_curves = [
                c
                for c in self._transient_curves
                if not c["creep_time"].size or c["creep_time"][-1] <= t_max
            ]

        if not rows_pos and not rows_neg:
            raise ValueError("No valid step-function recovery blocks found.")

        arr_pos = np.array(rows_pos) if rows_pos else np.empty((0, 7))
        arr_neg = np.array(rows_neg) if rows_neg else np.empty((0, 7))

        pair_avg = _average_by_duration(arr_pos, arr_neg)
        pair_avg = np.column_stack([pair_avg, _step_strain_rates(pair_avg)])

        return RecoveryRheologyResult(
            method="step",
            recov_anal_data=pair_avg,
            pair_indices=np.arange(pair_avg.shape[0], dtype=int),
            metadata={
                "n_pairs": pair_avg.shape[0],
                "n_pos": arr_pos.shape[0],
                "n_neg": arr_neg.shape[0],
                "stress_zero_tol": self.stress_zero_tol,
                "max_step_duration": self.max_step_duration,
                "transient_curves": getattr(self, "_transient_curves", []),
            },
        )

    def _extract_step_blocks(self, meas: Measurement) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        Find non-zero stress blocks in one measurement and their recovery point.

        Parameters
        ----------
        meas : Measurement
            Measurement whose first dataset holds time, strain and stress.

        Returns
        -------
        rows_pos, rows_neg : list of numpy.ndarray
            One row per positive/negative block:
            ``[sign, nz_time, nz_strain, nz_stress, z_time, z_strain, z_stress]``.
        """
        ds = meas.datasets[0]
        names_lower = [n.lower() for n in ds.data_array_names]

        idx_time, idx_strain, idx_stress = _find_step_columns(names_lower)

        if idx_time is None or idx_strain is None or idx_stress is None:
            return [], []

        time_arr = np.asarray(ds.data_arrays[idx_time], dtype=float)
        strain_arr = np.asarray(ds.data_arrays[idx_strain], dtype=float)
        stress_arr = np.asarray(ds.data_arrays[idx_stress], dtype=float)

        N = min(len(time_arr), len(strain_arr), len(stress_arr))
        time_arr, strain_arr, stress_arr = _drop_invalid(
            time_arr[:N], strain_arr[:N], stress_arr[:N]
        )
        N = len(time_arr)

        tol = self.stress_zero_tol
        check_zero = np.abs(stress_arr) <= tol
        find_nonzero = ~check_zero

        # Contiguous non-zero stress blocks
        d = np.diff(np.r_[False, find_nonzero, False].astype(int))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0] - 1

        rows_pos, rows_neg = [], []

        for i1, i2 in zip(starts, ends):
            sgn = np.sign(stress_arr[i1])
            if sgn == 0:
                continue
            if np.any(np.sign(stress_arr[i1 : i2 + 1]) != sgn):
                continue

            nz_t = time_arr[i2]
            nz_g = strain_arr[i2]
            nz_s = stress_arr[i2]

            # Following zero-stress block
            z1 = i2 + 1
            if z1 >= N or not check_zero[z1]:
                z_t, z_g, z_s = np.nan, np.nan, np.nan
            else:
                z2 = z1
                while z2 + 1 < N and check_zero[z2 + 1]:
                    z2 += 1
                z_t = time_arr[z2]
                z_g = strain_arr[z2]
                z_s = stress_arr[z2]

            row = np.array([sgn, nz_t, nz_g, nz_s, z_t, z_g, z_s])
            if sgn > 0:
                rows_pos.append(row)
            else:
                rows_neg.append(row)

        return rows_pos, rows_neg

    def _extract_step_blocks_merged(
        self, measurements: list[Measurement]
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        Concatenate all measurements and detect step blocks on the result.

        Used for RheoCompass data, where each interval is a separate
        measurement.

        Parameters
        ----------
        measurements : list of Measurement

        Returns
        -------
        rows_pos, rows_neg : list of numpy.ndarray
            Same format as `_extract_step_blocks`.

        Notes
        -----
        Sets ``self._transient_curves``: one dict per non-zero stress block
        with keys ``sign``, ``creep_time``, ``creep_strain``, ``rec_time``,
        ``rec_strain``.
        """
        time_parts: list[np.ndarray] = []
        strain_parts: list[np.ndarray] = []
        stress_parts: list[np.ndarray] = []

        for meas in measurements:
            ds = meas.datasets[0]
            names_lower = [n.lower() for n in ds.data_array_names]

            idx_time, idx_strain, idx_stress = _find_step_columns(names_lower)

            if idx_time is None or idx_strain is None or idx_stress is None:
                continue

            t = np.asarray(ds.data_arrays[idx_time], dtype=float)
            g = np.asarray(ds.data_arrays[idx_strain], dtype=float)
            s = np.asarray(ds.data_arrays[idx_stress], dtype=float)

            n = min(len(t), len(g), len(s))
            time_parts.append(t[:n])
            strain_parts.append(g[:n])
            stress_parts.append(s[:n])

        if not time_parts:
            return [], []

        time_arr = np.concatenate(time_parts)
        strain_arr = np.concatenate(strain_parts)
        stress_arr = np.concatenate(stress_parts)
        time_arr, strain_arr, stress_arr = _drop_invalid(time_arr, strain_arr, stress_arr)

        # Do not sort by time: RheoCompass resets time per result, so
        # sorting would interleave cycles. File order is the temporal order.

        N = len(time_arr)
        tol = self.stress_zero_tol
        check_zero = np.abs(stress_arr) <= tol
        find_nonzero = ~check_zero

        # Contiguous non-zero stress blocks
        d = np.diff(np.r_[False, find_nonzero, False].astype(int))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0] - 1

        rows_pos: list[np.ndarray] = []
        rows_neg: list[np.ndarray] = []
        transient_curves: list[dict[str, Any]] = []

        for i1, i2 in zip(starts, ends):
            sgn = np.sign(stress_arr[i1])
            if sgn == 0:
                continue
            if np.any(np.sign(stress_arr[i1 : i2 + 1]) != sgn):
                continue

            nz_t = time_arr[i2]
            nz_g = strain_arr[i2]
            nz_s = stress_arr[i2]

            creep_t = time_arr[i1 : i2 + 1].copy()
            creep_g = strain_arr[i1 : i2 + 1].copy()

            # Following zero-stress block
            z1 = i2 + 1
            if z1 >= N or not check_zero[z1]:
                z_t, z_g, z_s = np.nan, np.nan, np.nan
                rec_t_full = np.array([])
                rec_g_full = np.array([])
            else:
                z2 = z1
                while z2 + 1 < N and check_zero[z2 + 1]:
                    z2 += 1
                z_t = time_arr[z2]
                z_g = strain_arr[z2]
                z_s = stress_arr[z2]
                rec_t_full = time_arr[z1 : z2 + 1].copy()
                rec_g_full = strain_arr[z1 : z2 + 1].copy()

            transient_curves.append(
                {
                    "sign": float(sgn),
                    "creep_time": creep_t,
                    "creep_strain": creep_g,
                    "rec_time": rec_t_full,
                    "rec_strain": rec_g_full,
                    "nz_stress": nz_s,
                }
            )

            row = np.array([sgn, nz_t, nz_g, nz_s, z_t, z_g, z_s])
            if sgn > 0:
                rows_pos.append(row)
            else:
                rows_neg.append(row)

        self._transient_curves = transient_curves

        return rows_pos, rows_neg

    @staticmethod
    def _safe_dt(t: np.ndarray) -> float:
        """Median of the positive, finite time steps (NaN if none)."""
        d = np.diff(np.asarray(t, dtype=float))
        d = d[np.isfinite(d) & (d > 0)]
        return float(np.median(d)) if d.size else np.nan

    def _estimate_omega(self, t: np.ndarray, x: np.ndarray) -> float:
        """Estimate ω (rad/s) from the FFT peak of x(t)."""
        t = np.asarray(t, dtype=float)
        x = np.asarray(x, dtype=float)
        mask = np.isfinite(t) & np.isfinite(x)
        t, x = t[mask], x[mask]
        if t.size < 8:
            return np.nan
        dt = self._safe_dt(t)
        if not np.isfinite(dt) or dt <= 0:
            return np.nan
        X = np.fft.fft(x)
        freqs = np.fft.fftfreq(x.size, d=dt) * 2.0 * np.pi
        pos = freqs >= 0
        amps = np.abs(X[pos])
        if amps.size < 3:
            return np.nan
        amps[0] = 0.0
        return float(freqs[pos][np.argmax(amps)])

    @staticmethod
    def _centered_derivative_periodic(X: np.ndarray, k: int, stencil: int, dt: float) -> np.ndarray:
        """
        Periodic centred finite-difference derivative.

        Parameters
        ----------
        X : numpy.ndarray
            Signal, treated as periodic.
        k : int
            Step multiplier.
        stencil : int
            1 (3-point), 2 (5-point), 3 (7-point) or 4 (9-point).
        dt : float
            Time step.

        Returns
        -------
        numpy.ndarray
            Derivative of `X`, same length.

        Raises
        ------
        ValueError
            If `stencil` is not in 1-4.
        """
        X = np.asarray(X, dtype=float)
        L = X.shape[0]
        d = np.zeros_like(X, dtype=float)

        for p in range(L):
            p1 = (p + k) % L
            p2 = (p + 2 * k) % L
            p3 = (p + 3 * k) % L
            p4 = (p + 4 * k) % L

            pn1 = (p - k) % L
            pn2 = (p - 2 * k) % L
            pn3 = (p - 3 * k) % L
            pn4 = (p - 4 * k) % L

            if stencil == 1:
                d[p] = (X[p1] - X[pn1]) / (2.0 * k * dt)
            elif stencil == 2:
                d[p] = (-X[p2] + 8 * X[p1] - 8 * X[pn1] + X[pn2]) / (12.0 * k * dt)
            elif stencil == 3:
                d[p] = (X[p3] - 9 * X[p2] + 45 * X[p1] - 45 * X[pn1] + 9 * X[pn2] - X[pn3]) / (
                    60.0 * k * dt
                )
            elif stencil == 4:
                d[p] = (
                    -3 * X[p4]
                    + 32 * X[p3]
                    - 168 * X[p2]
                    + 672 * X[p1]
                    - 672 * X[pn1]
                    + 168 * X[pn2]
                    - 32 * X[pn3]
                    + 3 * X[pn4]
                ) / (840.0 * k * dt)
            else:
                raise ValueError("Choose stencil (diff_state) between 1 and 4.")

        return d

    def _get_measurements(self, target) -> list[Measurement]:
        """Return the measurements of a piblin collection, or ``list(target)``."""
        if isinstance(target, experiment_set.ExperimentSet):
            return list(target.measurements)
        if isinstance(target, MeasurementSet):
            return list(target.measurements)
        if hasattr(target, "measurements"):
            return list(target.measurements)
        return list(target)

    def _build_decomposition_dataset(self, decomp: np.ndarray):
        """Wrap the decomposition waveform in a 1-D composite dataset."""
        return one_d_composite_dataset.OneDimensionalCompositeDataset(
            data_arrays=[decomp[:, i] for i in range(8)],
            data_array_names=[
                "time",
                "total strain",
                "unrecoverable strain",
                "recoverable strain",
                "total strain rate",
                "unrecoverable strain rate",
                "recoverable strain rate",
                "stress",
            ],
            data_array_units=["s", "–", "–", "–", "1/s", "1/s", "1/s", "Pa"],
            default_independent_name="time",
            default_dependent_name="stress",
            source="Recovery rheology decomposition",
        )


def batch_oscillatory_recovery(
    directory: str,
    pattern: str = "*.csv",
    export_dir: str | None = None,
    **recovery_kwargs: Any,
) -> pd.DataFrame:
    """
    Run oscillatory recovery rheology on every RheoCompass file in a directory.

    Parameters
    ----------
    directory : str
        Folder containing one RheoCompass ``.csv`` export per amplitude.
    pattern : str
        Glob pattern used to select the files (default ``"*.csv"``).
    export_dir : str or None
        If given, a sub-folder per file is created here holding the Excel
        results and the Lissajous figures.  Nothing is written when ``None``.
    **recovery_kwargs
        Passed to :class:`RecoveryRheology` (``n_osc``, ``diff_state``, ...).

    Returns
    -------
    pandas.DataFrame
        One row per file, sorted by strain amplitude, with the columns
        ``file``, ``omega``, ``strain_amplitude``, ``stress_amplitude``,
        ``storage_modulus_solid``, ``loss_modulus_solid`` and
        ``loss_modulus_fluid``.
    """
    import os
    from glob import glob

    from hermes_rheo.file_readers.read import read_file
    from hermes_rheo.file_readers.rheo_compass_csv import RheoCompassReader

    paths = sorted(glob(os.path.join(directory, pattern)))
    if not paths:
        raise FileNotFoundError(f"No files matching '{pattern}' in {directory}")

    rows = []
    for path in paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        experiment = read_file(path, file_reader=RheoCompassReader, create_composite_dataset=True)
        recovery = RecoveryRheology(method="oscillatory", **recovery_kwargs)(experiment).result

        if export_dir is not None:
            file_dir = os.path.join(export_dir, stem)
            os.makedirs(file_dir, exist_ok=True)
            recovery.to_excel(os.path.join(file_dir, "recovery_oscillatory_results.xlsx"))
            figures, _ = recovery.plot_lissajous(figsize=(4, 4))
            names = ("total", "unrecoverable_rate", "recoverable")
            for name, figure in zip(names, figures):
                figure.savefig(
                    os.path.join(file_dir, f"lissajous_{name}.png"), dpi=300, bbox_inches="tight"
                )
                plt.close(figure)

        rows.append(
            {
                "file": os.path.basename(path),
                "omega": float(recovery.omega),
                "strain_amplitude": float(recovery.amplitudes[0]),
                "stress_amplitude": float(recovery.amplitudes[6]),
                "storage_modulus_solid": float(recovery.trad_mod[2]),
                "loss_modulus_solid": float(recovery.trad_mod[5]),
                "loss_modulus_fluid": float(recovery.trad_mod[4]),
            }
        )

    return pd.DataFrame(rows).sort_values("strain_amplitude").reset_index(drop=True)


def _style_recovery_axes(ax, xlabel, ylabel, title, loc="best"):
    """Apply the shared labels, title and legend style to a recovery plot."""
    ax.set_xlabel(xlabel, fontsize=style.LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=style.LABEL_SIZE)
    ax.set_title(title, fontsize=style.TITLE_SIZE)
    ax.tick_params(which="both", labelsize=style.LABEL_SIZE)
    ax.legend(fontsize=style.LEGEND_SIZE, frameon=False, loc=loc)


def plot_decomposed_moduli(
    summary: pd.DataFrame,
    x_axis: str = "strain",
    title: str | None = None,
    figsize: tuple[float, float] = style.FIGSIZE,
):
    """
    Plot G'_solid, G''_solid and G''_fluid against the oscillation amplitude.

    Parameters
    ----------
    summary : pandas.DataFrame
        Output of :func:`batch_oscillatory_recovery`.
    x_axis : {"strain", "stress"}
        Amplitude shown on the horizontal axis.
    title : str or None
        Axis title.  Defaults to the median angular frequency.
    figsize : tuple
        Figure size in inches.

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    if x_axis not in {"strain", "stress"}:
        raise ValueError("x_axis must be 'strain' or 'stress'")

    if x_axis == "strain":
        x_values = 100 * summary["strain_amplitude"]
        x_label = r"Strain amplitude $\gamma_0$ [%]"
    else:
        x_values = summary["stress_amplitude"]
        x_label = r"Stress amplitude $\sigma_0$ [Pa]"

    figure, axis = plt.subplots(figsize=figsize)
    series = (
        ("storage_modulus_solid", "o-", r"$G'_{\mathrm{solid}}$"),
        ("loss_modulus_solid", "s-", r"$G''_{\mathrm{solid}}$"),
        ("loss_modulus_fluid", "^-", r"$G''_{\mathrm{fluid}}$"),
    )
    for column, marker, label in series:
        axis.plot(
            x_values, summary[column], marker, label=label, lw=style.LINEWIDTH, ms=style.MARKERSIZE
        )

    axis.set_xscale("log")
    axis.set_yscale("log")
    if title is None:
        title = rf"$\omega = {summary['omega'].median():.3g}$ rad/s"
    _style_recovery_axes(axis, x_label, "Modulus [Pa]", title)
    figure.tight_layout()
    return figure, axis
