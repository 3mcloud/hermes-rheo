# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `CompositeMasterCurve(shift_source="complex modulus")` fits the shift
  factors once on `shift_source` and applies them to every quantity, so
  G′, G″ and tan δ share one a_T per state (and one b_T with
  `vertical_shift=True`; dimensionless quantities are not shifted
  vertically). `shift_source=None` keeps independent shifting per quantity.
- `AutomatedMasterCurve(shift_factors=..., vertical_shift_factors=...)`
  applies given shift factors (list in state order or `{state: factor}`)
  without fitting. A missing `"complex modulus"` is computed from the
  storage and loss moduli with a warning. `details["shift_mode"]` and
  `details["shift_source"]` record which shift factors were used.
- `AutomatedMasterCurve` and `CompositeMasterCurve` accept `shift_bounds`,
  the bounds on the shift-factor ratio between neighbouring states
  (previously fixed at the mastercurves default `(1e-2, 1)`, i.e. at most
  two decades per step). After a fit, a warning is raised when a neighbour
  shift sits on a bound other than 1 (the shift may be truncated) or when
  the shifted neighbouring curves overlap less than `min_overlap` (default
  0.1) of their abscissa range. `details["horizontal_shift_bounds"]`,
  `details["shifts_at_bound"]` and `details["neighbour_overlap"]` record the
  checks. Use `shift_bounds=(1e-4, 1)` for time–temperature superposition
  through the glass transition.
- `AutomatedMasterCurve(vertical_shift="entropic")` (and
  `CompositeMasterCurve`) applies the entropic vertical shift
  b_T = T_ref/T (absolute temperatures; density changes neglected) and fits
  only the horizontal shifts. Dimensionless quantities (tan δ, phase angle,
  loss factor) are not shifted; temperatures in °C are converted to K.
  `details["vertical_shift"]` is `"entropic"`.
- `ShiftFactorModel(weighted=True)` fits WLF and Arrhenius to the steps
  Δlog a_T between neighbouring states, weighted by their uncertainties
  from the master-curve fit, so poorly constrained steps count less.
  `WLFModel.fit` and `ArrheniusModel.fit` accept `step_uncertainties`.
- `details["horizontal_step_uncertainties"]` and
  `details["vertical_step_uncertainties"]` hold the uncertainty of each
  shift relative to its neighbour, from which `change_ref` propagates the
  uncertainties to any reference state.
- `FrequencyToTime(equilibrium_modulus=...)` adds the constant that
  `G_from_eta1` misses for solids and for data that do not reach terminal
  flow: η′ = G″/ω has no contribution from the equilibrium modulus or from
  relaxation slower than the data window. `"auto"` estimates it as the
  median of `G_from_eta2 - G_from_eta1` for t between t_max/100 and
  t_max/10; a number can also be given. The value is stored in
  `details["frequency_to_time"]["equilibrium_modulus"]`. The default output
  is unchanged; without it, a warning is raised when G′ > G″ at the lowest
  frequency.
- `RecoveryRheology(max_step_duration=...)` excludes step-function loading
  steps longer than the given duration (and their transient recoveries),
  e.g. where the recoverable strain has levelled off and its rate is not
  resolved. Tutorial 10 uses it for start-up shear.
- `ai_assistants/`: a hermes-rheo skill (`SKILL.md`, Agent Skills format)
  and example project and personal instruction files for AI coding
  assistants (GitHub Copilot, Claude, Cursor, Codex, Databricks Genie Code,
  ...), with per-tool setup instructions.
- `OWChirpAnalysis(control_mode="auto" | "stress" | "strain")` selects the
  stress- or strain-controlled analysis for both Arbitrary Wave and Frequency
  Chirp steps. `"auto"` (default) keeps the decision on the instrument serial
  number (TA HR/DHR prefixes 5343, 5332, 5333 and 0850 → stress). The
  choice and the constants used are stored in `details["control_mode"]`, `details["instrument_correction"]`,
  `details["strain_constant"]`, `details["strain_constant_source"]` and
  `details["recorded_gap"]`.
- `OWChirpAnalysis(instrument_correction=True)` corrects the moduli for the
  instrument. Stress control (HR/DHR): inertia and bearing friction, then
  compliance. Strain control (ARES-G2/G3): compliance only, since the torque
  is measured on the stationary transducer side (validated against TRIOS
  discrete frequency sweeps on ARES-G2/G3 data). The compliance correction is
  Eqs. 15-19 of Hossain et al. (Rheol. Acta 64, 67-79, 2025),
  J'c = J'm - 1/G_max and J''c = J''m with G_max = K_stress/(c·K_strain),
  converted back to G' and G''. New public
  `OWChirpAnalysis.correct_instrument_effects` and
  `OWChirpAnalysis.moduli_owchirp_strain_controlled_corrected`. Constants used
  are in `details["correction_constants"]`, with `details["G_max"]` and
  `details["instrument_compliance"]`; missing header constants are taken as
  zero and listed in `details["correction_constants_missing"]`. ARES
  compliance is `Upper Compliance` + `Lower Compliance`; stress constants in
  Pa/g.cm are converted.
- A warning is logged when the measured G' or G'' exceeds 0.1·G_max, above
  which the compliance correction is necessary (Hossain et al.).
- `OWChirpAnalysis(phase_delay_ms=...)` removes a stress-to-strain time delay
  from stress-controlled (HR/DHR) chirps before the inertia correction
  (Angerman et al., Rheol. Acta 65, 735-744, 2026); otherwise the inertia term
  leaks into G''. `correct_instrument_effects` and
  `moduli_owchirp_stress_controlled_corrected` take `phase_delay` (s). New
  `OWChirpAnalysis.calibrate_phase_delay` fits the delay against a discrete
  frequency sweep, and `OWChirpAnalysis.phase_correct` corrects moduli already
  inertia corrected by TRIOS. The delay used is in `details["phase_delay_ms"]`.
- The OWChirp frequency dataset keeps the uncorrected modulus in
  `raw storage modulus`, `raw loss modulus` and `raw phase angle`, with
  `details["inertia_coefficient"]` (I·K_stress/K_strain, Pa·s²). Under stress
  control a raw phase above 175° (inertia dominated) is logged as a warning.
- Stress-controlled Arbitrary Wave steps record the σOWCh protocol checks of
  Hudson-Kershaw et al. (2024): `details["post_chirp_rest"]`,
  `details["end_strain_rate_ratio"]` (warning above 1 %) and
  `details["oversampling_ratio"]` of the 1024-point wave table (info below 4).
- `TriosRheoReader`: ARES-G3 Arbitrary Wave definitions (`Wave k True ...`
  with A-D variables) and Frequency Chirp steps without `Total length of
  chirp` (uses `Run time`) are parsed.
- `tests/fileio/test_data`: anonymised ARES-G3 (Arbitrary Wave, Frequency
  Chirp, Frequency sweep) and ARES-G2 (Frequency sweep, Arbitrary Wave)
  compliance fixtures.
- `RecoveryRheology(method="step")`: total, unrecoverable and recoverable
  strain rates with respect to experimental time, appended to the step
  results (`recov_anal_data` columns 6-8, the "step results" dataset and the
  Excel export). `plot_step_results(quantity="rate")` plots them.

### Changed
- `mastercurves` (GPL-3.0) is no longer a required dependency, so a plain
  `pip install hermes-rheo` pulls in no GPL-licensed code. Install the new
  `mastercurves` extra (`pip install "hermes-rheo[mastercurves]"`, also in
  `all`) to use `AutomatedMasterCurve` and `CompositeMasterCurve`; without
  it they raise an `ImportError` naming the extra. `mastercurves` is
  imported only when a master curve is built.
- `CompositeMasterCurve` now shares the complex-modulus shift factors
  across quantities by default; previously each quantity was superposed
  independently (now `shift_source=None`).
- The tutorial book is published at
  <https://3mcloud.github.io/hermes-rheo/tutorial_notebooks/> (formerly
  `/tutorials/`, easily confused with the API docs' `tutorials.html`), and the
  API docs' Tutorials page links to it. Tutorial references are generated by
  MyST from DOI links (no duplicated lists); Tutorials 11 and 12 write
  quasi-properties as 𝕍, 𝔾 and clarify the η″(0) term; chirp durations are
  written t_OWC.
- Arbitrary Wave steps on stress-controlled instruments (TA HR/DHR) are now
  analysed like Frequency Chirp steps: FFT of the strain rate,
  G* = iω·σ̃/γ̇̃, with inertia, bearing-friction and compliance correction from
  the TRIOS header (Hudson-Kershaw et al., J. Non-Newton. Fluid Mech. 333,
  105307, 2024). Previously they used σ̃/γ̃ without correction.
- Frequency Chirp steps on strain-controlled instruments (e.g. ARES-G3) now use
  σ̃/γ̃ (then the compliance correction) instead of the strain-rate analysis.
- Strain-controlled Arbitrary Wave steps (ARES-G2) are now corrected for
  geometry compliance when the header constants are available (anonymised
  tutorial files have zero constants and are unchanged).
- `TriosRheoReader`: the ARES `Friction Enabled` setting is stored as
  `details["geometry_friction_enabled"]` (was `geometry_friction_enabled_legacy`)
  and is not used as a bearing friction; `details["geometry_friction"]` is only
  the HR/DHR `Friction` coefficient.
- `OWChirpAnalysis.moduli_owchirp_stress_controlled_IC` is renamed
  `moduli_owchirp_stress_controlled_corrected`; the old name is a deprecated
  alias that emits a `DeprecationWarning`.
- The stress-controlled correction uses the strain constant recorded with the
  step (`strain constant` column, from the actual gap) instead of the header
  value for the nominal gap.
- Recovery rheology docs (Tutorial 10, `recovery_rheology` docstrings and the
  API page) aligned with the hermes-rheo 2.0 paper: time-dependent strain
  decomposition, material functions per protocol (G_rec and η_flow for
  step-function, G′_solid, G″_solid and G″_fluid for oscillatory recovery),
  sign-corrected pairing of forward/reverse runs, solid/fluid notation, and
  γ_rec(t_rec) = γ(t_exp) − γ(t_exp + t_rec). The oscillatory material
  functions are called decomposed moduli (formerly "energy-informed"),
  forward/reverse runs are written γ_0^[±] and the recovery time t_rec.
  Adds the Shi and Rogers (2023) and Tschoegl (1989) references.
- `RecoveryRheologyResult` plots share one layout: the package figure size,
  font sizes and line widths, small frameless legends and no grid.
  `plot_transient` labels the recovered strain, colours the curves by
  t_exp with a colour bar and marks the direction by line style.

### Removed
- `RecoveryRheology`: the `strain_shift_state` parameter. The half-period
  loop is always built from the unshifted pair-averaged strains.

### Fixed
- `MasterCurveMeasurement.change_ref` propagates the shift uncertainties
  from the fitted neighbour steps for any reference state and on repeated
  calls. mastercurves' `change_ref` used the wrong step for states below the
  reference and left the uncertainties unchanged after the first call. With
  `vertical_shift=True`, `change_ref` no longer fails with a `ValueError`
  about an inhomogeneous array. A reference that is not one of `states` now
  raises a `ValueError` naming the nearest state instead of being ignored.
- `RecoveryRheology(method="oscillatory")`: the loss moduli G″_tot,
  G″_solid and G″_fluid are 2⟨γ̇_x σ⟩/(ω γ_0²) and the Fourier G″ is the
  out-of-phase stress over the strain amplitude. Both carried an extra
  1/ω in 2.0.0 (units of Pa·s), which inflated them by 1/ω (≈3.2× at
  0.316 rad/s) while still agreeing with each other. The storage moduli are
  unchanged. Adds the Burgeson and Rogers (2024) reference.
- `OWChirpAnalysis.moduli_owchirp_stress_controlled_corrected`: the strain rate is a
  central difference instead of a forward difference, which lagged half a
  sample and lowered the phase angle by ω·Δt/2 (≈3.5° at 60 rad/s and
  488 pts/s).
- `OWChirpAnalysis`: each Arbitrary Wave step uses its own wave definition, so
  `details["strain_applied"]` reports that step's amplitude; previously every
  step after the first used the definition of `Arbitrary Wave - 1`.
- `TriosRheoReader`: DHR/HR files without a repeat count no longer duplicate
  the Arbitrary Wave definitions (`Arbitrary Wave - N` keys now match the steps).
- `TriosRheoReader` / `OWChirpAnalysis`: Frequency Chirp steps whose band is
  written as `Angular frequency 0.6 rad/s to 60.0 rad/s` (e.g. HR-30) are
  parsed; previously the band was NaN and no moduli were returned.
- `OWChirpAnalysis`: Frequency Chirp steps whose header sampling rate is
  missing or wrong (ARES-G3 reports 1 pts/s) use the rate of the recorded time
  column.
- `TriosRheoReader`: geometry metadata is read from the `[Geometry: Standard]`
  and `[Geometry: Extended]` sections, so `geometry_name` is no longer the
  sample name and HR friction flags are not taken as the friction value.
- `TriosRheoReader`: Arbitrary Wave definitions are keyed by the data-step
  names (e.g. `Arbitrary Wave - 2` after `Frequency - 1`), so
  `details["strain_applied"]` is correct when other steps precede them.
- `RecoveryRheologyResult.plot_transient` measures the recovered strain from
  the end of the deformation, γ_rec(t_r) = γ_tot(t_exp) − γ(t_r), instead
  of from the first recovery point, so the instantaneous recoil is included
  and the recovery time starts at the end of the deformation.

## [2.0.0]

### Changed
- `AutomatedMasterCurve` returns a piblin `Measurement` (`MasterCurveMeasurement`):
  a dataset of the shifted data and a dataset of shift factors versus state;
  `details` hold method (mastercurves, Lennon et al. 2023,
  doi:10.1017/dce.2023.3), reference state, shift results and software. The
  `mastercurves` object is available as `.master_curve`; `states`/`hparams`
  are kept. `CompositeMasterCurve` returns a `MasterCurveSet`. New
  `ref_state_idx` argument. `AutomatedMasterCurve._state_to_condition` was
  replaced by the shared `summarize_state` used by `StatesToConditions`.
- `FitModel` now returns a piblin `Measurement` (one-dimensional composite
  dataset with measured and fitted arrays; `details` hold model, parameters,
  goodness of fit, method, references, software). Fit results and `plot()`
  remain available on the transform instance, not the return value.
- `MutationNumber` handles correlated OWCh (TORCh) steps and returns one
  measurement per frequency with time, mutation number, angular frequency
  and temperature.
- Requires Python 3.10–3.13 and `piblin>=0.0.3`.
- `TriosRheoReader` sets per-method default coordinates at read time (for
  example `strain = f(time)` for creep). Pass
  `default_coords="legacy-temperature"` to restore the previous behaviour.
- `FitModel` defaults to `model=None`; pyRheo is optional and imported lazily.
- Tutorial notebooks 1 and 5 renamed without the leading space.

### Added
- `RelaxationSpectrum`: continuous and discrete relaxation spectra from
  `G(t)` or `G'(ω), G''(ω)` with a `domain={"time", "frequency"}` argument.
  The pyReSpect solvers (Shanbhag, MIT) are vendored in `hermes_rheo._vendor`.
- `FrequencyToTime`: relaxation modulus `G(t)` from oscillatory data, following
  the interval-slope reconstruction of i-Rheo-Tempo
  (Ramírez and Tassieri, J. Rheol. 70, 1089 (2026),
  doi:10.1122/8.0001232; code: doi:10.5525/gla.researchdata.2230).
- `OWChirpAnalysis`: the OWChirp / Frequency Chirp FFT moduli extraction,
  split out of `RheoAnalysis`.
- `Kymograph`: two-dimensional maps of any quantity, for example temperature ×
  frequency for TORCh data, with free choice of axes (`x`, `y`, `log_x`,
  `log_y`) and colour range (`vmin`, `vmax`); `to_measurement()` returns a
  piblin `Measurement`.
- `TemperatureRampAnalysis` (`TemperatureRampMeasurement`): Tg from the
  tan δ peak (default), the storage modulus onset and inflection, or both
  (`tg_method`). The tan δ peak detection is robust to several peaks: Tg is
  the most prominent one and secondary relaxations are listed in
  `tan_delta_peaks`. The test frequency is read from the data and reported in
  `details`; `summary()`, `tg_values` and `plot_onset()` report the results.
- `RecoveryRheology`: oscillatory and step-function recovery rheology
  (step strain, creep, start-up shear). Steps are paired by duration, and
  points flagged invalid by RheoCompass are skipped.
- `SplitTemperatureSweep` and the WLF and Arrhenius shift-factor models.
- `FitModel`: classical and fractional viscoelastic models through pyRheo,
  plus a built-in multi-mode Maxwell fit.
- `hermes_rheo.lve_models`: linear viscoelastic models that simulate SAOS,
  creep and stress relaxation and return piblin measurements with full
  metadata (`simulated=True`, model, parameters, grid, references).
  Classical: Maxwell, multi-mode Maxwell, Kelvin–Voigt, Jeffreys.
  Fractional: SpringPot, fractional Maxwell (gel, liquid, general),
  fractional Kelvin–Voigt, fractional Zener. Entry point: `Protocols`.
  Creep and relaxation of the fractional models come from numerical Laplace
  inversion (Talbot) and are cross-checked against pyRheo
  (Bonfanti et al., Phys. Fluids 32, 2020; Garrappa, SIAM J. Numer. Anal. 2015).
- `hermes_rheo.visualization`: unit-aware plotting helpers (van Gurp–Palmen,
  Cole–Cole, master curves, mutation number, Tg from the storage modulus,
  spectra, OWChirp animation) with a shared style.
- `RheoCompassReader` for Anton Paar RheoCompass `.csv` exports.
- `hermes_rheo.read_file`, which accepts `file_reader=` (public piblin does not).
- All readers and transforms are importable from `hermes_rheo`.
- Tutorials 1–13 and the data they use; Sphinx API docs and a MyST tutorial book.
- Test suite, ruff configuration, uv-based development workflow and CI on
  Linux, macOS and Windows.

### Deprecated
- `RheoAnalysis`: use `OWChirpAnalysis`. It remains as a subclass that emits a
  `DeprecationWarning` and will be removed in a future major release.

### Fixed
- `StatesToConditions` and `MutationNumber` keep the active independent
  variable instead of assuming `temperature`.
- `OWChirpAnalysis.parse_value_with_prefix` no longer accepts a literal space
  as a unit prefix.
- `RheoCompassReader` records `source_disk_directory` and `source_file_name`.
- `TriosRheoReader` no longer applies the file metadata and notes twice.

### Migration

```python
# 1.x
from hermes_rheo.transforms.rheo_analysis import RheoAnalysis
pipeline = RheoAnalysis() + AutomatedMasterCurve(...)

# 2.0
from hermes_rheo.transforms.owchirp_analysis import OWChirpAnalysis
pipeline = OWChirpAnalysis() + AutomatedMasterCurve(...)
```

Reading mixed-method TRIOS files with the old coordinate convention:

```python
TriosRheoReader().data_from_filepath(
    "mixed.txt",
    create_composite_datasets=True,
    default_coords="legacy-temperature",
)
```

Install pyRheo only if you use its models in `FitModel`:

```bash
pip install git+https://github.com/mirandi1/pyRheo.git
```

[2.0.0]: https://github.com/3mcloud/hermes-rheo/compare/v1.3.1...v2.0.0
