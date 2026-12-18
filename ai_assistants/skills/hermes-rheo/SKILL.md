---
name: hermes-rheo
description: Use hermes-rheo (import name `hermes_rheo`) to analyse rheological data in Python notebooks or scripts. It reads TA Instruments TRIOS .txt and Anton Paar RheoCompass .csv exports and provides OWChirp (optimally windowed chirp) analysis, time–temperature and time–cure superposition, WLF/Arrhenius shift-factor fits, viscoelastic model fitting (classical, fractional, multi-mode Maxwell), the relaxation modulus G(t) from G′ and G″, relaxation spectra, the glass transition temperature from temperature ramps, the mutation number, kymographs, recovery rheology, van Gurp–Palmen and Cole–Cole plots, and Excel export. Use it whenever the user works with rheometer data or viscoelastic moduli, before writing any custom parsing, FFT, shifting or fitting code.
---

# hermes-rheo

`hermes-rheo` reads rheometer exports into a common data model and
provides tested implementations of published analysis methods. Use these
building blocks instead of re-implementing them.

- Import name `hermes_rheo`; PyPI distribution `hermes-rheo`; Python 3.10–3.13.
- Built on [`piblin`](https://github.com/3mcloud/piblin): readers return
  `piblin` collections, and transforms take and return them.
- Docs: <https://3mcloud.github.io/hermes-rheo/>.
  Tutorials: <https://3mcloud.github.io/hermes-rheo/tutorial_notebooks/>
  (notebooks in `tutorial_notebooks/` of <https://github.com/3mcloud/hermes-rheo>).

## 1. Rules

1. **Check hermes-rheo first.** To read a rheometer file, compute moduli
   from a chirp, build a master curve, fit a model or find Tg, use the tool
   from the table in section 5. Do not write your own TRIOS/RheoCompass
   parser, chirp FFT, curve shifting, WLF fit or Tg detection.
2. **Do not invent API.** Use only the classes, arguments and attributes
   in this file. Check anything else in the user's environment
   (`help(...)`, `inspect.signature(...)`, `dataset.data_array_names`,
   `measurement.details.keys()`). If it does not exist, say so and write
   plain NumPy/pandas/matplotlib code.
3. **Use exact column names.** They are lowercase strings
   (`"storage modulus"`, `"angular frequency"`, `"temperature"`,
   `"tan(delta)"`). Print `dataset.data_array_names` before using one.
4. **Pass `create_composite_datasets=True`** to `read_file` for TRIOS and
   RheoCompass files.
5. **Take units from the data.** Moduli can be in Pa, kPa or MPa
   depending on the export; use `dataset.data_array_units` or
   `hermes_rheo.visualization.get_unit`.
6. **Prefer the built-in exporters** (`.to_excel(...)`) and the plot
   helpers in `hermes_rheo.visualization`.
7. **Do not modify raw data.** Write outputs to a separate folder.

## 2. Installation

```bash
pip install hermes-rheo                 # or: uv pip install hermes-rheo
pip install "hermes-rheo[mastercurves]" # AutomatedMasterCurve / CompositeMasterCurve
pip install "hermes-rheo[notebooks]"    # SciencePlots style and video export
```

`AutomatedMasterCurve` and `CompositeMasterCurve` need the
`mastercurves` extra (GPL-3.0, so not installed by default). Without it
they raise an `ImportError` naming the extra; every other tool works.

In a notebook, use `%pip install ...` and restart the kernel if
`hermes_rheo` was already imported (on Databricks:
`dbutils.library.restartPython()`). If the machine has no internet
access, ask the user how packages are provided.

`FitModel` with a classical or fractional model (`"Maxwell"`,
`"FractionalZener"`, ...) needs [pyRheo](https://github.com/mirandi1/pyRheo)
(GPL-3.0, not on PyPI). Without it, only the built-in multi-mode Maxwell
model (`FitModel(model="custom", model_name="MultiModeMaxwell")`) is
available.

```bash
pip install git+https://github.com/mirandi1/pyRheo.git
```

### Paths

`read_file` takes a local path (`str` or `pathlib.Path`). Ask the user
where the data is; do not invent paths.

- **Colab:** mount Drive and use `/content/drive/MyDrive/...` paths.
- **Databricks:** use Unity Catalog volume paths (`/Volumes/...`) or
  workspace files; legacy DBFS needs `/dbfs/...`, not `dbfs:/...`. Read
  instrument files with hermes-rheo, not Spark.
- **Cloud object storage (S3, Azure Blob, GCS):** download or mount the
  file first; `read_file` does not take URLs.
- **Scripts and batch jobs:** call `matplotlib.use("Agg")` and save
  figures with `fig.savefig(...)`.

## 3. Data model

```
read_file(...) ─► ExperimentSet / MeasurementSet       (one file)
                     .measurements ─► list[Measurement] (one per TRIOS step / RheoCompass interval)
                        .conditions  dict, e.g. {"method": "Step name\tFrequency sweep (150.0 °C)"}
                        .details     dict, e.g. sample name, instrument serial number, run date
                        .datasets    list ─► datasets[0] is a OneDimensionalCompositeDataset
                                             .data_array_names  ["temperature", "angular frequency", "storage modulus", ...]
                                             .data_array_units  ["°C", "rad/s", "MPa", ...]
                                             .data_arrays       NumPy arrays, same order
                                             active pair: .x_name/.x_values/.x_unit, .y_name/.y_values/.y_unit
```

- A **composite dataset** holds all columns of a step. One x/y pair is
  active and is used by `.visualize()`, `.x_values`, `.y_values` and
  `to_csv`. The reader chooses it from the test type (frequency sweep:
  `storage modulus` vs `angular frequency`; creep: `strain` vs `time`).
  Change it with `dataset.switch_coordinates("angular frequency", "loss modulus")`.
- Temperature is usually a **column** (`"temperature"`), not a condition.
  `StatesToConditions` copies it into `conditions`.
- After `OWChirpAnalysis`, each measurement has two datasets:
  `datasets[0]` holds the moduli against angular frequency and
  `datasets[1]` the time-domain signals.

Access columns by name, not by position:

```python
def columns(dataset):
    """Return {name: array} and {name: unit} for a composite dataset."""
    return (dict(zip(dataset.data_array_names, dataset.data_arrays)),
            dict(zip(dataset.data_array_names, dataset.data_array_units)))

col, unit = columns(experiment.measurements[0].datasets[0])
col["storage modulus"], unit["storage modulus"]
```

## 4. Reading files

```python
from pathlib import Path
from hermes_rheo import read_file, TriosRheoReader, RheoCompassReader

experiment = read_file(Path("data") / "frequency_sweep_tts.txt",
                       file_reader=TriosRheoReader,
                       create_composite_datasets=True)
for m in experiment.measurements:
    ds = m.datasets[0]
    print(m.conditions["method"], "|", ds.dependent_variable_name, "vs", ds.independent_variable_name)
```

| Instrument software | Reader |
|---|---|
| TA Instruments TRIOS `.txt` | `TriosRheoReader` |
| Anton Paar RheoCompass `.csv` | `RheoCompassReader` |

- **TRIOS export:** *Send To LIMS* (TRIOS 5 and earlier) or *Export → To
  Plain Text (full)* (TRIOS 6 and later). The plain *To Plain Text* export
  drops the step metadata and cannot be parsed. If parsing fails, ask how
  the file was exported.
- **Files with different test types** (e.g. amplitude sweep, frequency
  sweep and flow ramp): pass `to_experiments=False` to get a
  `MeasurementSet` in which each step keeps its own axes, or pass
  `default_coords="uniform"` to keep an `ExperimentSet`.
- **Select steps** by method name after reading:
  `[m for m in exp.measurements if "Frequency sweep" in m.conditions["method"]]`.
- Without `file_reader`, `read_file` uses `TriosRheoReader` for `.txt`
  and `RheoCompassReader` for `.csv`.
- Other formats have no reader. Load them with pandas and use the
  raw-array routes in sections 6.2 and 6.6.

## 5. Task → tool

Analysis classes are **transforms**: construct with settings, call on the
data, and chain with `+`.

```python
result = Transform(settings)(data)
result = (TransformA() + TransformB(settings))(data)
```

| Task | Tool | Input | Output |
|---|---|---|---|
| G′, G″ from OWChirp (Arbitrary Wave or Frequency Chirp) steps | `OWChirpAnalysis()` | TRIOS file with chirp steps | per measurement: `datasets[0]` moduli vs `angular frequency`, `datasets[1]` time-domain signals |
| Design an OWChirp waveform for TRIOS Arbitrary Wave | `OWChirpGeneration(...)` | waveform parameters | `.print_parameters()`, `.to_txt(folder)`, `.visualize(...)` |
| Master curve of one quantity (time–temperature or time–cure) | `AutomatedMasterCurve(state=..., x=..., y=...)` | sweeps at different temperatures or times | `MasterCurveMeasurement` |
| Master curves of several quantities with shared shift factors | `CompositeMasterCurve(n_curves=..., y_quantities=[...])` | same | `MasterCurveSet`; `.get_mastercurve("loss modulus")` |
| WLF or Arrhenius fit of shift factors | `ShiftFactorModel(model="WLF" / "Arrhenius")` (from `hermes_rheo.transforms`) | `MasterCurveMeasurement` | `.print_parameters()`, `.predict(T)` |
| Split one multi-temperature sweep into isotherms | `SplitTemperatureSweep()` | sweep(s) | one measurement per temperature |
| Fit a viscoelastic model to G′ and G″, or to G(t) | `FitModel(model_name="FractionalZener" / "Maxwell" / ...)`; `FitModel(model="custom", model_name="MultiModeMaxwell", n_modes=...)` | one measurement or master curve | measurement with `fitted storage modulus`, `fitted loss modulus`; `details["parameters"]`, `details["goodness_of_fit"]` |
| Relaxation modulus G(t) from G′(ω) and G″(ω) | `FrequencyToTime()` | `angular frequency`, `storage modulus`, `loss modulus` on one grid | measurement with `time`, `G_from_eta1`, `G_from_eta2` |
| Continuous and discrete relaxation spectra | `RelaxationSpectrum(domain="frequency")` or `RelaxationSpectrum(domain="time", relaxation_name=...)` | G′ and G″, or G(t) | `transform.result` (`.s`, `.H`, `.tau`, `.g`) |
| Tg from a temperature ramp (tan δ peak, G′ onset) | `TemperatureRampAnalysis(steps_to_merge=[...], tg_method="tan_delta" / "storage_modulus" / "both")` | TRIOS temperature ramp | `TemperatureRampMeasurement`: `.tg`, `.tg_values`, `.summary()`, `.plot_onset()`, `.to_excel(path)` |
| Mutation number | `MutationNumber(dependent_variable="complex modulus")` | `OWChirpAnalysis` output or TORCh file | `MutationNumberMeasurementSet`; `details["mutation_number_max"]` per measurement |
| Map of a quantity over temperature and frequency | `Kymograph("tan(delta)", x="temperature", y="angular frequency")` | TORCh or multi-temperature data | `KymographResult`: `.plot()`, `.plot_slice_at_x([...])`, `.slice_at_y(...)`, `.to_excel(path)` |
| Recoverable and unrecoverable strain | `RecoveryRheology(method="oscillatory", omega=...)` or `RecoveryRheology(method="step")` | RheoCompass recovery file | `.result`: `.plot_lissajous()`, `.plot_step_results()`, `.plot_transient()`, `.to_excel(path)` |
| Copy a measured state (e.g. mean temperature) into `conditions` | `StatesToConditions(state="temperature", method="average")` | measurements | same measurements |
| Synthetic SAOS, creep or stress-relaxation data | `hermes_rheo.lve_models` (`MaxwellModel`, `FractionalZenerModel`, ...) with `Protocols.saos` / `.creep` / `.stress_relaxation` | model and x grid | `Measurement` accepted by all transforms |
| van Gurp–Palmen and Cole–Cole plots | `plot_vgp`, `plot_cole_cole` (from `hermes_rheo.visualization`) | set of sweeps | `(fig, ax)` |

`RheoAnalysis` is a deprecated alias of `OWChirpAnalysis`; use
`OWChirpAnalysis` in new code.

## 6. Recipes

Notebook header:

```python
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hermes_rheo import read_file, TriosRheoReader, RheoCompassReader
from hermes_rheo.visualization import use_science_style, get_unit, axis_label

use_science_style()                 # needs the [notebooks] extra
warnings.filterwarnings("ignore")   # optimiser messages from master curves and fits
warnings.filterwarnings("default", module="hermes_rheo")   # keep hermes-rheo data checks
DATA = Path("data")                 # ask the user where the files are
RESULTS = DATA.parent / "results"; RESULTS.mkdir(parents=True, exist_ok=True)
```

### 6.1 Plotting a step

```python
exp = read_file(DATA / "frequency_sweep.txt", file_reader=TriosRheoReader,
                create_composite_datasets=True)
ds = exp.measurements[0].datasets[0]
print(ds.data_array_names)

fig, ax = ds.visualize(marker="o")               # active pair
ds.switch_coordinates("angular frequency", "complex viscosity")
fig, ax = ds.visualize(marker="s")
ax.set_xscale("log"); ax.set_yscale("log")

fig, ax = plt.subplots()                         # overlay measurements
for m in exp.measurements:
    d = m.datasets[0]
    d.switch_coordinates("angular frequency", "storage modulus")
    d.visualize(axes=ax, marker="o", linestyle="none")
ax.set_xscale("log"); ax.set_yscale("log")
```

### 6.2 OWChirp analysis

```python
from hermes_rheo import OWChirpAnalysis
from hermes_rheo.visualization import OWChirpVisualizer

raw = read_file(DATA / "owchirp.txt", file_reader=TriosRheoReader, create_composite_datasets=True)
chirp = OWChirpAnalysis()(raw)

viz = OWChirpVisualizer(chirp)
viz.plot_waves(steps=[0, 5, 10])     # strain and stress of selected chirps
viz.plot_fourier(step=0)             # spectra and G′, G″ of one chirp
# viz.to_video(str(RESULTS), fps=2)  # needs the [notebooks] extra

moduli = chirp.measurements[0].datasets[0]
signals = chirp.measurements[0].datasets[1]
```

- `control_mode="auto"` (default) selects the stress-controlled analysis
  for TA HR and DHR rheometers and the strain-controlled analysis
  otherwise (ARES-G2/G3); `"stress"` or `"strain"` forces it.
- `instrument_correction=True` (default) corrects the moduli with the
  constants in the TRIOS header: compliance under strain control;
  inertia, bearing friction and compliance under stress control. The
  uncorrected values are kept in the `raw storage modulus`,
  `raw loss modulus` and `raw phase angle` columns, and the constants in
  `details` (`"G_max"`, `"correction_constants"`, ...).
- `phase_delay_ms` (optional, default 0) removes the stress–strain time delay
  of stress-controlled instruments before the inertia correction. It depends
  on the instrument and chirp protocol, not the sample: calibrate it once
  with `OWChirpAnalysis.calibrate_phase_delay` against a discrete frequency
  sweep and reuse it. The raw columns are never corrected. `OWChirpAnalysis.phase_correct`
  applies the same correction to moduli already corrected for inertia by
  TRIOS.
- `owchirp_waiting_time` selects the part of the signal used for the FFT
  (default `"before_signal"`, which drops the waiting time before the chirp).

If the user has only time, strain and stress arrays (no TRIOS file), use
the hermes-rheo FFT routine for strain-controlled data:

```python
import pandas as pd

df = pd.read_excel("chirp.xlsx")
strain = df["Shear Strain"].to_numpy()
stress = df["Shear Stress"].to_numpy()
fs = 1.0 / np.median(np.diff(df["Time"].to_numpy()))   # sampling rate, 1/s
w1, w2 = 1.0, 100.0                                     # chirp band, rad/s
omega, strain_ft, stress_ft, Gp, Gpp, Gstar = OWChirpAnalysis.moduli_owchirp_strain_controlled(
    strain, stress, fs, w1, w2)
```

Ask the user for the frequency band and the waiting time if they are not
known. To remove a baseline first, use
`OWChirpAnalysis().filter_signal(t_w, time, signal, method=...)`, which
subtracts the mean over the waiting time (`"tw"`), over the chirp
(`"chirp"`) or both (`"all"`).

### 6.3 Time–temperature superposition and WLF fit

```python
from hermes_rheo import AutomatedMasterCurve
from hermes_rheo.transforms import ShiftFactorModel
from hermes_rheo.visualization import plot_master_curve, plot_shift_factors

sweeps = read_file(DATA / "frequency_sweep_tts.txt", file_reader=TriosRheoReader,
                   create_composite_datasets=True)
mc = AutomatedMasterCurve(state="temperature", state_mode="average",
                          x="angular frequency", y="storage modulus",
                          shift_bounds=(1e-4, 1))(sweeps)   # up to 4 decades per step (near Tg)
# OWChirp data: (OWChirpAnalysis() + AutomatedMasterCurve(...))(raw)
print(mc.details["shifts_at_bound"], mc.details["neighbour_overlap"])

T_REF = 20
mc.change_ref(min(mc.states, key=lambda T: abs(T - T_REF)))   # must be one of mc.states
fig, axes = plot_master_curve(mc)

wlf = ShiftFactorModel(model="WLF", weighted=True)(mc)   # or model="Arrhenius"
wlf.print_parameters()
fig, ax = plot_shift_factors(wlf)

curve = mc.datasets[0]      # reduced frequency a_T·ω and the shifted quantity
shifts = mc.datasets[1]     # temperature and horizontal shift factor
mc.to_excel(RESULTS / "master_curve.xlsx")
```

- Several quantities with shared shift factors:
  `CompositeMasterCurve(n_curves=3, y_quantities=["storage modulus", "loss modulus", "tan(delta)"], state="temperature", x="angular frequency")(sweeps)`;
  call `change_ref` on each of `result.measurements`; select one with
  `result.get_mastercurve("loss modulus")`. The shift factors are fitted
  once on `shift_source` (default `"complex modulus"`, computed from G′ and
  G″ with a warning if the column is missing) and applied to every
  quantity. `shift_source="tan(delta)"` uses tan δ instead;
  `shift_source=None` fits each quantity independently (each gets its own
  a_T). `details["shift_mode"]` / `details["shift_source"]` record the choice.
- Apply known shift factors without fitting:
  `AutomatedMasterCurve(y="loss modulus", shift_factors={T: a_T, ...})`
  (or a list in sorted state order; `vertical_shift_factors=` likewise).
- `shift_bounds` bounds the shift-factor ratio between neighbouring states
  (default `(1e-2, 1)`: at most two decades per step, one direction). Use
  `(1e-4, 1)` for time–temperature superposition through Tg; keep the
  default for time–cure superposition. hermes-rheo warns when a step sits on
  a bound (`details["shifts_at_bound"]`) or when neighbouring shifted curves
  overlap less than `min_overlap=0.1` (`details["neighbour_overlap"]`); tell
  the user, since those shifts are not determined by the data.
- Set `vertical_shift=True` only if the curves are also shifted vertically
  (default `False`); it fits a free b_T per state. For the usual entropic
  correction of polymer moduli use `vertical_shift="entropic"`:
  b_T = T_ref/T in kelvin (°C converted; density neglected), only a_T is
  fitted, and tan δ / phase angle are never shifted vertically. It needs a
  temperature `state`.
- `ShiftFactorModel(weighted=True)` fits WLF / Arrhenius to the steps
  between neighbouring states, weighted by their fit uncertainties
  (`details["horizontal_step_uncertainties"]`), so poorly constrained steps
  count less. It needs a master curve, not a `(T, a_T)` tuple.
- For one sweep step that spans several temperatures, apply
  `SplitTemperatureSweep()` first.

### 6.4 Time–cure superposition

```python
mc = (OWChirpAnalysis() + AutomatedMasterCurve(
    state="time", state_mode="first point",
    x="angular frequency", y="complex modulus",
    vertical_shift=False, reverse_data=True))(raw)
mc.change_ref(mc.states[-1])
plot_master_curve(mc, cmap="viridis", lowest_on_top=False)
shift_uncertainty = mc.details["horizontal_shift_uncertainties"]
```

### 6.5 Model fitting

```python
from hermes_rheo import FitModel
from hermes_rheo.visualization import plot_model_fit

np.random.seed(0)                              # pyRheo uses random initial guesses
sweep = exp.measurements[0]                    # one measurement with G′ and G″
fit = FitModel(model_name="FractionalZener")   # needs pyRheo
fitted = fit(sweep)
print(fitted.details["parameters"], fitted.details["goodness_of_fit"])
fig, ax = plot_model_fit(fit)                  # pass the transform, not `fitted`

prony = FitModel(model="custom", model_name="MultiModeMaxwell", n_modes=6)(sweep)   # no pyRheo
```

- Master curve: `(OWChirpAnalysis() + CompositeMasterCurve(...) + FitModel(...))(raw)`.
  `FitModel` puts G′ and G″ on one frequency grid (`n_interp` points).
- G(t): `FitModel(domain="relaxation", model_name="FractionalMaxwell")` on
  the output of `FrequencyToTime` (default `relaxation_name="G_from_eta1"`;
  use `FrequencyToTime(equilibrium_modulus="auto")` for solids), or
  `relaxation_name="relaxation modulus"` for measured data.

### 6.6 Relaxation modulus and relaxation spectrum

```python
from hermes_rheo import FrequencyToTime, RelaxationSpectrum
from hermes_rheo.visualization import plot_relaxation_spectrum

gt = FrequencyToTime()(sweep)        # columns: time, G_from_eta1, G_from_eta2
t, g1, g2 = gt.datasets[0].data_arrays

# solid, or G' > G'' at the lowest frequency: add the equilibrium modulus
gt = FrequencyToTime(equilibrium_modulus="auto")(sweep)
print(gt.details["frequency_to_time"]["equilibrium_modulus"])

rs = RelaxationSpectrum(domain="frequency")
rs(sweep)
spec = rs.result                     # continuous: spec.s, spec.H; discrete: spec.tau, spec.g
fig, ax = plot_relaxation_spectrum(spec)
```

`G_from_eta1` comes from η′ = G″/ω, which has no contribution from the
equilibrium modulus Ge. For a solid, or data that do not reach terminal
flow, it is G(t) minus a constant. `equilibrium_modulus="auto"` estimates
that constant from `G_from_eta2 - G_from_eta1` at long times and adds it to
`G_from_eta1` (a number can also be given). `RelaxationSpectrum(domain="time")`
and `FitModel(domain="relaxation")` read `G_from_eta1`, so set it before
them. `G_from_eta2` keeps Ge but is noisy at short times.

Both transforms need G′ and G″ on the same frequency grid in one dataset.
The output of `FitModel` satisfies this. A `CompositeMasterCurve` result
does not: interpolate G′ and G″ onto a common grid and build a
measurement (as in tutorials 12 and 13):

```python
from piblin.data import Measurement, OneDimensionalCompositeDataset

master = Measurement(datasets=[OneDimensionalCompositeDataset(
    data_arrays=[w, gp, gpp],
    data_array_names=["angular frequency", "storage modulus", "loss modulus"],
    data_array_units=["rad/s", "Pa", "Pa"],
    default_independent_name="angular frequency",
    default_dependent_name="storage modulus")])
```

### 6.7 Glass transition from a temperature ramp

```python
from hermes_rheo import TemperatureRampAnalysis
from hermes_rheo.visualization import plot_tg_onset

ramp_file = read_file(DATA / "temp_ramp.txt", file_reader=TriosRheoReader,
                      create_composite_datasets=True)
ramp = TemperatureRampAnalysis(
    steps_to_merge=["Temperature Ramp"],     # step names in the TRIOS file
    use_temps=[-50, 0, 25, 100],             # optional: values at these temperatures
    properties=["storage modulus", "loss modulus", "tan(delta)"],
    tg_method="both",                        # "tan_delta" (default), "storage_modulus" or "both"
)(ramp_file)
print(ramp.summary())
print(ramp.tg, ramp.tg_values, ramp.details["tg_unit"])
fig, axes = plot_tg_onset(ramp)              # needs "storage_modulus" or "both"
ramp.to_excel(RESULTS / "tg_results.xlsx")
```

### 6.8 Mutation number, kymographs, van Gurp–Palmen and Cole–Cole plots

```python
from hermes_rheo import MutationNumber, Kymograph
from hermes_rheo.visualization import plot_vgp, plot_cole_cole, plot_mutation_number

mu = (OWChirpAnalysis() + MutationNumber(dependent_variable="complex modulus"))(raw)
fig, axes = plot_mutation_number(mu, show_all_frequencies=True)

torch = read_file(DATA / "torch.txt", file_reader=TriosRheoReader, create_composite_datasets=True)
k = Kymograph("tan(delta)", x="temperature", y="angular frequency")(torch)
fig, ax = k.plot(colormap="turbo")
k.plot_slice_at_x([0, 25, 80])
k.to_excel(RESULTS / "kymograph.xlsx")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plot_vgp(sweeps, ax=axes[0])
plot_cole_cole(sweeps, ax=axes[1])
```

### 6.9 Recovery rheology (RheoCompass)

```python
from hermes_rheo import RecoveryRheology

osc = read_file(DATA / "recovery_oscillatory.csv", file_reader=RheoCompassReader,
                create_composite_datasets=True)
rec = RecoveryRheology(method="oscillatory", omega=0.316)(osc).result
rec.plot_lissajous()
rec.to_excel(RESULTS / "recovery.xlsx")

creep = read_file(DATA / "creep_recovery.csv", file_reader=RheoCompassReader,
                  create_composite_datasets=True)
step = RecoveryRheology(method="step")(creep).result
step.plot_step_results()
step.plot_transient(logx=False)
```

For a folder of amplitude-sweep recovery files:
`from hermes_rheo.transforms.recovery_rheology import batch_oscillatory_recovery, plot_decomposed_moduli`.

### 6.10 OWChirp waveform design

```python
from hermes_rheo import OWChirpGeneration

sig = OWChirpGeneration(output_file_name="owchirp_parameters.txt", waiting_time=1.0,
                        signal_duration=14.0, signal_amplitude=8.5e-5,
                        initial_frequency=0.3, final_frequency=60.0,   # rad/s
                        tapering_parameter=0.1, initial_phase_shift=0.0)
sig.print_parameters()
sig.to_txt(RESULTS)                  # segment expressions for TRIOS Arbitrary Wave
sig.visualize(display_r0=True, filepath=RESULTS)
```

## 7. Export

| What | How |
|---|---|
| Master curve | `mc.to_excel("file.xlsx")` |
| Temperature ramp and Tg | `ramp.to_excel("file.xlsx")` |
| Kymograph | `k.to_excel("file.xlsx")` |
| Recovery rheology | `rec.to_excel("file.xlsx")` |
| All columns of a dataset | `dataset_to_frame(ds)` below |
| Fit parameters | `pd.Series(fitted.details["parameters"])` |
| Figures | `fig.savefig(path, dpi=300, bbox_inches="tight")`, or `save=path` in the `plot_*` helpers |

```python
import pandas as pd

def dataset_to_frame(ds):
    """All columns of a composite dataset, with units in the headers."""
    return pd.DataFrame({f"{n} [{u}]": a for n, u, a in
                         zip(ds.data_array_names, ds.data_array_units, ds.data_arrays)})

with pd.ExcelWriter(RESULTS / "all_steps.xlsx") as xl:
    for i, m in enumerate(exp.measurements):
        dataset_to_frame(m.datasets[0]).to_excel(xl, sheet_name=f"step_{i + 1}", index=False)
```

`dataset.to_csv(path)` and `dataset.to_pandas()` export only the active
x/y pair, and `to_csv` writes no header. Use `dataset_to_frame` for
complete tables.

## 8. Plot helpers (`hermes_rheo.visualization`)

All return `(fig, ax)` or `(fig, axes)`; most accept `ax=`.

| Function | Input |
|---|---|
| `plot_master_curve(mc, cmap="coolwarm", show_gp=True, save=None)` | `AutomatedMasterCurve` result, or one master curve of a `CompositeMasterCurve` result |
| `plot_shift_factors(shift_model, ax=None)` | fitted `ShiftFactorModel` |
| `plot_model_fit(fit_model, show_residuals=False)` | the applied `FitModel` transform |
| `plot_mutation_number(mu, show_all_frequencies=False, threshold=0.15)` | `MutationNumber` result |
| `plot_tg_onset(ramp, xlim=None)` | `TemperatureRampAnalysis` result (`tg_method` `"storage_modulus"` or `"both"`) |
| `plot_relaxation_spectrum(result, ax=None)`, `plot_spectrum_diagnostics(result)` | `RelaxationSpectrum(...).result` |
| `plot_vgp(data, ax=None)`, `plot_cole_cole(data, ax=None)` | `ExperimentSet`, `MeasurementSet` or `Measurement` |
| `OWChirpVisualizer(chirp)`: `.plot_waves`, `.plot_fourier`, `.save_frames`, `.to_video` | `OWChirpAnalysis` result |
| `use_science_style()`, `reset_style()` | global matplotlib style |
| `get_unit(ds, "storage modulus")`, `axis_label(ds, "temperature", text="T")` | axis labels with units |
| `dataset.visualize(axes=ax, **kwargs)` | any composite dataset (active pair) |

## 9. Common problems

- **Column not found:** print `ds.data_array_names`; names are exact
  (`"tan(delta)"`, not `"tan delta"`). RheoCompass exports may name it
  `"loss factor"`.
- **Different units between files:** convert with
  `ds.change_dependent_variable_data_unit(factor, "Pa")`, or scale using
  `data_array_units`.
- **`InconsistentMeasurementsError`** with a TRIOS file containing different
  test types: use `to_experiments=False` or `default_coords="uniform"`.
- **`change_ref` raises `ValueError` "... nearest: X":** the reference
  must be one of `mc.states`; pick the nearest state.
- **Master-curve warning "sits on shift_bounds":** the step was truncated;
  widen `shift_bounds` (e.g. `(1e-4, 1)`). **"overlap by less than
  min_overlap":** the two curves barely overlap after shifting, so their
  shift is a guess; report it, and prefer shared shift factors
  (`CompositeMasterCurve`) over independent G″ shifts.
- **FrequencyToTime warning "G' > G'' at the lowest frequency":**
  `G_from_eta1` misses the equilibrium modulus; pass
  `equilibrium_modulus="auto"`.
- **Fit results change between runs:** set `np.random.seed(...)` and
  increase `num_initial_guesses`.
- **Poor fractional-model fit to a master curve** (negative R², exponents at
  their bounds): use `minimization_algorithm="Powell"`.
- **Long optimiser output:** wrap the call in
  `contextlib.redirect_stdout(io.StringIO())`.
- **Selecting measurements by index** (`measurements[4::6]`) depends on the
  file order; select by temperature or by `conditions` instead.
- **Chirp moduli are noisy at the ends of the frequency band:** check the
  sampling rate, the tapering parameter and `owchirp_waiting_time` before
  changing code.

## 10. When hermes-rheo does not provide it

1. Load the data with hermes-rheo and get arrays by name (`columns(ds)`,
   `dataset_to_frame(ds)`).
2. Add plain NumPy/SciPy/pandas/matplotlib code.
3. Tell the user which part is custom.

List what the installed version provides:

```python
import hermes_rheo, hermes_rheo.transforms, hermes_rheo.visualization, hermes_rheo.lve_models
print(hermes_rheo.__all__)
print(hermes_rheo.transforms.__all__)
print(hermes_rheo.visualization.__all__)
print(hermes_rheo.lve_models.__all__)
```

## 11. References

- OWChirp: Geri et al., *Phys. Rev. X* 8, 041042 (2018); Perego et al.,
  *Rheol. Acta* 64, 391 (2025).
- Stress-controlled OWChirp: Hudson-Kershaw et al., *J. Non-Newton. Fluid
  Mech.* 333, 105307 (2024); phase delay: Angerman et al., *Rheol. Acta*
  65, 735 (2026).
- Instrument compliance: Hossain et al., *Rheol. Acta* 64, 67 (2025).
- Automated master curves: Lennon, McKinley & Swan, *Data-Centric Eng.* 4,
  e13 (2023).
- Mutation number: Mours & Winter, *Rheol. Acta* 33, 385 (1994).
- TORCh: Vadillo, Perego et al., *Macromolecules* (2026).
- Model fitting (pyRheo): Miranda-Valdez et al., *Digital Discovery* 4,
  1075 (2025).
- G(t) from G′ and G″ (i-Rheo-Tempo): Ramírez & Tassieri, *J. Rheol.* 70,
  1089 (2026).
- Relaxation spectra (pyReSpect): Takeh & Shanbhag, *Appl. Rheol.* 23,
  24628 (2013); Shanbhag, *Macromol. Theory Simul.* 28, 1900005 (2019);
  Shanbhag, *Rheol. Acta* 59, 509 (2020).
- Recovery rheology: Lee et al., *Phys. Rev. Lett.* 122, 248003 (2019).

The docstrings of transforms based on published methods give the full
references (`help(...)`).
