# Project instructions: rheological data analysis with hermes-rheo

Template for project-wide instructions of an AI coding assistant. Fill in
the `<angle brackets>`, delete what does not apply, and save the file
where your tool expects project instructions (see `README.md`).

## Users

- Scientists and engineers analysing rheometer data (TA Instruments TRIOS,
  Anton Paar RheoCompass) in notebooks or scripts.
- Many are not software developers. Code must be short, readable,
  commented where the rheology is not obvious, and run top to bottom.

## Libraries

- Rheological analysis: **hermes-rheo** (import `hermes_rheo`, docs
  <https://3mcloud.github.io/hermes-rheo/>), built on **piblin**.
- General: NumPy, SciPy, pandas, matplotlib, openpyxl.
- Do not add other rheology or curve-shifting packages unless asked.

## Use hermes-rheo

- Use the `hermes-rheo` skill (`SKILL.md`) for the API and recipes.
- hermes-rheo reads TRIOS `.txt` and RheoCompass `.csv` files and
  provides: OWChirp analysis and waveform design, time–temperature and
  time–cure superposition, WLF/Arrhenius fits, viscoelastic model fitting,
  the relaxation modulus G(t) from G′ and G″, relaxation spectra, Tg from
  temperature ramps, the mutation number, kymographs, recovery rheology,
  van Gurp–Palmen and Cole–Cole plots, and Excel export.
- Do not write your own TRIOS/RheoCompass parser, chirp FFT, curve
  shifting, WLF fit or Tg detection.
- Do not invent classes, arguments or column names. Check with `help(...)`,
  `inspect.signature(...)` or `dataset.data_array_names`.
- If hermes-rheo does not provide something, load the data with
  hermes-rheo, add plain NumPy/pandas/matplotlib code, and say which part
  is custom.

## Installation

- `pip install "hermes-rheo[mastercurves,notebooks]"` (`mastercurves` is
  needed for master curves). In a notebook use `%pip install`
  and restart the kernel (on Databricks: `dbutils.library.restartPython()`).
- pyRheo, for classical and fractional models in `FitModel`:
  `pip install git+https://github.com/mirandi1/pyRheo.git`
- <Pinned version or private package index, e.g. `pip install hermes-rheo==2.0.0`.>

## Data

- Raw instrument exports: `<location>`
- Results (Excel, CSV, figures): `<location>`
- Pass local paths (`pathlib.Path`) to `read_file`; download or mount
  files from cloud storage first.
- Do not modify or delete raw data.

## Conventions

- Read files with `read_file(path, file_reader=TriosRheoReader or
  RheoCompassReader, create_composite_datasets=True)`.
- Refer to columns by their exact names (`"storage modulus"`,
  `"angular frequency"`, `"tan(delta)"`), not by position.
- Take units from `dataset.data_array_units`; do not assume Pa.
- Label axes with quantity and unit; use log axes for moduli against
  frequency or time.
- Use the hermes-rheo exporters (`.to_excel(...)`) and the helpers in
  `hermes_rheo.visualization`.
- Set `np.random.seed(...)` before model fits.

## Data integrity

- Do not smooth, remove outliers or convert units unless asked, and state
  it when you do.
- Report physically implausible results (negative moduli, Tg outside the
  measured range, non-monotonic shift factors) instead of hiding them.
- If a TRIOS file does not parse, ask how it was exported: *Send To LIMS*
  (TRIOS 5 and earlier) or *Export → To Plain Text (full)* (TRIOS 6 and later).
