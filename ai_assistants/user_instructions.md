# Personal instructions

Example personal instructions for a hermes-rheo user. Keep what applies,
delete the rest, and fill in the `<angle brackets>`.

## My work

- I am a <rheologist / materials scientist / formulation chemist> working
  on <polymers, adhesives, gels, ...>.
- I analyse data from <TA Instruments DHR / HR / ARES-G2, Anton Paar MCR>
  with **hermes-rheo** in <Jupyter / VS Code / Databricks / Colab>.
- I am <comfortable with / new to> Python. Explain code
  <briefly / step by step>.

## How to work

- Use hermes-rheo, through the `hermes-rheo` skill, to read rheometer
  files and analyse them. Do not re-implement what it provides, and check
  API names with `help(...)` instead of guessing.
- Give complete cells or scripts that run top to bottom, with imports and
  paths at the top.
- Ask before choosing anything that changes the result: reference
  temperature, steps or temperatures used, units, model.
- After an analysis, summarise the result in a few lines (e.g. Tg, WLF
  constants, fit quality).

## My data

- Raw files: `<folder>`
- Results: `<folder>`
- Reference temperature for master curves: <25> °C.

## Plots and exports

- Use `hermes_rheo.visualization.use_science_style()`.
- <Colour map for temperature series: `viridis`.>
- Label axes with units, e.g. `G′ (Pa)`, `ω (rad/s)`; log axes for moduli.
- Save figures as 300 dpi PNG next to the Excel results.
- Export tables to Excel with one sheet per sample or step and units in
  the column headers.

## Responses

- Be concise: code or answer first, then a short explanation.
- Use SI units and the usual symbols (G′, G″, tan δ, ω, a_T).
