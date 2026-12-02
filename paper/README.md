# Reproducing the figures of the GenSIM paper

This directory holds the code that turns the raw data (simulations,
neXtSIM, observation products) into the figures of the manuscript and
its Supporting Information (SI).

```
raw data ──► compute/ ──► intermediate files ──► export_figure_data.py ──► figure_data/ ──► plot/ ──► figures
(100+ GB)   (heavy)       (results/, 1-100 MB)   (light, minutes)           (CSV / NetCDF)   (light)
```

| Stage | Location | What it does | Cost |
|---|---|---|---|
| 0 | `export_monthly_means.py` | 30-year monthly means of the GenSIM output (the Zenodo release) | minutes to hours |
| 1 | `compute/` | one script per figure: raw data to intermediate files | minutes to hours each, up to 100 GB I/O |
| 2 | `export_figure_data.py` | reduces the intermediates (and a few cheap raw-data reads) to exactly the values drawn in each figure | minutes |
| 3 | `plot/` | draws the figures from `figure_data/` only | seconds |

Stages 2 and 3 are all that is needed to re-draw the figures. They only
need the released `figure_data/` (Zenodo). Stage 1 is needed to
recompute the intermediates from the raw data.

## Data sources

All paths are command-line options with defaults in
`compute/paths.py`. Set `GENSIM_PAPER_DATA` (root, default
`paper/data`) and optionally `GENSIM_PAPER_RESULTS` (default
`<root>/results`), or pass `--sim-dir`, `--obs-dir`, etc. to a script.

Expected layout below the data root:

```
simulations/   gensim_sim.zarr, gensim_sim_extend.zarr (30 years, 12 km),
               gensim_sim_extend_96km.zarr, deterministic_paperenv.zarr
predictions/   gensim_patch_2_test_degree_days_tuned.zarr,
               deterministic_test_degree_days.zarr (10-day test forecasts)
nextsim/       neXtSIM-F Moorings_YYYYmMM.nc
observations/  see below
train_data/    test.zarr, validation.zarr (neXtSIM training data splits)
checkpoints/   GenSIM checkpoints
results/       intermediate files written by compute/
```

| Data | Used for | Where to get it |
|---|---|---|
| GenSIM model and checkpoints | forecasts, simulations, Fig. 7, S15 | HuggingFace, https://huggingface.co/tobifinn/GenSIM |
| GenSIM 30-year simulations and monthly means | Figs. 3-6, S5-S9, S13 | Zenodo (release of this paper; `export_monthly_means.py` regenerates the monthly means). The 30-year output can also be regenerated with the forecast config of the repository (GPU) |
| neXtSIM-F (Moorings files, training data) | targets, Figs. 2-6, S5-S9 | SASIP data catalogue, https://sasip-climate.github.io/catalog/ (neXtSIM-F, 1995-2024); see `notebooks/data/` for the conversion to `train_data/*.zarr` |
| ERA5 | forcing, Fig. 6 winds, 2 m temperature | Copernicus Climate Data Store, https://cds.climate.copernicus.eu |
| OPA surface currents of the neXtSIM forcing | Fig. 6 | part of the SASIP neXtSIM-F forcing (`OPA-neXtSIM_CREG025-ILBOXE140_6h_grid{U,V}-2D_*.nc`) |
| OSI SAF sea-ice concentration and extent (OSI-450 / OSI-430-b) | Figs. 5, S5, S6 | https://osi-saf.eumetsat.int |
| NSIDC Sea Ice Concentration CDR v6 | Figs. 5, S5, S6 | https://nsidc.org/data/g02202 |
| PIOMAS thickness and concentration | Figs. 5, 6, S5, S6, S13 | https://psc.apl.uw.edu/research/projects/arctic-sea-ice-volume-anomaly/ |
| CS2SMOS thickness | Figs. 5, S6 | AWI, https://spaces.awi.de/display/CS2SMOS (via `observations/cs2smos_awi`) |
| ICESat-2 thickness (IS2SITMOGR4) | Figs. 5, S6 | NSIDC, https://nsidc.org/data/is2sitmogr4 |
| RGPS / SIDRR (SAR ice drift) | Fig. 4 | SIDRR v1.1 (Sentinel-1 SAR ice drift, `observations/SIDRR_v1.1`); RGPS deformation scaling from the literature (JPL RGPS, `observations/rgps`) |
| NSIDC sea-ice age v4.1 | Fig. S7 | https://nsidc.org/data/nsidc-0611 (`iceage_nh_12.5km_YYYY0101_YYYY1231_v4.1.nc`) |
| Fram Strait ice volume flux (ULS + JPL drift), 1992-2014 | Fig. 5d | Norwegian Polar Institute, Fram Strait Arctic Outflow Observatory (ULS raw files via H. Sumata, NPI) |

## Compute scripts (`compute/`)

Common options: `--out-dir` for the intermediates, `--sim-dir`,
`--obs-dir`, etc. for inputs (defaults in `paths.py`), and `--help` for
all options. Most scripts have `--smoke` or `--start/--end` to run on a
short period. The scripts do not import the private development
package (`patched_diffusion`); helpers are in the `_*.py` modules
(`_utils.py`, `_advection.py` for semi-Lagrangian advection,
`_climate.py`, `_eulerian.py`). Scripts that regrid to the 25 km EASE
grid need `xesmf`.

| Figure | Script | Intermediate files | Source notebook (private repo) |
|---|---|---|---|
| Fig. 2 | `fig02_short_term.py` | `fig_02_results.nc` | `estimate_short_term.ipynb` |
| Fig. 3 | (none) | recomputed by `export_figure_data.py` from `gensim_sim_extend.zarr` | - |
| Fig. 4 a-c | `fig04a_sidrr_trajectories.py` | `fig_04_sidrr.pk`, `fig_04_nextsim.pk`, `fig_04_gensim.pk`, `fig_04_obs_hist.pk` | `estimate_sidrr.ipynb` |
| Fig. 4 d-f, Fig. S13 (scaling part) | `fig04b_scaling_moments.py` | `fig_04_{gensim,nextsim,coarse}_scaling.nc`, `fig_05_hist_data.csv` | `estimate_scaling.ipynb` |
| Fig. 5 a-c | `fig05_volume.py` | `fig_03_volume_series.csv`, `fig_03_fields.nc`, `volume_mask.nc` | `estimate_volume.ipynb` |
| Fig. 5 d | `fig05b_volume_transport.py` | `fig_03_volume_transport.csv` | `estimate_volume_transport.ipynb` |
| Fig. 5 e, Fig. S5 | `figS05_extent.py` | `fig_app_extent.csv` | `estimate_ice_extent.ipynb` |
| Fig. 6 | `fig06_ocean.py` | `fig_06_long_term_ocean.nc` | `estimate_ocean.ipynb` |
| Figs. S2, S3 | (none) | score cards are computed inside `export_figure_data.py` (parallel, cached) | `fig_app_02_scorecard.ipynb` |
| Fig. S4 | (none) | recomputed by `export_figure_data.py` from the forecasts | - |
| Fig. S6 | `figS06_area_thickness.py` | `fig_app_area_thickness.csv` | `estimate_extent_area_thickness.ipynb` |
| Fig. S7 | `figS07_ice_age.py` | `{gensim,nextsim}_age_{2000,2015}.nc` | `estimate_ice_age.ipynb` |
| Fig. S8 | `figS08_deterministic.py` | `fig_app_deterministic_volume.csv`, `fig_app_deterministic_deform.nc` | `estimate_deterministic_comparison.py` |
| Fig. S8 a (neXtSIM curve) | `figS08_nextsim_volume.py` | `volume_nextsim_native.csv` | `revision_analyses/est_volume_nextsim.py` |
| Fig. S10 | `figS11_zoom_events.py` (fields), `figS10_snapshot_feb2018.py` (statistics) | `si_fields_winter2018.nc` (read by the export), `si_snapshot_feb2018_stats.csv`, `si_fields_snapshot_feb2018.nc` | `revision_analyses/est_si_fields.py`, `fig_si_snapshot.py` |
| Fig. S11 | `figS11_zoom_events.py` | `si_fields_winter2018.nc`, `si_zoom_events_stats.csv` | `revision_analyses/fig_si_zoom.py` |
| Fig. S12 | `figS12_fig6_regions.py` | `fig_si_fig6_regions_table.csv` (the export reads `fig_06_long_term_ocean.nc` of `fig06_ocean.py`) | `revision_analyses/scripts/replot_fig_si_fig6_regions.py` |
| Fig. S14 | `figS14_emergent.py` | `b1_emergent_binned.csv` | `analysis/b1_emergent.py` |
| Fig. S17 | `figS17_loss_curves.py` (`--fetch` downloads the W&B histories) | `figS17_loss_histories.csv` | `revision_analyses/b3b_fetch_wandb.py`, `b3b_loss_curves.py` |
| Fig. S9 | `figS09_eulerian_scaling.py` | `fig_app_eulerian2024_{moments,fits}.csv` (and the `winters` variant `fig_app_eulerian_{moments,fits}.csv`) | `estimate_eulerian_scaling_2024.py`, `estimate_eulerian_scaling.py` |
| Fig. S13 | `figS13_coarse.py` | `fig_app_volume_coarse.csv` | `estimate_volume_coarse.ipynb` |
| Fig. S15 (learned loss weighting) | (none; plotted by `plot/figS15_weighting.py`) | evaluated from the checkpoint inside `export_figure_data.py` (CPU) | `fig_app_weighting.ipynb` |
| Fig. 7 | `fig07_importance_gpu.py` | permutation feature importance | see "Fig. 7 (GPU)" |

Figs. S1 and S16 are schematics and need no data. The reviewer-response artefact figure is not part of the revised paper and has no compute script.

Typical order (each step is independent unless it reads a file of an
earlier one: `figS05_extent.py` and `figS06_area_thickness.py` use
`volume_mask.nc`, which `fig05_volume.py` creates if it is missing):

```bash
export GENSIM_PAPER_DATA=/path/to/data
python paper/compute/fig02_short_term.py
python paper/compute/fig04a_sidrr_trajectories.py
python paper/compute/fig04b_scaling_moments.py
python paper/compute/fig05_volume.py
python paper/compute/fig05b_volume_transport.py --uls-csv <csv>
python paper/compute/figS05_extent.py
python paper/compute/fig06_ocean.py
# ... and so on
python paper/export_figure_data.py --out-dir figure_data
```

### Expected cost (full runs)

| Script | Runtime | Memory / I/O |
|---|---|---|
| `fig02_short_term.py` | few hours | about 50 GB RAM, reads about 100 GB of forecasts |
| `fig04a_sidrr_trajectories.py` | about 1 h | 30 GB RAM |
| `fig04b_scaling_moments.py` | minutes per dataset | 10 GB RAM |
| `fig05_volume.py` | about 1 h | 10-30 GB RAM |
| `fig05b_volume_transport.py` | about 30 min | reads 30 years of sit, sic, siu, siv |
| `figS05_extent.py` | about 30 min | |
| `fig06_ocean.py` | about 30 min | 10-30 GB RAM, reads about 60 GB of Moorings |
| `figS06_area_thickness.py` | about 1 h | |
| `figS07_ice_age.py` | about 5 min per model and window | about 20 GB RAM |
| `figS08_deterministic.py` | few minutes | 10 GB RAM |
| `figS09_eulerian_scaling.py` | about 1 h per variant | < 5 GB RAM |
| `figS13_coarse.py` | about 20 min | |

Runtimes (reported by the porting agents) were measured or extrapolated on smoke tests; they are rough.
Each script docstring documents its inputs, outputs and the exact
observation files it needs.

## Plotting

`plot/` has one script per figure (`fig02_forecast.py` ... `fig07_importance.py`,
`figS02_scorecard_a.py` ... `figS17_loss_curves.py`). Each script reads only
its own file in `figure_data/` (the `figure_data.tar.gz` of the Zenodo
release) and needs `numpy`, `pandas`, `xarray`, `matplotlib`, `cartopy`
(map figures) and `cmocean`:

```bash
tar xzf figure_data.tar.gz
python paper/plot/fig05_longterm.py --data_dir figure_data --out fig05.pdf
for f in paper/plot/fig*.py; do
    python "$f" --data_dir figure_data --out "$(basename "${f%.py}").pdf"
done
```

Options: `--dpi` for raster output and `--no_tex` to use matplotlib's
mathtext when no LaTeX installation is available (the published figures
use LaTeX, except Fig. 5). The shared style (fonts, sizes, colours) is in
`plot/_style.py`. Figs. 1, S1 and S16 are schematics and have no script.
The redrawn figures match the published ones up to fonts and small layout
details.

## Fig. 7 (GPU)

`compute/fig07_importance_gpu.py` recomputes the permutation feature
importance of Fig. 7 with the public `gensim` package and the released
checkpoint (`.safetensors`, or a Lightning `.ckpt`):

```bash
pip install safetensors
python paper/compute/fig07_importance_gpu.py \
    --data <path>/test.zarr --out fig07_importance.nc --device cuda
```

Method (as in the paper): 2048 twelve-hour steps from an 80 x 80 patch
(`y=339:419`, `x=204:284`) of the test period, drawn with seed 42 among
the times with concentration above 0.15 in the whole patch; the
flow-matching network is evaluated at 20 pseudo times; one feature
group at a time is permuted by shifting it by one sample within the
batch; the importance is the rise in RMSE of the predicted velocity per
output variable, normalised by the largest rise over the six groups.
The script writes a NetCDF with the raw RMSEs and the importance, and a
CSV in the layout of `figure_data/fig07_importance.csv`. It saves partial
results and resumes. Estimated cost: 15-30 min on one A6000/A100-class
GPU (bf16, `torch.compile`), about 1.3 GB GPU memory; `--n_perm > 1`
adds random permutations.

Note: the scores of the published figure were not stored. The released
`fig07_importance.csv` is the output of this script (2048 samples, one
A6000, bf16, about 8 min). It agrees with the values read back from the
colours of the published figure to within 0.012 (mean absolute
difference 0.001). `export_figure_data.py` copies it from
`<results>/fig07_gpu/fig07_importance.csv` and only falls back to
digitising the figure if it is missing. A rerun will not be bit-identical: the GPU
arithmetic (bf16, compilation), the noise draw and possibly the released
weights differ from the original run.
