# Symplectic Kernel Polynomial Method

Research code for symplectic diagonalization and the Symplectic Kernel Polynomial Method (Symp-KPM), with applications to molecular polaritons and polaritonic Dyson chains. The code constructs matter, optical-cavity, and coupled pseudo-Hessian operators, and computes spectra, local densities of states (LDOS), and participation observables.

The W(CO)₆ notebooks compare Symp-KPM with symplectic diagonalization and study spectral convergence, runtime, memory use, and vibrational energy-transfer (VET) propensity. In these plots, **orientational disorder only** means zero energetic disorder; **orientational + energetic disorder** includes a nonzero molecular-frequency disorder width σ.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/core/`](src/core/) | Matter and cavity models, Hessian operators, symplectic solvers, and Symp-KPM routines. |
| [`src/run_wco6/`](src/run_wco6/) | W(CO)₆ LDOS and participation calculation runners. |
| [`src/run_dyson/`](src/run_dyson/) | Dyson-chain and phonon calculation runners. |
| [`src/catalog/`](src/catalog/) | Configuration-based storage and lookup of W(CO)₆ results. |
| [`src/notebook_wco6/`](src/notebook_wco6/) | Manuscript and supporting-information plots; see the figure guide below. |
| [`scripts/`](scripts/README.md) | Remote calculation recipes, grouped into Runpod and Emory Fire launchers. |
| [`tests/`](tests/) | Numerical and implementation checks. |
| `SYMP_KPM_PRODUCTION_DATA/datadump*/` | Calculation inputs for the plotting notebooks: saved results and catalog metadata. |
| `SYMP_KPM_PRODUCTION_DATA/hopfield_legacy_figures_3-5/` | Figure reproduction bundle, including the 32 + 32 probe inputs used for Figures 3 and 4. |
| `cluster_pkljar_wco6/` | Legacy dictionary pickles used by the mean-field notebook. |
| `figure/`, `figure/SI/` | Main-text and supporting-information figure exports. |

Completed publication cleanup and remaining candidates are recorded in the
[cleanup inventory](PUBLICATION_CLEANUP.md), with notices for historical workflows.

## Running calculations

Run commands from the repository root. Python dependencies depend on the workflow: numerical routines use NumPy and SciPy; notebooks also use Matplotlib, pandas, Jupyter, and, in some notebooks, SymPy and scikit-learn. FFT coupling uses FINUFFT on CPU; GPU calculations require CuPy and the corresponding CUDA/NUFFT dependencies. There is no consolidated dependency lockfile in this repository.

The W(CO)₆ runners are:

- [`src/run_wco6/run.py`](src/run_wco6/run.py): LDOS calculations and saved Symp-KPM moments.
- [`src/run_wco6/run_ipr.py`](src/run_wco6/run_ipr.py): projected density and participation calculations.

Use `--help` on the relevant runner for its current arguments. Solver choices include `symplectic`, `lanczos-dense`, and `lanczos-fft`; the backend is `numpy` for CPU or `cupy` for GPU.

For example, to generate small Symp-KPM runs:

```bash
python src/run_wco6/run.py -m lanczos-fft -N 3 -s 2 -g 100 \
  --kpm-moments 10000 --nvecs 32 -O SYMP_KPM_PRODUCTION_DATA/datadump/example \
  --study example --label ldos

python src/run_wco6/run_ipr.py -m lanczos-fft -N 3 -s 2 -g 100 \
  --kpm-moments 10000 --nvecs 32 --batch-size 100 -O SYMP_KPM_PRODUCTION_DATA/datadump/example \
  --study example --label participation

PYTHONPATH=src python -m catalog list --root SYMP_KPM_PRODUCTION_DATA/datadump/example
```

These examples demonstrate storage and lookup; they do not generate the full manuscript datasets.

The runners default to `SYMP_KPM_PRODUCTION_DATA/datadump/` under the repository
root. Here `$OUTPUT_ROOT` means the repository base; catalog datasets live under
`$OUTPUT_ROOT/SYMP_KPM_PRODUCTION_DATA/`. The legacy `cluster_pkljar_wco6/` remains
directly under that base because its dictionary pickles use a different format.

Each catalog result has a hashed `.pkl` payload and matching `.json` metadata sidecar. Keep both files together when copying datasets. Load results with `Catalog.load_one`, because the pickle contains a metadata header before the result object. An explicit `.pkl` output argument supplies a filename prefix rather than a shared result dictionary. See the [catalog documentation](src/catalog/README.md) for filters, configuration identity, reuse, and sidecar rebuilding.

## Reproducing notebook figures

Run W(CO)₆ notebooks with **`src/notebook_wco6` as the working directory**, and execute their setup/data-loading cells before plotting. Their `../../SYMP_KPM_PRODUCTION_DATA/datadump_*` and `../../figure` paths resolve relative to that directory. The catalog folders listed below must be available under `SYMP_KPM_PRODUCTION_DATA/` at the repository root, or their paths must be changed in the notebooks.

Create export directories before running the plotting cells:

```bash
mkdir -p figure/SI
cd src/notebook_wco6
jupyter lab
```

Figure numbers below follow the current notebook markdown. The comparison notebook identifies S1–S3 collectively; the convergence notebook does not assign explicit manuscript figure numbers.

Dataset folder names in the figure table are relative to `SYMP_KPM_PRODUCTION_DATA/`.

| Figure / plot | Notebook | Export relative to repository root | Required data folder(s) |
| --- | --- | --- | --- |
| Fig. 2: CPU/GPU runtime and peak memory | [`runtime.ipynb`](src/notebook_wco6/runtime.ipynb) | `figure/runtime.jpeg` **if its commented `savefig` line is enabled**; otherwise display only | `datadump_cluster2/` and `datadump_runpod_runtime/` |
| Fig. 3: representative molecular and photonic LDOS | [`plot_results.ipynb`](src/notebook_wco6/plot_results.ipynb), under “Fig. 3” | `figure/rep_ldos.jpeg` | `datadump_large/` and `hopfield_legacy_figures_3-5/` |
| Fig. 4: representative molecular and photonic GPR | [`plot_results.ipynb`](src/notebook_wco6/plot_results.ipynb), under “Fig. 4” | `figure/rep_gpr.jpeg` | `datadump_large/` and `hopfield_legacy_figures_3-5/` |
| Fig. 5: LDOS and GPR heatmaps | [`plot_results.ipynb`](src/notebook_wco6/plot_results.ipynb), under “Fig. 5” | `figure/main_result.jpeg` | `datadump_large/` |
| Fig. 6: VET propensity heatmaps and integrated comparison | [`plot_results.ipynb`](src/notebook_wco6/plot_results.ipynb), under “Fig. 6” | `figure/ldos_prod.png`; the following cell exports `figure/ldos_prod_line.jpeg` | `datadump_large/` |
| Fig. S7: LDOS/GPR heatmaps at σ = 6 cm⁻¹ | [`plot_results.ipynb`](src/notebook_wco6/plot_results.ipynb), under “Fig. S7” | `figure/main_result_disordered.jpeg` | `datadump_large/` |
| Figs. S1–S3: dispersion, LDOS, and participation comparisons | [`plot_comparison.ipynb`](src/notebook_wco6/plot_comparison.ipynb), three separate plotting cells | `figure/SI/comparison_dispersion.jpeg`, `comparison_ldos.jpeg`, `comparison_gpr.jpeg` | `datadump_cluster2/` |
| Probe-count and NUFFT-tolerance convergence: photonic LDOS and matter GPR | [`convergence.ipynb`](src/notebook_wco6/convergence.ipynb), `# PLOT CELL 1` | `figure/SI/convergence_photon_ldos.png`, `convergence_matter_gpr.png` | `datadump_convergence/` |
| Chebyshev-moment convergence: LDOS at 5,000, 7,000, and 10,000 moments | [`convergence.ipynb`](src/notebook_wco6/convergence.ipynb), `# PLOT CELL 2` | `figure/SI/convergence_ldos_moments.jpeg` | `datadump_runpod/` |

The final participation figure in `plot_comparison.ipynb` uses a 2×2 layout: Symp-KPM GPR versus diagonalization GPR in the top row, and Symp-KPM GPR versus diagonalization PR in the bottom row. Columns compare orientational disorder only with orientational + energetic disorder.

### Which datasets are needed?

The directory names identify separate datasets, not interchangeable aliases. A folder with arbitrary saved runs is insufficient: notebook catalog filters must match the stored configurations.

| Folder under `SYMP_KPM_PRODUCTION_DATA/` | Required content / current selection |
| --- | --- |
| `datadump_large/` | Main W(CO)₆ IPR datasets at `N_yz=465`, over cavity frequencies 1920–2000 cm⁻¹ in steps of 10. The main LDOS/GPR comparisons use energetic disorder widths 0 and 5 cm⁻¹; the zero-width selection also filters `batch_size=500000`. The S7 heatmaps require width 6, and the VET comparison additionally requires widths 3 and 6. |
| `datadump_cluster2/` | CPU timing datasets and the Symp-KPM/symplectic comparison runs. The comparison notebook selects `observable='ipr'`, `N_yz=110`, `nvecs=8`, `field_freq=1930`, and disorder widths 0 and 5 cm⁻¹. Runtime selection uses 7,000 moments, retaining symplectic runs and Lanczos-FFT runs with 8 probes for IPR or 16 for LDOS. |
| `datadump_runpod_runtime/` | GPU timing and memory datasets, using the same moment/probe selection as the CPU runtime comparison. Memory plots use saved measurement metadata; absent measurements appear as missing values. |
| `datadump_convergence/` | Lanczos-FFT IPR runs at `N_yz=328`, 7,000 moments, cavity frequency 2000 cm⁻¹, cutoff 5000 cm⁻¹, seed 2, and disorder widths 0 and 5. Required `(nvecs, nufft_eps)` combinations are `(8, 1e-3)`, `(16, 1e-3)`, and `(8, 1e-5)`. |
| `datadump_runpod/` | For LDOS moment convergence, a unique `observable='ldos'` run with `cavity_freq_cutoff=6000` containing at least 10,000 saved moments. Lower-order curves are reconstructed from that result. |
| `datadump_cluster/` | Used by the run-summary section of `logistic.ipynb`; not required by the manuscript plotting notebooks above. |
| `datadump/` | Default output root for new runner results. The figure notebooks above explicitly select other roots; a generic `datadump/` alone does not satisfy their inputs. |
| `hopfield_legacy_figures_3-5/` | Reproduction bundle used by `plot_results.ipynb` for Figures 3 and 4: six 32 + 32 probe realizations at disorder widths 0, 3, and 6 cm⁻¹, stored in `data/catalogs.tar.xz` with inventory and QA checksums. |

Inspect available configurations before plotting, for example:

```bash
PYTHONPATH=src python -m catalog find --root SYMP_KPM_PRODUCTION_DATA/datadump_cluster2 \
  --observable ipr --nvecs 8 --where N_yz=110 --json
```

`Catalog.load_one` raises if a selection is missing or ambiguous. Narrow the notebook filters when multiple physical or solver settings match; the plotting helpers average matching realizations rather than mixing different settings.

### Other notebooks and legacy inputs

- [`logistic.ipynb`](src/notebook_wco6/logistic.ipynb) estimates system size and summarizes runs from `datadump_large/` and `datadump_cluster/`; it does not export manuscript figures.
- [`mean_field_theory.ipynb`](src/notebook_wco6/mean_field_theory.ipynb) contains exploratory mean-field LDOS/dispersion plots. Exports include `src/notebook_wco6/LDOS_ie.jpeg`, root-level `mf_ldos.jpeg` and `mf_dispersion.jpeg`, and `figure/mf_dispersion.jpeg`. Its later symplectic section reads legacy dictionary pickles under `$OUTPUT_ROOT/cluster_pkljar_wco6/sweep_N_/`. For this notebook, `OUTPUT_ROOT` defaults to the repository root; export it before starting Jupyter to use another base. These files remain separate from the catalog-format `SYMP_KPM_PRODUCTION_DATA/datadump_cluster/` results.
- The older `_plot_results.ipynb` workflow has been removed; use [`plot_results.ipynb`](src/notebook_wco6/plot_results.ipynb) for the current manuscript figures. See the [cleanup inventory](PUBLICATION_CLEANUP.md) for the removal record.
- The benzene–iodine, Dyson, and SEIRA notebooks have been removed from this repository; those workflows will have dedicated repositories.

## Multi-GPU W(CO)₆ participation calculations

For multiple CUDA devices, append `--backend cupy --gpu-devices 0 1` to a `python src/run_wco6/run_ipr.py --method lanczos-fft ...` command. Device IDs refer to those visible through `CUDA_VISIBLE_DEVICES`.

The runner spawns one process per GPU. Each builds a full operator and full probe vectors, but reconstructs only its assigned molecular/photon groups. Workers use the same stochastic probes and a common spectral scale; the parent merges `rho_sum` and `rho2_sum`. Derive IPR from these sums as `rho2_sum / rho_sum**2`.

`--batch-size` applies **per GPU**. Device memory is not pooled: the full operator and recurrence vectors must fit on each GPU. Use a smaller batch if reconstruction exceeds memory; `--sqrt-lanczos-process single` reduces probe-transformation memory. No NVLink is required. Omitting `--gpu-devices` retains single-device execution. GPU assignments and worker runtimes are saved in result metadata.
