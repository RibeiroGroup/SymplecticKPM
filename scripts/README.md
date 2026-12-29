# Remote calculation launchers

All 17 `.cmd` calculation recipes are collected here, grouped by their server
environment. Runpod uses Bash, with `/workspace` output and Conda/venv settings.
Emory Fire uses KornShell and retains the existing LoadLeveler directives and
`polariton_mm` environment. The experiment parameters and output destinations
are preserved.

The launchers resolve `<repo>/src` relative to their own location, so they can
find `run_wco6` regardless of your working directory. `REPO_DIR` still overrides
this and means the **source directory containing `run_wco6`**, not the repository
root. Keep this directory structure when copying the repository to a server.

## Runpod

From the repository root, for example:

```bash
CONDA_ROOT=/opt/miniforge3 bash scripts/runpod/main.cmd
CPU_THREADS=16 bash scripts/runpod/single_fft_cpu.cmd
```

These run the full saved recipes. Inspect system sizes, GPU IDs, `--force`, and
output paths before launching. Override `CONDA_ROOT`, `CONDA_ENV`, `VENV_DIR`, or
`OUTPUT_ROOT` as needed. The `fft_gpu.cmd` recipe uses a venv; the other GPU
recipes support Conda or a venv. The CPU pair can also use an active environment.
The existing environment setup notes remain in [`runpod.txt`](../runpod.txt).

Names ending in `_nyz300` distinguish earlier parameter sets from the larger
recipes that previously shared their filenames. They are retained experiment
recipes, not duplicate files slated for removal.

| Script in `runpod/` | Original location | Purpose |
| --- | --- | --- |
| `main.cmd` | `src/main.cmd` | Large W(CO)6 participation sweep, `N_yz=465`, 7,000 moments, two GPUs. |
| `main_disorder_2.cmd` | `src/main_disorder_2.cmd` | Large disordered participation sweep, `N_yz=465`, disorder width 6. |
| `main_nyz300.cmd` | `src/run_cmd/main.cmd` | Earlier main participation sweep, `N_yz=300`, 5,000 moments. |
| `main_disorder_nyz300.cmd` | `src/run_cmd/main_disorder.cmd` | Earlier disorder sweep, `N_yz=300`. |
| `main_disorder_1_nyz300.cmd` | `src/run_cmd/main_disorder_1.cmd` | Earlier disordered frequency sweep, `N_yz=300`. |
| `main_disorder_2_nyz300.cmd` | `src/run_cmd/main_disorder_2.cmd` | Earlier disordered frequency sweep with a different output destination. |
| `single.cmd` | `src/run_cmd/single.cmd` | Single GPU LDOS recipe. |
| `fft_gpu.cmd` | `src/run_cmd/fft_gpu.cmd` | GPU FFT LDOS recipe using the Runpod venv. |
| `single_fft_cpu.cmd` | `src/run_cmd/single_fft_cpu.cmd` | CPU FFT participation recipe over several seeds. |
| `sweep_fft_cpu.cmd` | `src/run_cmd/sweep_fft_cpu.cmd` | CPU FFT LDOS size sweep. |
| `sweep_freq_1.cmd` | `src/run_cmd/sweep_freq_1.cmd` | GPU LDOS and participation sweeps. |
| `sweep_param_converg.cmd` | `src/run_cmd/sweep_param_converg.cmd` | GPU LDOS/participation convergence recipes. |
| `sweep_param_converg_ipr.cmd` | Root `sweep_param_converg_ipr.cmd` | Participation convergence recipe at `N_yz=328`. |
| `sweep_param_converg_ipr_nyz300.cmd` | `src/run_cmd/sweep_param_converg_ipr.cmd` | Earlier participation convergence recipe at `N_yz=300`. |

## Emory Fire

| Script in `emory_fire/` | Original location | Purpose |
| --- | --- | --- |
| `single_fft_cpu.cmd` | `src/run_cmd/_single_fft_cpu.cmd` | CPU FFT participation recipe over several seeds. |
| `sweep_fft_cpu.cmd` | `src/run_cmd/_sweep_fft_cpu.cmd` | CPU FFT LDOS size sweep. |
| `sweep_sym.cmd` | `src/run_cmd/sweep_sym.cmd` | Symplectic participation recipe. |

The `# @` scheduler directives preserve the original Fire working directory,
machine requirements, class, group, and notification settings. Review these for
your account and submit using the server's normal LoadLeveler workflow.

Set `REPO_DIR` explicitly for batch jobs if the scheduler copies scripts into a
spool directory. Set `FIRE_CONDA_ACTIVATE` if the activation script has moved;
its default is `/firechk/ribeiro/tngu464/miniconda3/bin/activate`. Relative output
paths are resolved from `REPO_DIR`, as are the `run_wco6/...` Python targets.
The `sweep_sym.cmd` legacy result directory now lives under
`$OUTPUT_ROOT/cluster_pkljar_wco6/`; `OUTPUT_ROOT` defaults to
the repository base for that Fire recipe. Its active Python command explicitly
receives that output directory. Other Fire recipes use the Python runner's
default `SYMP_KPM_PRODUCTION_DATA/datadump/` destination. Runpod recipes using `cluster_pkljar_wco6` already
place it beneath their configured `OUTPUT_ROOT` (normally `/workspace/results`).
The two large Runpod recipes (`main.cmd` and `main_disorder_2.cmd`) now write to
`$OUTPUT_ROOT/SYMP_KPM_PRODUCTION_DATA/datadump_large/`. Set `OUTPUT_ROOT` to your
repository base to use the same layout locally; the remote default remains
`/workspace/results`.

For a direct KornShell launch from the repository root:

```bash
REPO_DIR=/path/to/symplectic_MQED/src \
  FIRE_CONDA_ACTIVATE=/path/to/miniconda3/bin/activate \
  ksh scripts/emory_fire/single_fft_cpu.cmd
```

## Local validation

Launchers can be syntax-checked locally with `bash -n` (Runpod) and `ksh -n`
(Emory Fire). Local smoke checks use a stub Python executable and temporary
activation/output directories; they do not submit jobs or run calculations.
Actual CUDA execution and Fire scheduler submission require the corresponding
remote environments.

The initial relocation passed syntax checks and stub execution for all 17 recipes,
including default and overridden `REPO_DIR` values. Python invocation arguments
match the pre-move versions; Fire scheduler directives and file modes are
unchanged. The subsequent dataset reorganization intentionally changed the
output paths described above; their updated paths are checked separately.
