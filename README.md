# Hopfield Kernel Polynomial Method and application for polaritonic Dyson's chain

## Overall

This package contains three components: the symplectic diagonalization, the Hopfield Kernel Polynomial Method, and the scripts for contruction of pseudo-Hessian matrices. The last ones has subcomponents for constructing phonon, Waveguide/Fabry-Perot Optical cavity, and polariton systems. 

## Usage

For `src/run_wco6/run.py` and `src/run_wco6/run_ipr.py`, see the
[WCO6 result catalog](src/catalog/README.md). These runners now save one
configuration per hashed file, support `--study` / `--label`, and provide parameter
lookup via `PYTHONPATH=src python -m catalog`. An explicit `.pkl` output is a filename
prefix for these runners, rather than a shared result dictionary.

Required shared argument:
- `--backend`: backend to be used. Must be `numpy` or CPU and `cupy` for GPU calculation.
- `--method, -m`: method to used. Must be either `symplectic` or `lanczos-dense, lanczos-fft`. 
- `--optic-type, -o`: optical system to be used. Must be `waveguide` for optical waveguide or `cavity` for Fabry-Perot optical cavity.
- `--N, -N`: for number of phonon atoms on the linear phonon chain.
- `--seed, -s`: randum seed.
- `--phonon-type, -t`:
- 

Optional shared arguments:
- `--N-bundle, --Nb`: for number of bundle of phonon chains. Default to be one.
- `--output, -O`: output path. Default: `~/datadump`. 
If folder name is provided, write to `~/<folder-name>/<calculation-specific-name>.pkl`.
If `.pkl` file path is provided, write to that path.  
- `--force`: force the requested computation. Use this flag in case the output pickle path has result of the requested computation.
- `--phonon-freq, -fm`: on-site frequency (or pinning frequency $\kappa$) of phonon atoms. Default to be $500 \text{cm}^{-1}$.

Command Lines Interface scripts:
1. Calculating phonon spectrum:
`python -O -m `


## Multi-GPU WCO6 IPR

On a RunPod instance with two A100s, append
`--backend cupy --gpu-devices 0 1` to your existing
`python src/run_wco6/run_ipr.py --method lanczos-fft ...` command.
IDs refer to devices visible through `CUDA_VISIBLE_DEVICES`.

The runner spawns one process per GPU. Each builds a full operator and full
probe vectors, but reconstructs only its share of unique molecular/photon
groups. Overlapping species and matter channels share the same assignments.
Workers use the same stochastic probes and a common spectral scale, then the
parent adds `rho_sum` and `rho2_sum` for each channel. Derive IPR from the merged
sums as `rho2_sum / rho_sum**2`, as with the single-GPU output.

`--batch-size` applies **per GPU**. To attempt one batch per worker, set it at
least as large as that worker's assigned group count (approximately half the
total on two GPUs). Keep a smaller value if this exceeds device memory. VRAM
is not pooled; the full operator and recurrence vectors must fit on each GPU.
`--sqrt-lanczos-process single` reduces probe transformation memory.
No NVLink is required. Omitting `--gpu-devices` preserves single-device execution.
GPU assignments and worker runtimes are saved in result metadata.
