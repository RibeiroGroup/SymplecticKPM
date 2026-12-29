# Publication cleanup status

The archived code and unused symbols in the first two sections were **removed
on 2026-12-29**. Their table entries record what was deleted and what replaces it.
Remote calculation launchers are retained and organized under `scripts/`, as
described below. The standalone development diagnostic remains a cleanup
candidate; generated files have been removed from version control as recorded
below.

The audit checked tracked Python imports and symbol references, notebook **source
cells** (not saved outputs), shell launch targets, tests, and documentation. It
excluded bytecode and notebook checkpoints when deciding whether code is used.
The local, ignored `SI/` and `hopfield_legacy_figures_3-5/` (now under
`SYMP_KPM_PRODUCTION_DATA/`) Python/notebook sources
were also checked for references to the unused helpers listed below. Absence of
repository references does not establish absence of external users or old pickle
dependencies. Removal of the first two groups was explicitly authorized; older
external imports and pickles referring to the removed names may need migration.

## Archived code: remove from the publication source tree

| Path | Evidence / replacement | Status |
| --- | --- | --- |
| `src/core/__deprec__/` | Superseded KPM, NUFFT, field, and polariton-Hessian implementations. No current tracked runner, test, or non-archived notebook imported this directory. Current implementations are `hkpm.py`, `matrix_func_approx.py`, `field1D.py`, `field2D.py`, and `hessian.py`. | **Removed**, including the `.bak` source and directory notice. |
| `src/core/archive/electromagnetic_.py` | Older field implementation with no current tracked callers. Current field models live in `field1D.py` and `field2D.py`. | **Removed**, together with the enclosing archive directory and notice. |
| `src/__archive__/` | Historical simulations, prototypes, Gaussian extraction scripts, exploratory notebooks, and original Gaussian inputs; no current tracked workflow imported this directory. | **Removed**, including nested checkpoints/cache files and the directory notice. The separately bundled benzene-iodine inputs were retained at that step and later removed with their model, as recorded below. |
| `src/notebook_wco6/_plot_results.ipynb` | Older plotting workflow using legacy pickle paths and an absolute catalog path; exported filenames overlapped the current notebook. | **Removed**. Use `plot_results.ipynb`; README links updated. |
| `log.md` | Described absent `simulation_config`, `sim1.py`, `sim2.py`, and `sim3.py` paths. | **Removed**. README remains the current instructions. |

## Unused symbols in active modules

These had no callers in the current tracked workflows and have now been removed.

| Symbol | Retained implementation / dependency cleanup | Status |
| --- | --- | --- |
| `core.molecules.EnsembleWCO6` | Current runners and notebooks use `EnsembleYzWCO6`; the old empty compatibility subclass is no longer exported. | **Removed**. |
| `core.utils.power_iteration` | Its only reference was in the removed archived `phonon_coupling.py`. Active HKPM uses `symplectic_power_iteration`, which remains with its helpers. | **Removed**. |
| `core.utils.BaseKernelDOS`, `GaussianKernelDOS` | Removed the unused base/subclass pair and their otherwise unused `math` import and local `tqdm` import/fallback. | **Removed**. |
| `core.hessian.get_self_dse_diagonal` | The used and tested chunked implementation `get_self_dse_diagonal_from_system` remains. | **Removed**. |
| `core.symplectic.xxpp_to_xpxp` | Its inverse `xpxp_to_xxpp`, used by the Williamson routines, remains. | **Removed**. |

**Removed unused imports:** `deepcopy` from `constant.py`; `dataclass` from
`field1D.py`; `pickle` and `time` from `matrix_func_approx.py`; `copy`,
`dataclass`, `matplotlib.pyplot`, `polar`, and `eig` from `symplectic.py`; and `re`
from `utils.py`. Intentional re-exports in `core/__init__.py` and
`catalog/__init__.py` remain unchanged.

## Additional model code: removed

At the user's request, the following were removed on 2026-12-29 because their
BI/Dyson/phonon workflows are moving to dedicated repositories:

| Path | Status |
| --- | --- |
| `src/core/linear_phonon.py` | **Removed**; the W(CO)6 production code does not import it. |
| `src/core/benzene_iodine.py` | **Removed**; its remaining caller was its dedicated test. |
| `src/core/phonon.py` | **Removed**; its remaining caller was its dedicated test. |
| `tests/test_linear_phonon_compatibility.py`, `tests/test_benzene_iodine.py`, `tests/test_phonon.py` | **Removed** with the corresponding models. |
| `src/core/data/benzene_iodine/` | **Removed**; its three Gaussian outputs and README were used only by the removed benzene-iodine model/tests. |

`tests/test_ipr.py` also contained three tests and helper code tied to the
already-removed `run_dyson` runners. Those obsolete runner checks were removed;
the independent cross-product estimator test was retained unchanged. Core
participation coverage also remains in `test_hkpm_multi_projector_ipr.py`.

`src/core/molecules.py`, `general_molecules.py`, `field1D.py`, `field2D.py`, and
the shared Hessian, solver, and participation code remain. README no longer
advertises the removed Dyson runner, and the Hessian docstring no longer names
the removed `BasePhonon` type. No active code, tests, or notebooks import the
three removed modules.

**Validation passed:** the full remaining suite ran **54 tests with no skips or
failures**. All **29 core imports** in the retained W(CO)6 notebooks resolve,
and `git diff --check` passes. The independent estimator test retains its
original implementation; numerical W(CO)6 model/solver code was not changed.

## Notebooks moving to dedicated repositories: removed

| Path | Reason | Status |
| --- | --- | --- |
| `src/notebook_bi/` | Benzene–iodine workflows will have a dedicated repository. | **Removed on 2026-12-29**, including both notebooks. |
| `src/notebook_dyson/` | Dyson workflows will have a dedicated repository. | **Removed on 2026-12-29**, including the exploratory notebook, four checkpoints, and `.DS_Store`. |
| `src/notebook_seira/` | SEIRA workflows will have a dedicated repository. | **Removed on 2026-12-29**, including the exploratory notebook. |

These notebook directories were removed at the user's request. README links were
updated. Model code and tests initially remained after the notebook removal;
the three models and their dedicated tests/data were subsequently removed as
recorded above. The numerical suite was not rerun for this notebook-only
removal; its earlier results are recorded below.

## Dataset directories: relocated and consolidated

The production data directory is named `SYMP_KPM_PRODUCTION_DATA/`, consistent
with Symp-KPM. Its name, notebook paths, runner/catalog defaults, remote launcher
paths, documentation, and ignore rule were updated together. The rename
preserved all 3,687 data files without copying or rewriting their contents.
After the rename, 22 affected catalog/runner tests passed, all 12 notebook data
paths resolved, the default catalog CLI found its 18 records, and all 17 remote
launchers passed shell syntax checks. No stale directory-name references remain
in repository text outside Git history and generated caches.

On 2026-12-29, `$OUTPUT_ROOT` was clarified to mean the **repository base**.
All eight root-level `datadump*` folders were consolidated under
`SYMP_KPM_PRODUCTION_DATA/`: `datadump`, `datadump_cluster`, `datadump_cluster2`,
`datadump_convergence`, `datadump_large`, `datadump_large_convergence`,
`datadump_runpod`, and `datadump_runpod_runtime`.

Each destination already contained a copy. All **3,647 overlapping files** were
checked with SHA-256 and found identical before the duplicate root copies were
removed. Existing result payloads, sidecars, locks, and directory names are
preserved in the consolidated location; no datasets were mixed or reformatted.

The legacy **30 files** formerly under `src/cluster_pkljar_wco6/` now live in
`cluster_pkljar_wco6/` directly under the repository base. They were not merged
into `datadump_cluster`: they contain old dictionary pickles, whereas that
dataset uses catalog headers plus JSON sidecars. `runpod_pkljar/` was separately
removed by the user.

All six data-consuming W(CO)6 notebooks were updated, including the standalone
moment-convergence section. The mean-field notebook now reads legacy pickles
from `$OUTPUT_ROOT/cluster_pkljar_wco6/`, defaulting to the repository base.
Default W(CO)6 runner and catalog CLI paths, relevant remote launcher outputs,
README examples, and ignore rules were updated to match the new layout.

The `hopfield_legacy_figures_3-5/` reproduction bundle is also under
`SYMP_KPM_PRODUCTION_DATA/`. It was already present there and absent from the
repository root when this follow-up began. The remaining old path in
`plot_results.ipynb` was updated, together with its ignore rule and README
entries. This bundle supplies the six 32 + 32 probe realizations used by the
current Figures 3 and 4; it is retained as calculation input.
The updated notebook path was checked, and all six selected archive payloads
match their inventory and QA checksums. All other notebook content and saved
outputs are unchanged. The bundle's `reproduce.py --help` and
`git diff --check` also pass; figure rendering was not rerun.

**Validation passed:** all 3,647 dataset files and 30 legacy files retain their
original checksums, and all **1,197 catalog records** are unchanged. All 11
notebook catalog path expressions resolve to populated datasets, and both
legacy pickles contain the configurations requested by the mean-field notebook.
Notebook metadata and saved outputs are unchanged. The catalog CLI and runner
defaults resolve to the new data directory. **22 affected catalog/runner tests
passed**, and all 17 launcher syntax/stub checks passed with the intended output
path changes. Full plotting cells and remote calculations were not run.

## Historical figure exports: removed

| Path | Evidence / replacement | Status |
| --- | --- | --- |
| `figure_wco6/` | No current production notebook source references this directory. The current manuscript notebooks export to `figure/` and `figure/SI/`; overlapping filenames do not establish identical content. | **Removed on 2026-12-29**, including all 13 historical image/PDF files, as explicitly authorized. |

Verified the directory is absent. This export-only removal changes no code;
the test results below cover the preceding code cleanup and were not rerun.

## Remote launch scripts: retained and organized

On 2026-12-29, all **17 `.cmd` recipes** were moved into `scripts/` at the user's
request: **14 Runpod** Bash scripts in `scripts/runpod/` and **3 Emory Fire**
KornShell/LoadLeveler scripts in `scripts/emory_fire/`. These are retained remote
calculation recipes, not removal candidates. The old `src/run_cmd/` directory and
standalone `.cmd` files under `src/` and the repository root have been relocated.

See [the launcher guide](scripts/README.md) for every original-to-new path,
server-specific configuration, and invocation examples. Filename collisions
were resolved by appending `_nyz300` to the earlier Runpod recipes; Fire filenames
no longer need leading underscores because their server has its own folder.

All launchers now default `REPO_DIR` to the repository's `src` directory relative
to their new location, fixing the former GPU/root-launcher path mismatch.
`REPO_DIR` overrides are retained. Fire activation now uses an equivalent absolute
path via `FIRE_CONDA_ACTIVATE`, and its scheduler directives are preserved. For
spooled Fire jobs, set `REPO_DIR` explicitly. The initial relocation preserved
scientific parameters, Python calculation commands, output destinations, and
file modes; the later dataset reorganization above deliberately updates output
paths while retaining the calculation parameters.

**Validation passed:** all 17 launchers pass syntax checks with their respective
shells (Bash or KornShell). Stub execution passed for every launcher using both
the default and overridden source directories; all 17 produced the same Python
arguments as their pre-move recipes. Fire scheduler directives and all script
file modes are unchanged. Documentation links and `git diff --check` also pass.
These checks submitted no remote jobs and ran no scientific calculations.

## Development tool: review before removal

| Path | Why marked / action |
| --- | --- |
| `src/run_wco6/debug_cufinufft_plan.py` | Standalone cuFINUFFT diagnostic, not imported by calculation runners. May move to developer tools or be omitted from the publication bundle; keep if GPU troubleshooting is supported. |

## Generated files: removed from version control

On 2026-12-29, all **166 remaining tracked generated files** were removed from
Git's index with `git rm --cached`:

| Category | Files untracked | Local copies |
| --- | --- | --- |
| Notebook checkpoints under `.ipynb_checkpoints/` | 20 | Retained. |
| Python bytecode / `__pycache__/` files | 140 | Retained. |
| macOS `.DS_Store` metadata | 6 | Retained. |

Added ignore rules for `.ipynb_checkpoints/`, `__pycache__/`, `*.py[cod]`,
`.DS_Store`, and `.pytest_cache/`. The entire `SYMP_KPM_PRODUCTION_DATA/` directory
remains ignored. No tracked pytest cache files or runtime `.lock` files remained
at this cleanup step; runtime locks and result payloads were not deleted.

These removals are staged for the next commit. All local copies were preserved,
and the remaining tracked source, notebooks, figures, and tests were left in
the index. Verification checks that no generated files remain tracked, all 166
paths are ignored, and their local contents retain their original checksums.
Numerical tests are not rerun for this Git-index and ignore-rule cleanup.

## Keep in the supported tree

- `src/core/molecules.py`: required by the W(CO)6 runners, convergence and
  mean-field notebooks, shared molecular models, and tests.
- `src/core/field1D.py`: `field2D.py` imports its implementation classes.
- `src/core/general_molecules.py`: retained with its shared-model tests.
- `src/participation.py`, `src/catalog/`, and `src/run_wco6/gpu_memory.py`: used by
  manuscript analysis or calculation runners, including imports loaded by path.
- Both Williamson solvers, both HKPM variants, projector factories, and GPU/CPU
  implementation classes: callers include tests, notebooks, and backend
  dispatch, even when a class has no direct import outside its defining module.
- `logistic.ipynb` and `mean_field_theory.ipynb`:
  optional analysis, not proven unused. The mean-field notebook's later
  section still needs legacy input files; document or split that section if
  including it in the publication bundle.
- Current manuscript notebooks, figure exports under `figure/`, result payloads, and metadata sidecars:
  preserve for reproducibility; an unused-code audit does not establish which
  scientific outputs can be discarded.

## Verification history

### Current model-removal validation

After removing the three models and their dedicated checks, the complete
remaining suite passed: **54 tests, zero failures, zero skips**. All 29 core
imports in retained notebook source cells resolve. Validation used
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src`, the temporary Matplotlib configuration
directory, and one CPU thread for OpenMP/BLAS, with:

```bash
python -m unittest discover -s tests -v
```

Full plotting cells and CUDA numerical execution were not rerun.

### Earlier cleanup validation

Validation on 2026-12-29 used Python 3.12.2, NumPy/SciPy and FINUFFT on CPU.
The existing tests all use `unittest`; pytest is not installed in this environment.

| Check | Result |
| --- | --- |
| Full existing suite, `python -m unittest discover -s tests -v` with `PYTHONPATH=src` | **Passed**: 70 discovered, 69 passed, 1 opt-in IPR integration test skipped by default. |
| Opt-in IPR integration test, explicitly enabled on a small CPU system | **Passed**: the previously skipped test checked ordered and Dyson chains against independent single-site reconstructions. |
| Core imports from notebook source cells at the code-removal pass | **Passed**: all 92 imported modules/symbols resolved before the subsequent BI/Dyson/SEIRA notebook removal. Notebook calculations and figure exports were not executed. |
| Runner CLI smoke checks (`--help`) | **Passed** for `run_wco6/run.py`, `run_wco6/run_ipr.py`, `run_dyson/run.py`, and `run_dyson/run_ipr.py`. Two pre-existing bare-phonon failures are described below. |
| Whitespace check, `git diff --check` | **Passed**. |

That earlier full suite ran with `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH=src`,
`MPLCONFIGDIR=/private/tmp/symplectic-mqed-mpl`, and `OMP_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`. To reproduce the additional
opt-in test at that stage, the command below was used. Those Dyson-specific
tests and helpers have since been removed, so this is a historical record:

```bash
PYTHONPATH=src:tests RUN_FULL_IPR_TESTS=1 TEST_IPR_N=8 \
  TEST_IPR_KPM_MOMENTS=64 TEST_IPR_NVECS=4 TEST_IPR_GRID_SIZE=256 \
  TEST_IPR_BATCH_SIZE=3 TEST_IPR_OUTPUT=/private/tmp/symplectic-mqed-cleanup-ipr.pkl \
  python -m unittest test_ipr.TestIPR.test_compute_ipr_matches_sum_of_single_atom_projectors -v
```

**Historical issue discovered:** `src/run_dyson/run_phonon.py` imported
`BundleLinearPhononChain2D` from `core.linear_phonon`, but that class is absent.
`src/run_dyson/run_phonon_ipr.py` loads that runner and fails for the same reason.
Both failed even at `--help` during the original audit; the missing class
predated the cleanup. The Dyson runners were subsequently removed from this
repository, and the unused phonon modules and their tests have now been removed
as recorded above. This is not a current production-runner issue.

At the original code-removal pass, all 70 discovered tests passed across the
default suite and explicit integration run. This does not validate the default large integration problem
size or GPU numerical execution. CuPy/CUDA are unavailable here; GPU tests that
use mocked devices passed as part of the suite.

`catalog.source_identity` hashes Python source bytes. New runs will record a
different source hash after this cleanup. Existing results and their metadata
are left intact.
