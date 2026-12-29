# WCO6 result catalog

Both WCO6 runners save one configuration/realization per file. Related projector
channels remain together inside that result. Files have a readable prefix and a
full SHA-256 configuration identifier. JSON sidecars form a distributed manifest:
search reads metadata only, without loading result arrays or updating a shared index.

## Run and find

From the repository root:

```bash
python src/run_wco6/run.py -m lanczos-fft -N 3 -s 2 -g 100 \
  --kpm-moments 10000 --nvecs 32 -O SYMP_KPM_PRODUCTION_DATA/datadump/convergence \
  --study convergence --label high_nvecs

python src/run_wco6/run_ipr.py -m lanczos-fft -N 3 -s 2 -g 100 \
  --kpm-moments 10000 --nvecs 32 --batch-size 100 -O SYMP_KPM_PRODUCTION_DATA/datadump/convergence \
  --study convergence --label high_nvecs

PYTHONPATH=src python -m catalog list --root SYMP_KPM_PRODUCTION_DATA/datadump --study convergence
PYTHONPATH=src python -m catalog find --root SYMP_KPM_PRODUCTION_DATA/datadump --observable ipr \
  --moments 10000 --nvecs 32 --seed 2
PYTHONPATH=src python -m catalog find --root SYMP_KPM_PRODUCTION_DATA/datadump \
  --where precision=double --where ignore_V=true --where 'composition=[2,2]' --json
```

`list` and `find` both accept the same exact-match filters. Use `--json` for all
saved settings, including source identity; `--where KEY=VALUE` supports any other
top-level configuration field. Float filters are exact, not approximate.

`-O` accepts a directory. For compatibility with existing sweep commands,
`-O path/control.pkl` supplies the directory and a readable `control` prefix;
it now produces `path/control-<observable>-<method>-M…-R…-<hash>.pkl`.
It never overwrites the old `control.pkl`. The runners print the actual path.
Default output is the repository's `SYMP_KPM_PRODUCTION_DATA/datadump` directory.

## Python lookup

With `src` on `PYTHONPATH`:

```python
from catalog import Catalog

catalog = Catalog("SYMP_KPM_PRODUCTION_DATA/datadump")
runs = catalog.find(study="convergence", observable="ipr", nvecs=32)
for run in runs:
    print(run["path"], run["config"])

result = catalog.load_one(
    observable="ipr", moments=10000, nvecs=32, seed=2, nufft_eps=1e-5,
)
# Or select an exact record after inspecting its configuration:
result = catalog.load_one(id=runs[0]["id"])
```

`load_one` returns the original result object (an HKPM result or result dictionary).
It raises on zero matches or multiple matches; ambiguity reports the differing
settings. Duplicate copies in separate folders also require narrowing the root.

To view search results as a pandas DataFrame (requires pandas):

```python
from catalog import to_dataframe

df = to_dataframe(catalog.find(observable="ipr"))
print(df[["id", "method", "seed", "path"]])
```

Each run becomes one row. Configuration keys become columns alongside record
metadata; nested values such as `source` and `composition` remain dicts/lists.
Record metadata wins if column names overlap. Empty searches return an empty
DataFrame. Conversion does not load pickle payloads or modify the records.

## Identity and storage

The identifier hashes sorted JSON with a versioned schema, observable, solver
arguments, resolved geometry/population, and implementation identity. Defaults
for population, plane coordinate, frequency cutoff, and IPR moment count are
resolved before hashing. `moments` means the effective number used by the solver;
for IPR, an explicit `--max-moment` overrides `--kpm-moments`.
Batch size and numerical precision participate in the hash. Inactive solver
arguments are conservatively retained, so changing them can create an extra file.

The implementation identity contains the Git commit and a digest of the Python
files under `src`, including uncommitted/untracked source. This is deliberately
conservative: even an unrelated Python edit under `src` invalidates reuse.
Output paths, `--force`, `--study`, and `--label` do not affect the hash.
Labels are saved at creation; skipping an existing result preserves its labels.

Each pickle contains a small metadata header as its first pickle object, followed
by the result as its second object and a completion marker. Use `Catalog.load_one`
instead of a single `pickle.load`. The complete configuration is embedded in the
header and duplicated in the `.json` sidecar. Reuse checks the embedded configuration
and completion marker without loading large arrays. This is not a payload checksum.

Writes use temporary files and atomic replacement, with a per-result POSIX lock.
Concurrent writers for the same configuration preserve the first completed result
unless `--force` is used; distinct configurations use separate files. Computation
itself is not locked, so two concurrent identical jobs may both perform the work.
Persistent `.lock` files are intentional. This assumes a filesystem supporting
POSIX advisory locks and atomic rename, as on the supported Linux/macOS workflows.

If a job stops after publishing the pickle but before its sidecar, rerunning the
same command repairs the sidecar. You can also rebuild all sidecars:

```bash
PYTHONPATH=src python -m catalog rebuild --root SYMP_KPM_PRODUCTION_DATA/datadump
```

Rebuild reads the small embedded headers and reports legacy/invalid files as skipped.
Legacy tuple-keyed dictionaries are not automatically imported because their keys
cannot establish the missing configuration. Existing notebooks that read those
files continue to work on the old files; use the catalog API for new outputs.
Only load or rebuild trusted pickle files, as unpickling can execute Python code.

This catalog does not combine independent probe batches or perform automatic
moment reuse across convergence runs. Saved LDOS moments remain available for
manual reconstruction at lower orders.
