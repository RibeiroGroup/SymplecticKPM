"""One configuration per pickle, with small, rebuildable JSON sidecars.

Pickles contain two objects: a metadata header followed by the result payload.
Only load/rebuild catalogs of trusted files (pickle can execute Python code).

# List all catalog results recursively
PYTHONPATH=src python3 -m catalog list --root SYMP_KPM_PRODUCTION_DATA/datadump

# Filter by method and parameters
PYTHONPATH=src python3 -m catalog find --root SYMP_KPM_PRODUCTION_DATA/datadump \
  --observable ldos --method lanczos-fft --seed 2 \
  --where N_yz=3 --where coupling_strength_cm=100

# Include the complete configuration and ID
PYTHONPATH=src python3 -m catalog find --root SYMP_KPM_PRODUCTION_DATA/datadump --json

# Use your actual output folder for --root. 
# Other filters include --study, --label, --moments, and --nvecs.

# to read result in Python

import sys
sys.path.insert(0, "/Users/macbook/code/symplectic_MQED/src")

from catalog import Catalog

catalog = Catalog("SYMP_KPM_PRODUCTION_DATA/datadump")
runs = catalog.find(observable="ldos", method="lanczos-fft", seed=2)

for run in runs:
    print(run["id"], run["path"], run["config"])

# Choose an ID after inspecting the matches
result = catalog.load_one(id="PASTE_FULL_ID_HERE")

# Lanczos output is an HkpmResult object
print(result.moments.shape)
print(result.projector_names)
print(result.runtime)
print(result.metadata)
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import tempfile


SCHEMA_VERSION = 1
FORMAT = "wco6-catalog"
END_MARKER = b"\nWCO6-CATALOG-END\n"


def _canonical(config):
    return json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)


def configuration_id(config):
    """Hash normalized, JSON-compatible settings, independently of key order."""
    return hashlib.sha256(_canonical(config).encode()).hexdigest()


def source_identity(src_root):
    """Record the Git revision and actual Python source, including untracked edits."""
    src_root = Path(src_root).resolve()
    digest = hashlib.sha256()
    for path in sorted(src_root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        name = path.relative_to(src_root).as_posix().encode()
        content = path.read_bytes()
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=src_root,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"commit": commit, "python_sha256": digest.hexdigest()}


@contextmanager
def _locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock inode: unlinking it would allow overlapping writers.
    with path.with_suffix(".lock").open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _atomic_write(path, writer):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".catalog-", delete=False) as handle:
            temporary = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read_header(handle):
    header = pickle.load(handle)
    if not isinstance(header, dict) or header.get("format") != FORMAT:
        raise ValueError("Not a catalog result; legacy pickles are not automatically reused")
    if header.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported catalog schema")
    if configuration_id(header["config"]) != header.get("id"):
        raise ValueError("Stored configuration does not match its identifier")
    payload_start = handle.tell()
    handle.seek(0, os.SEEK_END)
    if handle.tell() <= payload_start + len(END_MARKER):
        raise ValueError("Missing result payload")
    handle.seek(-len(END_MARKER), os.SEEK_END)
    if handle.read() != END_MARKER:
        raise ValueError("Incomplete catalog result")
    handle.seek(payload_start)
    return header


def _sidecar(path, header):
    metadata = {**header, "file": path.name, "size_bytes": path.stat().st_size}
    _atomic_write(path.with_suffix(".json"), lambda handle: handle.write(
        (json.dumps(metadata, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    ))
    return metadata


class ResultEntry:
    def __init__(self, output, config, *, study=None, label=None):
        self.config = json.loads(_canonical(config))
        self.id = configuration_id(self.config)
        output = Path(output)
        prefix = "wco6"
        if output.suffix == ".pkl" and not output.is_dir():
            prefix, output = output.stem, output.parent
        settings = self.config
        readable = f"{prefix}-{settings['observable']}-{settings['method']}"
        if "moments" in settings:
            readable += f"-M{settings['moments']}"
        if "nvecs" in settings:
            readable += f"-R{settings['nvecs']}"
        self.path = output / f"{readable}-{self.id}.pkl"
        self.study = study
        self.label = label

    def _header(self):
        return {
            "format": FORMAT, "schema_version": SCHEMA_VERSION,
            "id": self.id, "config": self.config,
            "study": self.study, "label": self.label,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    def _exists(self):
        if not self.path.exists():
            return False
        with self.path.open("rb") as handle:
            header = _read_header(handle)
            if header["config"] != self.config:
                raise ValueError(f"Configuration mismatch in {self.path}")
            if handle.tell() >= self.path.stat().st_size:
                raise ValueError(f"Missing result payload in {self.path}")
        # Recover a sidecar lost between the two atomic replacements.
        _sidecar(self.path, header)
        return True

    def exists(self):
        """Validate embedded configuration before reuse; read only the small header."""
        with _locked(self.path):
            return self._exists()

    def save(self, result, *, force=False):
        """Publish atomically; concurrent same-configuration writers cannot overwrite."""
        with _locked(self.path):
            if self._exists() and not force:
                return self.path
            header = self._header()

            def write(handle):
                pickle.dump(header, handle, protocol=pickle.HIGHEST_PROTOCOL)
                pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
                handle.write(END_MARKER)

            _atomic_write(self.path, write)
            _sidecar(self.path, header)
        return self.path


class Catalog:
    def __init__(self, root):
        self.root = Path(root)

    def find(self, **filters):
        """Return metadata records matching all exact parameter/label filters."""
        records = []
        for path in sorted(self.root.rglob("*.json")):
            metadata = json.loads(path.read_text())
            if not isinstance(metadata, dict) or metadata.get("format") != FORMAT:
                continue
            config = metadata["config"]
            if metadata.get("schema_version") != SCHEMA_VERSION or configuration_id(config) != metadata["id"]:
                raise ValueError(f"Invalid catalog metadata: {path}")
            data_path = path.with_suffix(".pkl")
            if not data_path.exists():
                continue
            values = {**config, **{key: metadata.get(key) for key in ("study", "label", "id")}}
            if all(key in values and values[key] == value for key, value in filters.items()):
                records.append({**metadata, "path": str(data_path)})
        return records

    def load_one(self, **filters):
        """Load exactly one matching result; never choose among ambiguous matches."""
        records = self.find(**filters)
        if not records:
            raise LookupError(f"No catalog results match {filters}")
        if len(records) != 1:
            keys = set().union(*(record["config"] for record in records))
            differing = sorted(key for key in keys if len({
                _canonical(record["config"].get(key)) for record in records
            }) > 1)
            raise ValueError(
                f"{len(records)} results match; differing settings: {', '.join(differing) or 'file locations/labels'}. "
                "Narrow the filters (e.g. id) or catalog root."
            )
        record = records[0]
        with Path(record["path"]).open("rb") as handle:
            header = _read_header(handle)
            if any(header[key] != record[key] for key in header):
                raise ValueError("Sidecar differs from embedded metadata; rebuild the catalog")
            return pickle.load(handle)

    def rebuild(self):
        """Recreate sidecars from trusted catalog headers; report legacy files separately."""
        rebuilt, skipped = [], []
        for path in sorted(self.root.rglob("*.pkl")):
            with _locked(path):
                try:
                    with path.open("rb") as handle:
                        header = _read_header(handle)
                except (ValueError, EOFError, pickle.UnpicklingError, KeyError):
                    skipped.append(str(path))
                    continue
                _sidecar(path, header)
                rebuilt.append(str(path))
        return {"rebuilt": rebuilt, "skipped": skipped}
