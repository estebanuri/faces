"""Project paths and ephemeral / persistent directory resolution.

Concepts
--------
ephemeral: scratch space for heavy, regenerable data (downloads, extracted
           datasets). Typically large and fast, but not durable.
persistent: durable location for produced files (run folders, checkpoints,
            history, plots).
runs: root folder holding all run directories.

Precedence for every directory: explicit argument > environment variable > default.
Environment variables (no prefix): EPHEMERAL_DIR, PERSISTENT_DIR, RUNS_DIR.
"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Load .env (if present) without overriding variables already exported in the
# shell or by Slurm. Precedence: CLI flag > env var > .env > default.
load_dotenv(PROJECT_ROOT / ".env", override=False)

ENV_EPHEMERAL = "EPHEMERAL_DIR"
ENV_PERSISTENT = "PERSISTENT_DIR"
ENV_RUNS = "RUNS_DIR"
ENV_DATASET = "DATASET_DIR"


@dataclass
class Paths:
    """Resolved filesystem layout for a run."""

    ephemeral: Path  # scratch / heavy regenerable data
    persistent: Path  # durable outputs (default root for runs)
    runs: Path  # root folder holding all run directories
    dataset: Path  # dataset directory (resolved; not auto-created)
    project_root: Path = PROJECT_ROOT

    def as_dict(self) -> dict[str, str]:
        return {
            "project_root": str(self.project_root),
            "ephemeral": str(self.ephemeral),
            "persistent": str(self.persistent),
            "runs": str(self.runs),
            "dataset": str(self.dataset),
        }


def _resolve(explicit: str | os.PathLike | None, env_var: str, default: Path) -> Path:
    """Resolve a directory: explicit arg > env var > default; expand + resolve."""
    if explicit is not None:
        raw = str(explicit)
    elif os.environ.get(env_var):
        raw = os.environ[env_var]
    else:
        return default.resolve()
    # expandvars before expanduser so /scratch/$USER/... expands correctly.
    return Path(os.path.expandvars(raw)).expanduser().resolve()


def resolve_paths(
    ephemeral: str | os.PathLike | None = None,
    persistent: str | os.PathLike | None = None,
    runs_dir: str | os.PathLike | None = None,
    dataset: str | os.PathLike | None = None,
) -> Paths:
    """Build a Paths object.

    Defaults:
      ephemeral  -> <project_root>/scratch/data
      persistent -> <project_root>              (per spec: default is the root dir)
      runs       -> <persistent>/runs           (unless explicitly given)
      dataset    -> explicit arg > DATASET_DIR > <ephemeral>/faces_emore
    """
    persistent_path = _resolve(persistent, ENV_PERSISTENT, PROJECT_ROOT)
    ephemeral_path = _resolve(ephemeral, ENV_EPHEMERAL, PROJECT_ROOT / "scratch" / "data")
    runs_path = _resolve(runs_dir, ENV_RUNS, persistent_path / "runs")
    dataset_path = _resolve(dataset, ENV_DATASET, ephemeral_path / "faces_emore")

    # ephemeral/persistent/runs are created deliberately; dataset is NOT
    # auto-created to avoid empty folders when the dataset does not exist yet.
    for p in (ephemeral_path, persistent_path, runs_path):
        p.mkdir(parents=True, exist_ok=True)

    return Paths(
        ephemeral=ephemeral_path,
        persistent=persistent_path,
        runs=runs_path,
        dataset=dataset_path,
        project_root=PROJECT_ROOT,
    )


def next_run_dir(
    runs_root: str | os.PathLike,
    run_name: str | None = None,
    resume: bool = False,
) -> Path:
    """Return a run directory.

    If ``run_name`` is specified:
      - and ``resume=True`` and the folder already exists, reuse it (idempotent).
      - and it does not exist, create ``<runs_root>/<run_name>``.
      - and it exists and ``resume=False``, create ``<runs_root>/<run_name>_001``,
        ``_002``, etc.

    If ``run_name`` is None, create the next auto-incremented ``run_001``,
    ``run_002``, etc.
    """
    runs_root = Path(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)

    if run_name is not None:
        candidate = runs_root / run_name
        if resume and candidate.exists():
            return candidate
        if not candidate.exists():
            candidate.mkdir(parents=True)
            return candidate
        # run_name exists and resume=False -> numeric suffix
        base = run_name
        pattern_prefix = run_name + "_"
    else:
        base = "run"
        pattern_prefix = "run_"

    existing = {
        int(p.name[len(pattern_prefix):])
        for p in runs_root.iterdir()
        if p.is_dir()
        and p.name.startswith(pattern_prefix)
        and p.name[len(pattern_prefix):].isdigit()
    }
    idx = (max(existing) + 1) if existing else 1
    run_dir = runs_root / f"{pattern_prefix}{idx:03d}"
    run_dir.mkdir(parents=True)
    return run_dir
