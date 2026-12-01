"""Decoupled run-reporting utilities: run report, CSV history, plots.

Uses matplotlib with the "Agg" backend (headless-friendly).
"""

import csv
import json
import platform
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _torch_env() -> dict:
    info = {"python": platform.python_version()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
        mps = getattr(torch.backends, "mps", None)
        info["mps"] = bool(mps is not None and mps.is_available())
    except ImportError:
        info["torch"] = "not installed"
    return info


def _asdict(obj):
    try:
        from dataclasses import asdict, is_dataclass

        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)
    except Exception:
        pass
    return str(obj)


def write_run_report(run_dir, config_dict, model=None, criterion=None) -> Path:
    """Write ``run_report.txt`` capturing the full run configuration.

    Parameters
    ----------
    run_dir:
        Directory where the report is written.
    config_dict:
        Dictionary of hyperparameters / configuration to record.
    model:
        Optional torch.nn.Module; if given, total and trainable parameter
        counts are reported.
    criterion:
        Optional criterion (kept for interface compatibility; currently only
        noted in the report when it is a module with a repr).
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "run_report.txt"

    lines = [
        "RUN REPORT",
        "=" * 70,
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"run_dir: {run_dir}",
        "",
        "ENVIRONMENT",
        "-" * 70,
    ]
    for k, v in _torch_env().items():
        lines.append(f"  {k}: {v}")

    lines += ["", "HYPERPARAMETERS", "-" * 70]
    if isinstance(config_dict, dict):
        for k, v in config_dict.items():
            lines.append(f"  {k}: {v}")
    else:
        lines.append(f"  {_asdict(config_dict)}")

    if criterion is not None:
        lines += ["", "CRITERION", "-" * 70, f"  {criterion}"]

    if model is not None:
        try:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            lines += [
                "",
                "PARAMETERS",
                "-" * 70,
                f"  total: {total_params:,}",
                f"  trainable: {trainable_params:,}",
            ]
        except Exception:
            pass

    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def append_history_csv(run_dir, row: dict) -> Path:
    """Append a single epoch row to history.csv, creating it with a header if needed."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "history.csv"
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return csv_path


def load_history_csv(run_dir) -> dict[str, list]:
    """Load history.csv into {column: [values]}; numeric strings become floats."""
    csv_path = Path(run_dir) / "history.csv"
    if not csv_path.exists():
        return {}
    history: dict[str, list] = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                if k is None:
                    continue
                if v in ("", None):
                    history.setdefault(k, []).append(None)
                    continue
                try:
                    history.setdefault(k, []).append(float(v))
                except (TypeError, ValueError):
                    history.setdefault(k, []).append(v)
    return history


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_history(run_dir, history: dict[str, list]) -> dict[str, Path]:
    """Generate benchmark/loss plots from a history dict.

    Parameters
    ----------
    run_dir:
        Directory where plots are written (under ``plots/``).
    history:
        Dictionary mapping column name -> list of values (as returned by
        :func:`load_history_csv`).

    Returns
    -------
    dict[str, Path]
        Mapping of plot name to saved file path.
    """
    run_dir = Path(run_dir)
    paths: dict[str, Path] = {}
    if not history:
        return paths

    epochs = history.get("epoch")
    base_x = epochs if epochs else list(range(1, len(next(iter(history.values()))) + 1))

    def _get_xy(y_key):
        if y_key not in history:
            return [], []
        y = history[y_key]
        curr_x = base_x[: len(y)] if len(base_x) >= len(y) else list(range(1, len(y) + 1))
        valid_pairs = [(xi, yi) for xi, yi in zip(curr_x, y) if yi is not None and xi is not None]
        if not valid_pairs:
            return [], []
        rx, ry = zip(*valid_pairs)
        return list(rx), list(ry)

    # --- loss + lr plot ---
    fig, ax = plt.subplots(figsize=(9, 4.5))
    tx, ty = _get_xy("train_loss")
    if tx and ty:
        ax.plot(tx, ty, marker="o", linestyle="-", label="train_loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    lx, ly = _get_xy("lr")
    if lx and ly:
        ax2 = ax.twinx()
        ax2.plot(lx, ly, color="gray", linestyle="--", alpha=0.5, label="lr")
        ax2.set_ylabel("Learning Rate", color="gray")
        ax2.tick_params(axis="y", labelcolor="gray")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="best")

    plt.tight_layout()
    p = run_dir / "plots" / "loss_lr.png"
    _save(fig, p)
    paths["loss_lr"] = p

    # --- benchmarks accuracy plot ---
    fig, ax = plt.subplots(figsize=(9, 4.5))

    benchmark_keys = sorted(
        k for k in history if k.startswith("valid_") and k != "valid_mean_acc"
    )
    any_plotted = False
    for key in benchmark_keys:
        vx, vy = _get_xy(key)
        if vx and vy:
            label = key[len("valid_"):]
            ax.plot(vx, vy, marker="o", linestyle="-", label=label)
            any_plotted = True

    mx, my = _get_xy("valid_mean_acc")
    if mx and my:
        ax.plot(mx, my, marker="s", linestyle="-", color="black", label="mean_acc")
        any_plotted = True

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Verification Benchmarks Accuracy")
    ax.grid(True, alpha=0.3)
    if any_plotted:
        ax.legend(loc="best")

    plt.tight_layout()
    p = run_dir / "plots" / "benchmarks_acc.png"
    _save(fig, p)
    paths["benchmarks_acc"] = p

    return paths
