#!/usr/bin/env python3
"""CLI entrypoint to launch face-recognition training experiments.

Example
-------
    python src/faces/train.py \\
        --rec-path data/faces_emore/train.rec \\
        --val-bins data/benchmarks/lfw.bin data/benchmarks/cplfw.bin \\
        --arch iresnet50 --loss arcface --epochs 20 --batch-size 128 \\
        --run-name exp_arcface_iresnet50
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv

import torch
from torch.optim import lr_scheduler
from torchvision import transforms

# Ensure ``src/`` is importable when running this file directly as a script
# (``python src/faces/train.py``) without installing the package.
_SRC_ROOT = Path(__file__).resolve().parents[1]  # .../faces/src
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from faces.data.dataset import (  # noqa: E402
    FaceRecordDataset,
    FaceVerificationBinDataset,
    get_arcface_loader,
    get_triplet_loader,
)
from faces.paths import next_run_dir, resolve_paths  # noqa: E402
from faces.seed import seed_everything  # noqa: E402
from faces.trainer import Trainer  # noqa: E402
from faces.losses import (  # noqa: E402
    AdaFaceLoss,
    ArcFaceLoss,
    BatchHardTripletLoss,
    MagFaceLoss,
)
from faces.models import iresnet18, iresnet34, iresnet50, iresnet100  # noqa: E402

ARCHS = {
    "iresnet18": iresnet18,
    "iresnet34": iresnet34,
    "iresnet50": iresnet50,
    "iresnet100": iresnet100,
}

LOSSES = {
    "arcface": ArcFaceLoss,
    "adaface": AdaFaceLoss,
    "magface": MagFaceLoss,
    "triplet": BatchHardTripletLoss,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a face-recognition model on MS1M-style RecordIO data."
    )

    # ---- paths / run ------------------------------------------------------
    parser.add_argument(
        "--rec-path",
        default=None,
        help="Path to the training train.rec (MS1M / CASIA / subset). "
        "Defaults to <DATASET_DIR>/train.rec if not given.",
    )
    parser.add_argument(
        "--idx-path",
        default=None,
        help="Path to train.idx (defaults to --rec-path with .idx extension).",
    )
    parser.add_argument(
        "--val-bins",
        nargs="*",
        default=None,
        help="List of verification .bin files "
        "(e.g. --val-bins lfw.bin cplfw.bin agedb_30.bin). "
        "Defaults to VAL_BINS env var (space-separated).",
    )
    parser.add_argument(
        "--ephemeral-dir", default=None, help="Scratch dir for heavy regenerable data."
    )
    parser.add_argument(
        "--persistent-dir",
        default=None,
        help="Durable dir for produced files (runs, checkpoints, ...).",
    )
    parser.add_argument(
        "--runs-dir", default=None, help="Root folder holding all run directories."
    )
    parser.add_argument("--run-name", default=None, help="Name of the run directory.")
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to a checkpoint or a run directory "
        "(uses checkpoints/last_model.pth).",
    )

    # ---- model / loss -----------------------------------------------------
    parser.add_argument(
        "--arch",
        choices=list(ARCHS),
        default="iresnet18",
        help="Backbone architecture.",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Load public pretrained weights for the backbone (when available).",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.0, help="Backbone dropout probability."
    )
    parser.add_argument(
        "--embedding-size",
        type=int,
        default=512,
        help="Embedding dimension (num_features).",
    )
    parser.add_argument(
        "--loss",
        choices=list(LOSSES),
        default="arcface",
        help="Loss function.",
    )
    parser.add_argument(
        "--s",
        type=float,
        default=64.0,
        help="Scale factor (arcface/adaface/magface).",
    )
    parser.add_argument(
        "--m",
        type=float,
        default=0.50,
        help="Margin (arcface/adaface). MagFace uses l_margin/u_margin defaults instead.",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.3,
        help="Margin for triplet loss.",
    )

    # ---- training ---------------------------------------------------------
    parser.add_argument(
        "--epochs", type=int, default=20, help="Number of epochs."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size (arcface/adaface/magface).",
    )
    parser.add_argument(
        "--pk-p", type=int, default=32, help="P classes per batch (triplet)."
    )
    parser.add_argument(
        "--pk-k", type=int, default=4, help="K samples per class (triplet)."
    )
    parser.add_argument("--lr", type=float, default=0.1, help="Base learning rate.")
    parser.add_argument(
        "--head-lr",
        type=float,
        default=None,
        help="Optional LR for the criterion head (two param groups). "
        "Useful when fine-tuning from --pretrained.",
    )
    parser.add_argument(
        "--optimizer",
        choices=["sgd", "adamw"],
        default="sgd",
        help="Optimizer.",
    )
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum.")
    parser.add_argument(
        "--weight-decay", type=float, default=5e-4, help="Weight decay."
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=int(os.getenv("NUM_WORKERS", "4")),
        help="DataLoader workers (defaults to NUM_WORKERS env var or 4).",
    )
    parser.add_argument(
        "--mixed-precision",
        default=os.getenv("MIXED_PRECISION", "auto"),
        help="Mixed precision mode: auto, fp16, bf16, or none (defaults to "
        "MIXED_PRECISION env var or auto).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default=os.getenv("DEVICE", "auto"),
        help="Compute device: auto (cuda > mps > cpu), cpu, cuda, or mps "
        "(defaults to DEVICE env var or auto).",
    )
    parser.add_argument(
        "--seed", type=int, default=int(os.getenv("SEED", "42")), help="Random seed."
    )
    parser.add_argument(
        "--debug",
        nargs="?",
        const=4,
        default=0,
        type=int,
        help="Debug mode: cap batches per epoch "
        "(default 0=off; bare flag => 4).",
    )

    return parser.parse_args(argv)


def build_criterion(
    loss_name: str,
    num_classes: int,
    embedding_size: int,
    args: argparse.Namespace,
) -> torch.nn.Module:
    """Instantiate the loss, respecting each loss' own constructor signature."""
    if loss_name == "arcface":
        return ArcFaceLoss(
            embedding_size=embedding_size,
            num_classes=num_classes,
            s=args.s,
            m=args.m,
        )
    if loss_name == "adaface":
        return AdaFaceLoss(
            embedding_size=embedding_size,
            num_classes=num_classes,
            m=args.m,
            s=args.s,
        )
    if loss_name == "magface":
        # MagFaceLoss uses l_margin/u_margin, NOT m -> do not pass args.m.
        return MagFaceLoss(
            embedding_size=embedding_size,
            num_classes=num_classes,
            s=args.s,
        )
    if loss_name == "triplet":
        return BatchHardTripletLoss(margin=args.margin)
    raise ValueError(f"Unknown loss: {loss_name}")


def build_optimizer(
    args: argparse.Namespace,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
) -> torch.optim.Optimizer:
    """Build the optimizer, optionally splitting backbone vs head param groups."""
    crit_params = list(criterion.parameters())
    if args.head_lr is not None:
        param_groups = [
            {"params": model.parameters(), "lr": args.lr},
            {"params": crit_params, "lr": args.head_lr},
        ]
    elif crit_params:
        param_groups = [
            {"params": model.parameters(), "lr": args.lr},
            {"params": crit_params, "lr": args.lr},
        ]
    else:
        param_groups = [{"params": model.parameters(), "lr": args.lr}]

    if args.optimizer == "sgd":
        return torch.optim.SGD(
            param_groups,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    return torch.optim.AdamW(
        param_groups,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )


def _pick_device(device_arg: str = "auto") -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main(argv: list[str] | None = None) -> None:
    # Load .env (if present) before parsing args so env vars are available for
    # defaults. Existing exported shell/Slurm variables take precedence.
    load_dotenv(override=False)
    args = parse_args(argv)
    seed_everything(args.seed)

    # ---- paths / run dir --------------------------------------------------
    paths = resolve_paths(
        ephemeral=args.ephemeral_dir,
        persistent=args.persistent_dir,
        runs_dir=args.runs_dir,
    )
    resume = bool(args.resume)

    # ---- resolve rec-path: CLI flag > DATASET_DIR/train.rec > error -------
    if args.rec_path is not None:
        rec_path = Path(os.path.expandvars(args.rec_path))
    else:
        rec_path = paths.dataset / "train.rec"
        if not rec_path.exists():
            raise FileNotFoundError(
                "--rec-path was not provided and "
                f"{rec_path} does not exist. Pass --rec-path explicitly or "
                "set DATASET_DIR in .env."
            )

    # ---- resolve val-bins: CLI flag > VAL_BINS env > skip missing ---------
    if args.val_bins is not None:
        val_bins = args.val_bins
    else:
        val_bins = os.getenv("VAL_BINS", "").split()
    resolved_val_bins: list[str] = []
    for b in val_bins:
        bp = Path(os.path.expandvars(b))
        if not bp.exists():
            candidate = paths.dataset / b
            if candidate.exists():
                bp = candidate
            else:
                warnings.warn(
                    f"Validation bin '{b}' not found on disk; skipping it."
                )
                continue
        resolved_val_bins.append(str(bp))

    run_dir: Path | None = None
    ckpt_path: Path | None = None
    if args.resume:
        p = Path(args.resume)
        if p.is_dir():
            run_dir = p.resolve()
            ckpt_path = run_dir / "checkpoints" / "last_model.pth"
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"No se encontró checkpoints/last_model.pth en {run_dir}"
                )
        else:
            ckpt_path = p.resolve()
            run_dir = ckpt_path.parent.parent.resolve()
    if run_dir is None:
        run_dir = next_run_dir(paths.runs, args.run_name, resume=resume)
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- transforms -------------------------------------------------------
    train_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )

    # ---- data -------------------------------------------------------------
    dataset = FaceRecordDataset(
        str(rec_path), idx_path=args.idx_path, transform=train_transform
    )

    if args.loss == "triplet":
        train_loader = get_triplet_loader(
            dataset, p=args.pk_p, k=args.pk_k, num_workers=args.num_workers
        )
    else:
        train_loader = get_arcface_loader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

    # ---- model / loss -----------------------------------------------------
    model = ARCHS[args.arch](
        pretrained=args.pretrained,
        dropout=args.dropout,
        num_features=args.embedding_size,
    )
    criterion = build_criterion(
        args.loss, dataset.num_classes, args.embedding_size, args
    )

    device = _pick_device(args.device)
    model = model.to(device)
    criterion = criterion.to(device)

    # ---- optimizer / scheduler -------------------------------------------
    optimizer = build_optimizer(args, model, criterion)
    scheduler = lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * len(train_loader)
    )

    # ---- validation datasets ---------------------------------------------
    val_datasets: dict[str, FaceVerificationBinDataset] = {}
    for b in resolved_val_bins:
        bp = Path(b)
        val_datasets[bp.stem] = FaceVerificationBinDataset(
            str(bp), transform=val_transform
        )

    # ---- mixed precision (normalize none/"" to None) ----------------------
    mixed_precision = args.mixed_precision
    if mixed_precision is not None and str(mixed_precision).strip().lower() in (
        "",
        "none",
    ):
        mixed_precision = None

    # ---- trainer ----------------------------------------------------------
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_datasets=val_datasets,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        run_dir=run_dir,
        epochs=args.epochs,
        mixed_precision=mixed_precision,
        eval_every=1,
        val_batch_size=128,
        num_workers=args.num_workers,
        debug_batches=args.debug,
        scheduler_step_per_batch=True,
    )

    if ckpt_path is not None:
        start_epoch = trainer.load_checkpoint(ckpt_path)
        print(f"[resume] checkpoint {ckpt_path} -> start_epoch={start_epoch}")

    completed = trainer.run(config=vars(args))
    print(
        f"[done] run_dir={run_dir} status={completed['status']} "
        f"final_epoch={completed['final_epoch']} "
        f"best_mean_acc={completed['best_mean_acc']:.4f}"
    )


if __name__ == "__main__":
    main()


