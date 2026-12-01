"""Standard 1:1 face verification evaluation (InsightFace-style 10-fold CV)."""

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from faces.data.dataset import FaceVerificationBinDataset


@torch.no_grad()
def evaluate_verification_bin(
    model,
    dataset: FaceVerificationBinDataset,
    device,
    batch_size: int = 128,
    num_workers: int = 2,
    use_flip: bool = True,
) -> dict[str, float]:
    """Evaluate 1:1 face verification on a :class:`FaceVerificationBinDataset`.

    Runs InsightFace-style 10-fold cross-validation: the N pairs are split into
    10 contiguous folds; on each fold k, the best cosine-similarity threshold
    is searched on the 9 training folds (sweep ``np.arange(-1.0, 1.0, 0.005)``
    maximizing accuracy), and accuracy is measured on the held-out test fold.

    Parameters
    ----------
    model:
        Callable accepting a batch of images and returning embeddings.
    dataset:
        Verification benchmark dataset yielding ``(img1, img2, is_same)``.
    device:
        Torch device to run inference on.
    batch_size:
        DataLoader batch size.
    num_workers:
        DataLoader worker count.
    use_flip:
        When True, horizontally-flipped embeddings are added before L2
        normalization (test-time augmentation).

    Returns
    -------
    dict with keys ``acc`` (mean accuracy), ``std`` (accuracy std across folds)
    and ``threshold`` (mean best threshold across folds).
    """
    model.eval()
    device = torch.device(device)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    sims_list: list[np.ndarray] = []
    issame_list: list[np.ndarray] = []

    for img1, img2, is_same in loader:
        img1 = img1.to(device, non_blocking=device.type == "cuda")
        img2 = img2.to(device, non_blocking=device.type == "cuda")

        e1 = model(img1)
        e2 = model(img2)

        if use_flip:
            e1 = e1 + model(torch.flip(img1, dims=[3]).contiguous())
            e2 = e2 + model(torch.flip(img2, dims=[3]).contiguous())

        e1 = F.normalize(e1, p=2, dim=1)
        e2 = F.normalize(e2, p=2, dim=1)

        sims = (e1 * e2).sum(dim=1).detach().cpu().numpy()
        sims_list.append(sims)
        issame_list.append(is_same.detach().cpu().numpy().astype(bool))

    sims = np.concatenate(sims_list)
    issame = np.concatenate(issame_list)

    n = len(sims)
    n_folds = 10
    fold_size = n // n_folds

    accs: list[float] = []
    threshs: list[float] = []

    thresholds = np.arange(-1.0, 1.0, 0.005)

    for k in range(n_folds):
        start = k * fold_size
        end = (k + 1) * fold_size if k < n_folds - 1 else n

        test_mask = np.zeros(n, dtype=bool)
        test_mask[start:end] = True
        train_mask = ~test_mask

        sims_train = sims[train_mask]
        issame_train = issame[train_mask]
        sims_test = sims[test_mask]
        issame_test = issame[test_mask]

        # Search best threshold on the training folds.
        best_thresh = 0.0
        best_acc = -1.0
        for thr in thresholds:
            pred = sims_train >= thr
            acc = float(np.mean(pred == issame_train))
            if acc > best_acc:
                best_acc = acc
                best_thresh = float(thr)

        # Evaluate on the test fold using the best threshold.
        pred_test = sims_test >= best_thresh
        acc_test = float(np.mean(pred_test == issame_test))

        accs.append(acc_test)
        threshs.append(best_thresh)

    return {
        "acc": float(np.mean(accs)),
        "std": float(np.std(accs)),
        "threshold": float(np.mean(threshs)),
    }


def evaluate_benchmarks(
    model,
    bin_paths: list[str],
    transform,
    device,
    batch_size: int = 128,
    num_workers: int = 2,
) -> dict[str, float]:
    """Evaluate verification benchmarks from a list of ``.bin`` files.

    Parameters
    ----------
    model:
        Callable accepting a batch of images and returning embeddings.
    bin_paths:
        List of paths to ``.bin`` verification benchmark files (e.g. LFW,
        CPLFW, AgeDB-30).
    transform:
        Torchvision transform applied to each image.
    device:
        Torch device to run inference on.
    batch_size:
        DataLoader batch size.
    num_workers:
        DataLoader worker count.

    Returns
    -------
    dict mapping benchmark name (file stem) to accuracy, plus ``"mean_acc"``
    with the mean across all benchmarks.
    """
    results: dict[str, float] = {}
    for bin_path in bin_paths:
        name = Path(bin_path).stem
        dataset = FaceVerificationBinDataset(bin_path, transform=transform)
        metrics = evaluate_verification_bin(
            model,
            dataset,
            device,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        results[name] = metrics["acc"]

    if results:
        results["mean_acc"] = float(np.mean(list(results.values())))
    return results
