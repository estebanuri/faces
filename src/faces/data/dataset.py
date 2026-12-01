"""PyTorch Dataset implementations for MS1M-ArcFace RecordIO datasets and verification benchmark bins."""

import io
import pickle
from typing import Callable, Optional, Tuple, Any

import torch
from torch.utils.data import Dataset
from PIL import Image

from .recordio import IndexedRecordReader


class FaceRecordDataset(Dataset):
    """PyTorch Dataset for MS1M-ArcFace RecordIO datasets (train.rec, train.idx, property)."""

    def __init__(self, rec_path: str, idx_path: Optional[str] = None, transform: Optional[Callable] = None):
        super().__init__()
        self.rec_path = rec_path
        self.idx_path = idx_path or (rec_path[:-4] + ".idx" if rec_path.endswith(".rec") else rec_path + ".idx")
        self.transform = transform

        # Initialize reader (creates reader instance; in multiprocess DataLoader, each worker initializes its own reader instance and file descriptor)
        self.reader = IndexedRecordReader(self.rec_path, self.idx_path)
        self.num_classes = self.reader.num_classes
        self.num_images = self.reader.num_images
        self.height = self.reader.height
        self.width = self.reader.width

        # Expose class_ranges delegating to reader.get_class_ranges()
        self.class_ranges = self.reader.get_class_ranges()

    def __len__(self) -> int:
        return self.num_images

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        # Record 0 is global header. Images are at records 1 .. num_images.
        for attempt in range(5):
            curr_idx = (index + attempt) % self.num_images
            record_idx = curr_idx + 1
            header, body = self.reader.read_record(record_idx)
            label = int(header.label)

            if not body:
                continue
            try:
                img = Image.open(io.BytesIO(body)).convert("RGB")
                if self.transform is not None:
                    img = self.transform(img)
                return img, label
            except Exception as exc:
                print(f"[warn] Skipping corrupt image at record_idx={record_idx}: {exc}", flush=True)
                continue

        raise RuntimeError(
            f"Failed to decode a valid image after 5 attempts starting at index={index} in {self.rec_path}"
        )

def get_arcface_loader(
    dataset: FaceRecordDataset,
    batch_size: int = 128,
    num_workers: int = 4,
    shuffle: bool = True,
    drop_last: bool = True,
) -> torch.utils.data.DataLoader:
    """Helper function to get a PyTorch DataLoader for ArcFace training."""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
    )


def get_triplet_loader(
    dataset: FaceRecordDataset,
    p: int = 32,
    k: int = 4,
    num_workers: int = 4,
) -> torch.utils.data.DataLoader:
    """Helper function to get a PyTorch DataLoader for BatchHard Triplet Loss training using PKSampler."""
    from .samplers import PKSampler
    sampler = PKSampler(dataset.class_ranges, p=p, k=k)
    return torch.utils.data.DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )




class FaceVerificationBinDataset(Dataset):
    """PyTorch Dataset for evaluation benchmark .bin files (LFW, CFP-FP, AgeDB-30, etc.)."""

    def __init__(self, bin_path: str, transform: Optional[Callable] = None):
        super().__init__()
        self.bin_path = bin_path
        self.transform = transform

        with open(bin_path, "rb") as f:
            data = pickle.load(f, encoding="bytes")
            if isinstance(data, tuple) and len(data) == 2:
                self.bins, self.issame_list = data
            else:
                raise ValueError(f"Invalid verification benchmark bin format in {bin_path}")

    def __len__(self) -> int:
        return len(self.issame_list)

    def __getitem__(self, index: int) -> Tuple[Any, Any, torch.Tensor]:
        img1_bytes = self.bins[2 * index]
        img2_bytes = self.bins[2 * index + 1]
        is_same = self.issame_list[index]

        img1 = Image.open(io.BytesIO(img1_bytes)).convert("RGB")
        img2 = Image.open(io.BytesIO(img2_bytes)).convert("RGB")

        if self.transform is not None:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        is_same_tensor = torch.tensor(1 if is_same else 0, dtype=torch.long)
        return img1, img2, is_same_tensor

