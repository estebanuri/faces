"""PKSampler for PK-sampling (P classes, K samples per class) in metric learning (Triplet Loss)."""

import random
from typing import Iterator, Dict, Tuple, List
from torch.utils.data import Sampler


class PKSampler(Sampler[List[int]]):
    """PKSampler for BatchHard Triplet Loss training.
    
    Samples P distinct classes per batch, and K samples per class,
    yielding a batch of size P * K sample indices.
    Sampling is without replacement if class has >= K images, and with replacement if < K.
    """

    def __init__(self, class_ranges: Dict[int, Tuple[int, int]], p: int, k: int, batch_size: int | None = None):
        super().__init__(None)
        self.class_ranges = class_ranges
        self.p = p
        self.k = k
        self.batch_size = batch_size or (p * k)
        
        # Filter valid classes that have at least 1 image [start, end)
        self.classes = [c for c, (start, end) in class_ranges.items() if start < end]
        if len(self.classes) < self.p:
            raise ValueError(f"PKSampler requires at least p={self.p} classes, but only {len(self.classes)} available.")

        # Precompute index lists per class for efficient sampling using semi-open range [start, end)
        self.class_indices: Dict[int, List[int]] = {}
        for c, (start, end) in self.class_ranges.items():
            if start < end:
                self.class_indices[c] = list(range(start, end))

        # Estimate total number of batches per epoch (e.g. covering all available classes or images roughly once)
        total_samples = sum(len(idxs) for idxs in self.class_indices.values())
        self.num_batches = max(1, total_samples // self.batch_size)

    def __iter__(self) -> Iterator[List[int]]:
        # Shuffle classes each epoch
        classes = list(self.classes)
        random.shuffle(classes)

        class_cursor = 0
        for _ in range(self.num_batches):
            batch_indices = []
            selected_classes = []
            
            # Select p classes for this batch
            while len(selected_classes) < self.p:
                if class_cursor >= len(classes):
                    random.shuffle(classes)
                    class_cursor = 0
                selected_classes.append(classes[class_cursor])
                class_cursor += 1

            for c in selected_classes:
                indices = self.class_indices[c]
                if len(indices) >= self.k:
                    # Without replacement
                    sampled = random.sample(indices, self.k)
                else:
                    # With replacement if fewer than k images available
                    sampled = random.choices(indices, k=self.k)
                batch_indices.extend(sampled)

            yield batch_indices

    def __len__(self) -> int:
        return self.num_batches

