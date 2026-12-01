"""faces package: face-recognition training, data, models, losses, and reporting.

Consolidates the previously loose modules under a single root package::

    src/faces/
        __init__.py
        paths.py
        seed.py
        trainer.py
        train.py
        evaluation.py
        reporting.py
        losses.py

        models/         (backbones: iresnet)
        data/           (RecordIO datasets, samplers, CLI)
"""


__all__ = [
    "paths",
    "seed",
    "trainer",
    "train",
    "evaluation",
    "reporting",
    "losses",
    "models",
    "data",
]
