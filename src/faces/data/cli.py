#!/usr/bin/env python3
"""CLI script to extract subsets from InsightFace RecordIO datasets using the faces_data package."""

import argparse
import os
from dotenv import load_dotenv

from .subset import extract_subset


def parse_args():
    default_out = os.path.expandvars(
        os.environ.get(
            "DATASET_DIR",
            "/scratch/$USER/face/faces_emore",
        )
    )
    parser = argparse.ArgumentParser(
        description="Extract an InsightFace-equivalent subset from a RecordIO dataset."
    )
    parser.add_argument(
        "--rec-path",
        type=str,
        default="/data/i308/faces/faces_emore/train.rec",
        help="Path to the source train.rec file.",
    )
    parser.add_argument(
        "--idx-path",
        type=str,
        default=None,
        help="Path to the source train.idx file (defaults to --rec-path with .idx extension).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=default_out,
        help=f"Output directory (default: {default_out}).",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "-n",
        "--num-images",
        type=int,
        default=10000,
        help="Number of images to extract (default: 10000).",
    )
    group.add_argument(
        "-c",
        "--num-classes",
        type=int,
        default=None,
        help="Extract all images belonging to the first N identities/classes.",
    )
    return parser.parse_args()


def main():
    # Load .env (if present) before parsing args so env vars are available for
    # defaults. Existing exported shell/Slurm variables take precedence.
    load_dotenv(override=False)
    args = parse_args()
    extract_subset(
        rec_path=args.rec_path,
        out_dir=args.out_dir,
        idx_path=args.idx_path,
        num_images=args.num_images if args.num_classes is None else None,
        num_classes=args.num_classes,
    )


if __name__ == "__main__":
    main()

