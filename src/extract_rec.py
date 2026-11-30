#!/usr/bin/env python3
import argparse
import os
import struct
from tqdm import tqdm


def parse_args():
    default_out = os.path.join(
        "/scratch", os.environ.get("USER", "user"), "faces/datasets/faces_emore"
    )
    parser = argparse.ArgumentParser(
        description="Extract a subset from a RecordIO dataset (train.rec + train.idx)."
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


def read_record_header_label(f, offset):
    f.seek(offset)
    _, lrecord = struct.unpack("II", f.read(8))
    length = lrecord & ((1 << 29) - 1)
    cflag = (lrecord >> 29) & 7
    data = f.read(length)
    while cflag != 0:
        # Align to 4-byte boundary
        pad = (4 - (length % 4)) % 4
        if pad:
            f.read(pad)
        _, lrecord = struct.unpack("II", f.read(8))
        length = lrecord & ((1 << 29) - 1)
        cflag = (lrecord >> 29) & 7
        data += f.read(length)
    _, label = struct.unpack("If", data[:8])
    return int(label)


def build_header_record(num_extracted_images):
    """Build an InsightFace-compatible record 0 header where label = num_images + 1."""
    flag = 0
    label = float(num_extracted_images + 1)
    img_id = 0
    img_id2 = 0
    payload = struct.pack("IfQQ", flag, label, img_id, img_id2)
    magic = 0xCED7230A
    lrecord = len(payload)  # cflag = 0
    return struct.pack("II", magic, lrecord) + payload


def main():
    args = parse_args()

    idx_path = args.idx_path
    if idx_path is None:
        idx_path = os.path.splitext(args.rec_path)[0] + ".idx"

    if not os.path.exists(args.rec_path):
        raise FileNotFoundError(f"Source .rec file not found: {args.rec_path}")
    if not os.path.exists(idx_path):
        raise FileNotFoundError(f"Source .idx file not found: {idx_path}")

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Reading index from: {idx_path}")
    offsets = []
    with open(idx_path, "r") as f:
        for line in f:
            _, offset = line.strip().split("\t")
            offsets.append(int(offset))

    rec_file_size = os.path.getsize(args.rec_path)

    with open(args.rec_path, "rb") as f_rec:
        # 1. Try reading total images from record 0 header label
        header_val = read_record_header_label(f_rec, offsets[0]) - 1

        # 2. Fallback: infer from property file (total_records - 1 header - num_classes identity records)
        prop_path = os.path.join(os.path.dirname(args.rec_path), "property")
        if header_val <= 0 and os.path.exists(prop_path):
            with open(prop_path, "r") as f_prop:
                num_total_classes = int(f_prop.read().strip().split(",")[0])
            header_val = len(offsets) - 1 - num_total_classes

        # 3. Final fallback: use all records after record 0
        total_available = header_val if header_val > 0 else (len(offsets) - 1)

        if args.num_classes is not None:
            target_images = 0
            seen_classes = set()
            pbar_scan = tqdm(total=args.num_classes, desc="Scanning classes", unit="cls")
            for i in range(1, total_available + 1):
                lbl = read_record_header_label(f_rec, offsets[i])
                if lbl not in seen_classes:
                    if len(seen_classes) >= args.num_classes:
                        break
                    seen_classes.add(lbl)
                    pbar_scan.update(1)
                target_images = i
            pbar_scan.close()
            num_classes_out = len(seen_classes)
        else:
            target_images = min(args.num_images, total_available)
            seen_classes = {
                read_record_header_label(f_rec, offsets[i])
                for i in tqdm(range(1, target_images + 1), desc="Counting classes", unit="img")
            }
            num_classes_out = len(seen_classes)

        if target_images <= 0:
            raise ValueError("No images selected for extraction.")

        # Byte range in the original .rec: from offsets[1] to offsets[target_images + 1] (or EOF)
        start_byte = offsets[1]
        end_byte = (
            offsets[target_images + 1]
            if (target_images + 1) < len(offsets)
            else rec_file_size
        )
        data_size = end_byte - start_byte

        out_rec = os.path.join(args.out_dir, "train.rec")
        out_idx = os.path.join(args.out_dir, "train.idx")
        out_prop = os.path.join(args.out_dir, "property")

        new_header = build_header_record(target_images)
        header_len = len(new_header)

        print(f"Extracting {target_images} images ({num_classes_out} classes) -> {out_rec}")
        with open(out_rec, "wb") as f_out, tqdm(
            total=data_size, desc="Writing train.rec", unit="B", unit_scale=True, unit_divisor=1024
        ) as pbar_write:
            f_out.write(new_header)
            f_rec.seek(start_byte)
            remaining = data_size
            chunk_size = 4 * 1024 * 1024  # 4 MB chunks for smooth progress bar updates
            while remaining > 0:
                chunk = f_rec.read(min(chunk_size, remaining))
                if not chunk:
                    break
                f_out.write(chunk)
                written = len(chunk)
                remaining -= written
                pbar_write.update(written)

    # Recompute offsets in train.idx accounting for the new header length
    with open(out_idx, "w") as f_idx:
        f_idx.write("0\t0\n")
        for i in range(1, target_images + 1):
            adjusted_offset = (offsets[i] - start_byte) + header_len
            f_idx.write(f"{i}\t{adjusted_offset}\n")

    # Write updated property file
    with open(out_prop, "w") as f_prop:
        f_prop.write(f"{num_classes_out},112,112\n")

    final_mb = os.path.getsize(out_rec) / (1024**2)
    print(f"Done: {out_rec} ({final_mb:.2f} MB), train.idx, and property written to {args.out_dir}")


if __name__ == "__main__":
    main()