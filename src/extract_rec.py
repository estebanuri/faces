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


def read_raw_record(f, offset, next_offset):
    f.seek(offset)
    return f.read(next_offset - offset)


def parse_ir_header(raw_record):
    """Unpack MXNet RecordIO header + IRHeader (flag, label, id, id2)."""
    _, lrecord = struct.unpack("II", raw_record[:8])
    cflag = (lrecord >> 29) & 7
    # First chunk starts at byte 8; IRHeader is 24 bytes: flag(I), label(f), id(Q), id2(Q)
    if cflag == 0:
        flag, label, img_id, img_id2 = struct.unpack("IfQQ", raw_record[8:32])
    else:
        # Handle multi-part records if any
        pos = 0
        payload = bytearray()
        while pos < len(raw_record):
            _, lrec = struct.unpack("II", raw_record[pos : pos + 8])
            length = lrec & ((1 << 29) - 1)
            cf = (lrec >> 29) & 7
            payload.extend(raw_record[pos + 8 : pos + 8 + length])
            pad = (4 - (length % 4)) % 4
            pos += 8 + length + pad
            if cf == 0:
                break
        flag, label, img_id, img_id2 = struct.unpack("IfQQ", payload[:24])
    return flag, label, img_id, img_id2


def pack_ir_record(flag, label, img_id, img_id2, body=b""):
    """Pack a standard single-chunk MXNet RecordIO record."""
    payload = struct.pack("IfQQ", flag, float(label), int(img_id), int(img_id2)) + body
    magic = 0xCED7230A
    lrecord = len(payload)  # cflag = 0
    pad = (4 - (lrecord % 4)) % 4
    return struct.pack("II", magic, lrecord) + payload + (b"\x00" * pad)


def main():
    args = parse_args()

    idx_path = args.idx_path or (os.path.splitext(args.rec_path)[0] + ".idx")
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
    offsets_with_eof = offsets + [rec_file_size]

    with open(args.rec_path, "rb") as f_rec:
        # Inspect record 0 and property file to find true image count
        rec0_raw = read_raw_record(f_rec, offsets_with_eof[0], offsets_with_eof[1])
        flag0, label0, id0, id2_0 = parse_ir_header(rec0_raw)

        prop_path = os.path.join(os.path.dirname(args.rec_path), "property")
        if int(label0) > 1:
            total_available = int(label0) - 1
        elif os.path.exists(prop_path):
            with open(prop_path, "r") as f_prop:
                total_orig_classes = int(f_prop.read().strip().split(",")[0])
            total_available = len(offsets) - 1 - total_orig_classes
        else:
            total_available = len(offsets) - 1

        # Track [start_idx, end_idx] per class (1-based, inclusive start, exclusive end)
        class_ranges = {}
        if args.num_classes is not None:
            target_images = 0
            pbar = tqdm(total=args.num_classes, desc="Scanning classes", unit="cls")
            for i in range(1, total_available + 1):
                raw = read_raw_record(f_rec, offsets_with_eof[i], offsets_with_eof[i + 1])
                _, lbl_f, _, _ = parse_ir_header(raw)
                lbl = int(lbl_f)
                if lbl not in class_ranges:
                    if len(class_ranges) >= args.num_classes:
                        break
                    class_ranges[lbl] = [i, i + 1]
                    pbar.update(1)
                else:
                    class_ranges[lbl][1] = i + 1
                target_images = i
            pbar.close()
        else:
            target_images = min(args.num_images, total_available)
            for i in tqdm(range(1, target_images + 1), desc="Scanning images", unit="img"):
                raw = read_raw_record(f_rec, offsets_with_eof[i], offsets_with_eof[i + 1])
                _, lbl_f, _, _ = parse_ir_header(raw)
                lbl = int(lbl_f)
                if lbl not in class_ranges:
                    class_ranges[lbl] = [i, i + 1]
                else:
                    class_ranges[lbl][1] = i + 1

        if target_images <= 0:
            raise ValueError("No images selected for extraction.")

        num_classes_out = len(class_ranges)

        # Build equivalent Record 0: preserve original structure, updating bounds
        new_label0 = float(target_images + 1) if int(label0) > 1 else label0
        new_id0 = (target_images + 1 + num_classes_out) if id0 > 0 else id0
        new_rec0 = pack_ir_record(flag0, new_label0, new_id0, id2_0)

        # Build trailing identity metadata records (records target_images+1 .. target_images+num_classes_out)
        identity_records = []
        for cls_id in sorted(class_ranges.keys()):
            s_idx, e_idx = class_ranges[cls_id]
            # InsightFace stores identity range in id (start_idx) and id2 (end_idx)
            identity_records.append(pack_ir_record(0, float(cls_id), s_idx, e_idx))

        start_byte = offsets[1]
        end_byte = offsets_with_eof[target_images + 1]
        data_size = end_byte - start_byte

        out_rec = os.path.join(args.out_dir, "train.rec")
        out_idx = os.path.join(args.out_dir, "train.idx")
        out_prop = os.path.join(args.out_dir, "property")

        print(f"Writing {out_rec} ({target_images} images, {num_classes_out} classes)...")
        with open(out_rec, "wb") as f_out, tqdm(
            total=data_size, desc="Copying images", unit="B", unit_scale=True, unit_divisor=1024
        ) as pbar_write:
            f_out.write(new_rec0)
            f_rec.seek(start_byte)
            remaining = data_size
            chunk_size = 4 * 1024 * 1024
            while remaining > 0:
                chunk = f_rec.read(min(chunk_size, remaining))
                if not chunk:
                    break
                f_out.write(chunk)
                written = len(chunk)
                remaining -= written
                pbar_write.update(written)

            # Append trailing identity metadata records just like the original
            meta_offsets = []
            for meta_rec in identity_records:
                meta_offsets.append(f_out.tell())
                f_out.write(meta_rec)

    # Write full train.idx (record 0 + images + identity metadata records)
    rec0_len = len(new_rec0)
    with open(out_idx, "w") as f_idx:
        f_idx.write("0\t0\n")
        for i in range(1, target_images + 1):
            adjusted_offset = (offsets[i] - start_byte) + rec0_len
            f_idx.write(f"{i}\t{adjusted_offset}\n")
        for idx_offset, m_off in enumerate(meta_offsets, start=target_images + 1):
            f_idx.write(f"{idx_offset}\t{m_off}\n")

    with open(out_prop, "w") as f_prop:
        f_prop.write(f"{num_classes_out},112,112\n")

    final_mb = os.path.getsize(out_rec) / (1024**2)
    print(f"Done: {out_rec} ({final_mb:.2f} MB), train.idx, and property written to {args.out_dir}")


if __name__ == "__main__":
    main()