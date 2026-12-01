"""Subset extraction utility using IndexedRecordReader and IndexedRecordWriter."""

import os
from tqdm import tqdm

from .recordio import IndexedRecordReader, pack_ir_record


def extract_subset(
    rec_path: str,
    out_dir: str,
    idx_path: str | None = None,
    num_images: int | None = 10000,
    num_classes: int | None = None,
):
    """Extract an InsightFace-equivalent subset from a RecordIO dataset.

    Can extract either a fixed number of images (-n) or all images belonging to the first N classes (-c).
    """
    idx_path = idx_path or (os.path.splitext(rec_path)[0] + ".idx")
    if not os.path.exists(rec_path):
        raise FileNotFoundError(f"Source .rec file not found: {rec_path}")
    if not os.path.exists(idx_path):
        raise FileNotFoundError(f"Source .idx file not found: {idx_path}")

    os.makedirs(out_dir, exist_ok=True)

    reader = IndexedRecordReader(rec_path, idx_path)

    try:
        # Inspect record 0
        header0, _ = reader.read_record(0)
        flag0, label0, id0, id2_0 = header0.flag, header0.label, header0.id, header0.id2

        total_available = reader.num_images
        class_ranges = {}
        target_images = 0

        if num_classes is not None:
            # Optimize using reader.get_class_ranges() if available and valid
            all_ranges = reader.get_class_ranges()
            if all_ranges:
                sorted_classes = sorted(all_ranges.keys())[:num_classes]
                print(f"Using reader.get_class_ranges() for first {len(sorted_classes)} classes...")
                extracted_class_ranges = {}
                max_img_idx_0based = 0
                for cls_id in sorted_classes:
                    start_0, end_0 = all_ranges[cls_id]
                    # Convert 0-based to 1-based record index range [start_1, end_1] inclusive
                    start_1 = start_0 + 1
                    end_1 = end_0 + 1
                    extracted_class_ranges[cls_id] = [start_1, end_1]
                    if end_1 > max_img_idx_0based:
                        max_img_idx_0based = end_1
                class_ranges = extracted_class_ranges
                target_images = max_img_idx_0based
            else:
                print(f"Scanning dataset for first {num_classes} classes...")
                with tqdm(total=num_classes, desc="Scanning classes", unit="cls") as pbar:
                    for i in range(1, total_available + 1):
                        header_i, _ = reader.read_record(i)
                        lbl = int(header_i.label)
                        if lbl not in class_ranges:
                            if len(class_ranges) >= num_classes:
                                break
                            class_ranges[lbl] = [i, i + 1]
                            pbar.update(1)
                        else:
                            class_ranges[lbl][1] = i + 1
                        target_images = i
        else:
            target_images = min(num_images, total_available)
            for i in range(1, target_images + 1):
                header_i, _ = reader.read_record(i)
                lbl = int(header_i.label)
                if lbl not in class_ranges:
                    class_ranges[lbl] = [i, i + 1]
                else:
                    class_ranges[lbl][1] = i + 1

        if target_images <= 0:
            raise ValueError("No images selected for extraction.")

        num_classes_out = len(class_ranges)

        new_label0 = float(target_images + 1)
        new_id0 = target_images + 1 + num_classes_out
        new_rec0 = pack_ir_record(flag0, new_label0, new_id0, id2_0)

        identity_records = []
        for cls_id in sorted(class_ranges.keys()):
            s_idx, e_idx = class_ranges[cls_id]
            identity_records.append(pack_ir_record(0, float(cls_id), s_idx, e_idx))

        out_rec = os.path.join(out_dir, "train.rec")
        out_idx = os.path.join(out_dir, "train.idx")
        out_prop = os.path.join(out_dir, "property")

        print(f"Writing {out_rec} ({target_images} images, {num_classes_out} classes)...")
        with open(out_rec, "wb") as f_out:
            f_out.write(new_rec0)
            with open(reader.rec_path, "rb") as f_src:
                start_byte = reader.offsets[1]
                end_byte = reader.offsets_with_eof[target_images + 1]
                data_size = end_byte - start_byte
                f_src.seek(start_byte)
                with tqdm(total=data_size, desc="Copying images", unit="B", unit_scale=True, unit_divisor=1024) as pbar_write:
                    remaining = data_size
                    chunk_size = 4 * 1024 * 1024
                    while remaining > 0:
                        chunk = f_src.read(min(chunk_size, remaining))
                        if not chunk:
                            break
                        f_out.write(chunk)
                        written = len(chunk)
                        remaining -= written
                        pbar_write.update(written)

            meta_offsets = []
            for meta_rec in identity_records:
                meta_offsets.append(f_out.tell())
                f_out.write(meta_rec)

        rec0_len = len(new_rec0)
        with open(out_idx, "w") as f_idx:
            f_idx.write("0\t0\n")
            for i in range(1, target_images + 1):
                adjusted_offset = (reader.offsets[i] - start_byte) + rec0_len
                f_idx.write(f"{i}\t{adjusted_offset}\n")
            for idx_offset, m_off in enumerate(meta_offsets, start=target_images + 1):
                f_idx.write(f"{idx_offset}\t{m_off}\n")

        with open(out_prop, "w") as f_prop:
            f_prop.write(f"{num_classes_out},112,112\n")

        print(f"Done extracting subset to {out_dir}")
    finally:
        reader.close()
