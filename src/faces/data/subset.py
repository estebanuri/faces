"""Subset extraction utility using IndexedRecordReader."""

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

    print(f"Loading index {idx_path}...", flush=True)
    reader = IndexedRecordReader(rec_path, idx_path)

    try:
        header0, _ = reader.read_record(0)
        flag0, _, _, id2_0 = header0.flag, header0.label, header0.id, header0.id2

        total_available = reader.num_images
        class_ranges: dict[int, list[int]] = {}
        target_images = 0

        if num_classes is not None:
            print("Reading class metadata...", flush=True)
            all_ranges = reader.get_class_ranges()
            if all_ranges:
                # Ordenar por posición física en el .rec (start_0), NO por class_id
                physical_classes = sorted(all_ranges.items(), key=lambda kv: kv[1][0])[:num_classes]
                print(f"Using first {len(physical_classes)} physical classes from metadata...", flush=True)

                # Verificar que el bloque físico sea contiguo desde el inicio
                expected_start_0 = 0
                contiguous_ok = True
                for cls_id, (start_0, end_0) in physical_classes:
                    if start_0 != expected_start_0:
                        contiguous_ok = False
                        break
                    # start_0 / end_0 son 0-based [start, end); en el .rec 1-based son [start_0 + 1, end_0 + 1)
                    class_ranges[cls_id] = [start_0 + 1, end_0 + 1]
                    expected_start_0 = end_0

                if contiguous_ok:
                    target_images = expected_start_0
                else:
                    class_ranges = {}

            if not class_ranges:
                print(f"Scanning headers for first {num_classes} classes...", flush=True)
                with tqdm(total=num_classes, desc="Scanning classes", unit="cls") as pbar:
                    for i in range(1, total_available + 1):
                        lbl = int(reader.read_header(i).label)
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
                lbl = int(reader.read_header(i).label)
                if lbl not in class_ranges:
                    class_ranges[lbl] = [i, i + 1]
                else:
                    class_ranges[lbl][1] = i + 1

        if target_images <= 0:
            raise ValueError("No images selected for extraction.")

        # Validar que los class_id extraídos sean 0 .. num_classes_out - 1;
        # si no lo son, fallar explícitamente o avisar para evitar IndexError en CrossEntropyLoss.
        sorted_cls_ids = sorted(class_ranges.keys())
        num_classes_out = len(sorted_cls_ids)
        if sorted_cls_ids != list(range(num_classes_out)):
            raise ValueError(
                f"Extracted class IDs are not contiguous 0..{num_classes_out - 1} "
                f"(min={sorted_cls_ids[0]}, max={sorted_cls_ids[-1]}). "
                "Training requires labels in [0, num_classes - 1]."
            )

        new_label0 = float(target_images + 1)
        new_id0 = target_images + 1 + num_classes_out
        new_rec0 = pack_ir_record(flag0, new_label0, new_id0, id2_0)

        identity_records = []
        for cls_id in sorted_cls_ids:
            s_idx, e_idx = class_ranges[cls_id]
            identity_records.append(pack_ir_record(0, float(cls_id), s_idx, e_idx))

        out_rec = os.path.join(out_dir, "train.rec")
        out_idx = os.path.join(out_dir, "train.idx")
        out_prop = os.path.join(out_dir, "property")

        print(f"Writing {out_rec} ({target_images} images, {num_classes_out} classes)...", flush=True)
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
        idx_lines = ["0\t0"]
        for i in range(1, target_images + 1):
            adjusted_offset = (reader.offsets[i] - start_byte) + rec0_len
            idx_lines.append(f"{i}\t{adjusted_offset}")
        for idx_offset, m_off in enumerate(meta_offsets, start=target_images + 1):
            idx_lines.append(f"{idx_offset}\t{m_off}")

        with open(out_idx, "w") as f_idx:
            f_idx.write("\n".join(idx_lines) + "\n")

        with open(out_prop, "w") as f_prop:
            f_prop.write(f"{num_classes_out},112,112\n")

        print(f"Done extracting subset to {out_dir}", flush=True)
    finally:
        reader.close()