"""Low-level RecordIO binary parser, packer, IndexedRecordReader, and IndexedRecordWriter."""

import os
import struct
from dataclasses import dataclass
from typing import BinaryIO, List, Tuple


@dataclass
class IRHeader:
    """InsightFace RecordIO IRHeader structure."""
    flag: int
    label: float
    id: int
    id2: int


def parse_ir_header(raw_record: bytes) -> IRHeader:
    """Unpack MXNet RecordIO header + IRHeader (flag, label, id, id2)."""
    if len(raw_record) < 8:
        raise ValueError(f"Raw record too short: {len(raw_record)} bytes")

    _, lrecord = struct.unpack("II", raw_record[:8])
    cflag = (lrecord >> 29) & 7

    if cflag == 0:
        if len(raw_record) < 32:
            raise ValueError(f"Record too short for single chunk IRHeader: {len(raw_record)} bytes")
        flag, label, img_id, img_id2 = struct.unpack("IfQQ", raw_record[8:32])
        return IRHeader(flag=flag, label=label, id=img_id, id2=img_id2)
    else:
        pos = 0
        payload = bytearray()
        while pos < len(raw_record):
            if pos + 8 > len(raw_record):
                break
            _, lrec = struct.unpack("II", raw_record[pos : pos + 8])
            length = lrec & ((1 << 29) - 1)
            cf = (lrec >> 29) & 7
            payload.extend(raw_record[pos + 8 : pos + 8 + length])
            pad = (4 - (length % 4)) % 4
            pos += 8 + length + pad
            if cf == 0:
                break
        if len(payload) < 24:
            raise ValueError(f"Assembled multi-chunk payload too short for IRHeader: {len(payload)} bytes")
        flag, label, img_id, img_id2 = struct.unpack("IfQQ", payload[:24])
        return IRHeader(flag=flag, label=label, id=img_id, id2=img_id2)


def pack_ir_record(flag: int, label: float, img_id: int, img_id2: int, body: bytes = b"") -> bytes:
    """Pack a standard single-chunk MXNet RecordIO record with IRHeader."""
    payload = struct.pack("IfQQ", flag, float(label), int(img_id), int(img_id2)) + body
    magic = 0xCED7230A
    lrecord = len(payload)
    pad = (4 - (lrecord % 4)) % 4
    return struct.pack("II", magic, lrecord) + payload + (b"\x00" * pad)


class IndexedRecordReader:
    """Reader for MXNet RecordIO .rec and .idx files supporting thread-safe / multi-worker access."""

    def __init__(self, rec_path: str, idx_path: str, property_path: str | None = None):
        self.rec_path = rec_path
        self.idx_path = idx_path
        self.property_path = property_path or os.path.join(os.path.dirname(rec_path), "property")
        if not os.path.exists(self.rec_path):
            raise FileNotFoundError(f"Record file not found: {self.rec_path}")
        if not os.path.exists(self.idx_path):
            raise FileNotFoundError(f"Index file not found: {self.idx_path}")

        self.offsets: List[int] = []
        with open(self.idx_path, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    self.offsets.append(int(parts[1]))

        self.rec_file_size = os.path.getsize(self.rec_path)
        self.offsets_with_eof = self.offsets + [self.rec_file_size]

        with open(self.rec_path, "rb") as f_rec:
            rec0_raw = self._read_raw(f_rec, self.offsets_with_eof[0], self.offsets_with_eof[1])
            header0 = parse_ir_header(rec0_raw)

        self.num_images = 0
        self.num_classes = 0

        # Leer primero el archivo property (si existe) para obtener num_classes, height, width.
        if os.path.exists(self.property_path):
            with open(self.property_path, "r") as f_prop:
                prop_line = f_prop.readline().strip()
                if prop_line:
                    parts = prop_line.split(",")
                    self.num_classes = int(parts[0])
                    self.height = int(parts[1]) if len(parts) > 1 else 112
                    self.width = int(parts[2]) if len(parts) > 2 else 112
                else:
                    self.height, self.width = 112, 112
        else:
            self.height, self.width = 112, 112

        # Determinar num_images exactamente.
        if int(header0.label) > 1:
            # header0.label > 1 indica el índice 1-based donde empiezan los
            # registros de metadatos de clases al final del .rec.
            self.num_images = min(int(header0.label) - 1, len(self.offsets) - 1)
        elif self.num_classes > 0 and len(self.offsets) - 1 > self.num_classes:
            # Con num_classes conocido (property) y metadatos al final, restar.
            self.num_images = len(self.offsets) - 1 - self.num_classes
        else:
            # Fallback: búsqueda binaria sobre 1 .. len(self.offsets) - 1 para
            # encontrar el último registro con imagen real. Los registros de
            # metadatos de clase al final tienen body vacío (exactamente 32 bytes).
            lo, hi = 1, len(self.offsets) - 1
            last_image = 0
            while lo <= hi:
                mid = (lo + hi) // 2
                body_size = self.offsets_with_eof[mid + 1] - self.offsets_with_eof[mid]
                if body_size > 32:
                    last_image = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            self.num_images = last_image

        # Finalmente, si num_classes == 0, deducirlo.
        if self.num_classes == 0:
            self.num_classes = max(0, len(self.offsets) - 1 - self.num_images)

        self._file_handle: BinaryIO | None = None
        self._file_pid: int = -1

    def read_header(self, idx: int) -> IRHeader:
        """Read only the 32-byte RecordIO header without fetching image payload."""
        if idx < 0 or idx >= len(self.offsets):
            raise IndexError(f"Record index {idx} out of range [0, {len(self.offsets) - 1}]")
        f = self._get_file()
        start = self.offsets_with_eof[idx]
        end = min(self.offsets_with_eof[idx + 1], start + 32)
        raw = self._read_raw(f, start, end)
        return parse_ir_header(raw)

    def get_class_ranges(self) -> dict[int, tuple[int, int]]:
        """Read identity queue at the end of the .rec in a single sequential read,
        or fallback to scanning headers.
        Returns {class_id: (start_idx, end_idx)} in 0-based dataset sample indices [start, end).
        """
        class_ranges = {}
        first_meta_idx = self.num_images + 1
        if self.num_classes > 0 and first_meta_idx < len(self.offsets):
            try:
                f = self._get_file()
                start_off = self.offsets_with_eof[first_meta_idx]
                end_off = self.offsets_with_eof[-1]
                meta_blob = self._read_raw(f, start_off, end_off)

                for cls_idx in range(self.num_classes):
                    rec_idx = first_meta_idx + cls_idx
                    if rec_idx >= len(self.offsets):
                        break
                    rel_start = self.offsets_with_eof[rec_idx] - start_off
                    rel_end = self.offsets_with_eof[rec_idx + 1] - start_off
                    header = parse_ir_header(meta_blob[rel_start:rel_end])
                    class_id = int(header.label)
                    start_0based = int(header.id) - 1
                    end_0based = int(header.id2) - 1
                    if start_0based < end_0based:
                        class_ranges[class_id] = (start_0based, end_0based)
            except Exception:
                class_ranges = {}

        if not class_ranges:
            for i in range(1, self.num_images + 1):
                try:
                    header = self.read_header(i)
                    lbl = int(header.label)
                    sample_idx = i - 1
                    if lbl not in class_ranges:
                        class_ranges[lbl] = [sample_idx, sample_idx + 1]
                    else:
                        class_ranges[lbl][1] = sample_idx + 1
                except Exception:
                    continue
            class_ranges = {k: tuple(v) for k, v in class_ranges.items()}

        return class_ranges

    def _get_file(self) -> BinaryIO:
        pid = os.getpid()
        if self._file_handle is None or self._file_pid != pid:
            if self._file_handle is not None:
                try:
                    self._file_handle.close()
                except Exception:
                    pass
            self._file_handle = open(self.rec_path, "rb")
            self._file_pid = pid
        return self._file_handle

    @staticmethod
    def _read_raw(f: BinaryIO, offset: int, next_offset: int) -> bytes:
        f.seek(offset)
        return f.read(next_offset - offset)

    def read_record(self, idx: int) -> Tuple[IRHeader, bytes]:
        if idx < 0 or idx >= len(self.offsets):
            raise IndexError(f"Record index {idx} out of range [0, {len(self.offsets) - 1}]")

        f = self._get_file()
        raw = self._read_raw(f, self.offsets_with_eof[idx], self.offsets_with_eof[idx + 1])
        header = parse_ir_header(raw)

        _, lrecord = struct.unpack("II", raw[:8])
        cflag = (lrecord >> 29) & 7
        if cflag == 0:
            body = raw[32:]
        else:
            pos = 0
            body_parts = bytearray()
            header_skipped = False
            while pos < len(raw):
                _, lrec = struct.unpack("II", raw[pos : pos + 8])
                length = lrec & ((1 << 29) - 1)
                cf = (lrec >> 29) & 7
                chunk_data = raw[pos + 8 : pos + 8 + length]
                if not header_skipped:
                    body_parts.extend(chunk_data[24:])
                    header_skipped = True
                else:
                    body_parts.extend(chunk_data)
                pad = (4 - (length % 4)) % 4
                pos += 8 + length + pad
                if cf == 0:
                    break
            body = bytes(body_parts)

        return header, body

    def close(self):
        if self._file_handle is not None:
            try:
                self._file_handle.close()
            except Exception:
                pass
            self._file_handle = None

    def __del__(self):
        self.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file_handle"] = None
        state["_file_pid"] = -1
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)


class IndexedRecordWriter:
    """Writer for creating RecordIO .rec and .idx files."""

    def __init__(self, rec_path: str, idx_path: str):
        self.rec_path = rec_path
        self.idx_path = idx_path
        self.f_rec = open(rec_path, "wb")
        self.f_idx = open(idx_path, "w")
        self.current_offset = 0
        self.record_count = 0

    def write_record(self, packed_record: bytes) -> int:
        offset = self.current_offset
        self.f_rec.write(packed_record)
        self.f_idx.write(f"{self.record_count}\t{offset}\n")
        self.current_offset += len(packed_record)
        self.record_count += 1
        return offset

    def close(self):
        if self.f_rec:
            self.f_rec.close()
        if self.f_idx:
            self.f_idx.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()