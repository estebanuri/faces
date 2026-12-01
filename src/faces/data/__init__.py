"""faces_data package for MS1M-ArcFace dataset reading, manipulation, and validation benchmarks."""

from .recordio import IRHeader, IndexedRecordReader, IndexedRecordWriter, pack_ir_record, parse_ir_header
from .dataset import FaceRecordDataset, FaceVerificationBinDataset
from .subset import extract_subset

__all__ = [
    "IRHeader",
    "IndexedRecordReader",
    "IndexedRecordWriter",
    "pack_ir_record",
    "parse_ir_header",
    "FaceRecordDataset",
    "FaceVerificationBinDataset",
    "extract_subset",
]

