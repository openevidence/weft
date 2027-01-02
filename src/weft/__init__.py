"""WEFT: Unified Zero-Tuning De Novo & Reference-Guided Isoform Transcriptome Assembler."""
from .core import MEU, SegmentDAG, LocusSolution, solve_locus, solve_locus_cpp, solve_locus_python, has_native_backend
from .ref_graph import assemble_reference, AssembledTranscript
from .merge import merge_transcripts
from .denovo_graph import assemble_denovo, DeNovoResult
from .umi import umi_consensus_union, deduplicate_bulk_jackpots
from .annotate import annotate_with_parallax, ProteinAnnotation
from .pbx import (
    PbxError,
    PbxReader,
    PbxDataset,
    is_pbx_source,
    read_pbx,
    load_pbx_counts,
    load_cell_matrix,
    pbx_to_cell_matrix_tsv,
    pseudobulk_from_pbx,
)

__version__ = "0.20.0"
__all__ = [
    "MEU", "SegmentDAG", "LocusSolution",
    "solve_locus", "solve_locus_cpp", "solve_locus_python", "has_native_backend",
    "assemble_reference", "AssembledTranscript", "merge_transcripts",
    "assemble_denovo", "DeNovoResult",
    "umi_consensus_union", "deduplicate_bulk_jackpots",
    "annotate_with_parallax", "ProteinAnnotation",
    "PbxError", "PbxReader", "PbxDataset", "is_pbx_source",
    "read_pbx", "load_pbx_counts", "load_cell_matrix",
    "pbx_to_cell_matrix_tsv", "pseudobulk_from_pbx",
    "__version__",
]
