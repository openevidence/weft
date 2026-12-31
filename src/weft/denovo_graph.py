"""De novo isoform transcriptome assembly wrapper backed by WEFT's C++20/OpenMP core."""
from __future__ import annotations
import ctypes
from dataclasses import dataclass
import os
from typing import Optional, Sequence, Union

from .core import _load_c_lib


@dataclass
class DeNovoResult:
    out_fasta: str
    k_used: int
    eps_hat: float
    n_unitigs: int
    n_loci: int
    n_transcripts: int


def assemble_denovo(
    r1_paths: Union[str, Sequence[str]],
    out_fasta: str,
    r2_paths: Optional[Union[str, Sequence[str]]] = None,
    threads: int = 0,
    stranded: str = "unstranded",
) -> DeNovoResult:
    """Assemble isoforms de novo from raw FASTQ/FASTA (optionally gzipped)."""
    lib = _load_c_lib()
    if lib is None:
        raise RuntimeError(
            "WEFT native C++20 core (`_weft_core`) is not compiled. "
            "Reinstall weft-asm from source with a C++20 compiler and zlib."
        )

    r1_list = [r1_paths] if isinstance(r1_paths, str) else list(r1_paths)
    r2_list = [] if r2_paths is None else ([r2_paths] if isinstance(r2_paths, str) else list(r2_paths))

    if not r1_list:
        raise ValueError("At least one R1/input FASTQ or FASTA path is required.")
    for p in r1_list:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Input read file not found: {p}")
    for p in r2_list:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Input R2 read file not found: {p}")
    if r2_list and len(r2_list) != len(r1_list):
        raise ValueError(f"Mismatched number of R1 ({len(r1_list)}) and R2 ({len(r2_list)}) files.")

    s_map = {"unstranded": 0, "forward": 1, "reverse": 2, "auto": 0}
    if stranded not in s_map:
        raise ValueError(f"stranded must be one of {list(s_map)}, got {stranded!r}")
    s_code = s_map[stranded]

    if out_fasta != "-":
        if os.path.isdir(out_fasta):
            raise IsADirectoryError(f"Output FASTA path is an existing directory: {out_fasta}")
        parent = os.path.dirname(os.path.abspath(out_fasta))
        if not os.path.exists(parent):
            raise FileNotFoundError(f"Output directory for FASTA does not exist: {parent}")
        if not os.path.isdir(parent):
            raise NotADirectoryError(f"Output parent for FASTA is not a directory: {parent}")
        if not os.access(parent, os.W_OK | os.X_OK):
            raise PermissionError(f"Output directory for FASTA is not writable: {parent}")
    r1_enc = [p.encode("utf-8") for p in r1_list]
    r2_enc = [p.encode("utf-8") for p in r2_list]
    r1_arr = (ctypes.c_char_p * len(r1_enc))(*r1_enc)
    r2_arr = (ctypes.c_char_p * max(len(r2_enc), 1))(*r2_enc) if r2_enc else ctypes.POINTER(ctypes.c_char_p)()
    out_arg = out_fasta.encode("utf-8")

    out_k = ctypes.c_int(0)
    out_eps = ctypes.c_double(0.0)
    out_u = ctypes.c_int(0)
    out_l = ctypes.c_int(0)
    out_t = ctypes.c_int(0)

    rc = lib.weft_denovo_assemble_c(
        int(len(r1_enc)), r1_arr,
        int(len(r2_enc)), r2_arr,
        out_arg, int(threads), int(s_code),
        ctypes.byref(out_k), ctypes.byref(out_eps),
        ctypes.byref(out_u), ctypes.byref(out_l), ctypes.byref(out_t),
    )
    if rc == -2:
        raise FileNotFoundError("Failed to open one or more input FASTQ/FASTA files.")
    if rc == -3:
        raise ValueError("Paired-end R1 and R2 files contain different numbers of reads.")
    if rc == -4:
        raise ValueError("Malformed or truncated FASTQ/FASTA input (or corrupted gzip stream).")
    if rc == -6:
        raise OSError("Disk full or write error during assembly (check TMPDIR and output disk space).")
    if rc != 0:
        raise RuntimeError(f"weft_denovo_assemble_c failed with status {rc}")

    return DeNovoResult(
        out_fasta=out_fasta,
        k_used=int(out_k.value),
        eps_hat=float(out_eps.value),
        n_unitigs=int(out_u.value),
        n_loci=int(out_l.value),
        n_transcripts=int(out_t.value),
    )
