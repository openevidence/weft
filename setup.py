"""Build WEFT's native C++20/OpenMP platform-tagged extension module (`weft._weft_core`)."""
from __future__ import annotations
import pathlib
import re
import sys
from setuptools import Extension, setup

_init_txt = (pathlib.Path(__file__).parent / "src" / "weft" / "__init__.py").read_text(encoding="utf-8")
_m = re.search(r'__version__\s*=\s*"([^"]+)"', _init_txt)
_ver = _m.group(1) if _m else "0.0.0"

extra_compile_args = ["-O3", "-std=c++20", "-ffp-contract=off", "-DWEFT_PYTHON_EXTENSION", f'-DWEFT_VERSION_STR="{_ver}"']
extra_link_args = []
if sys.platform != "darwin":
    extra_compile_args.append("-fopenmp")
    extra_link_args.append("-fopenmp")

ext_modules = [
    Extension(
        name="weft._weft_core",
        sources=["src/weft/csrc/weft_core.cpp"],
        depends=[
            "src/weft/csrc/weft_denovo_lr.hpp",
            "src/weft/csrc/weft_lr_aligner.hpp",
            "src/weft/csrc/weft_lr_consensus.hpp",
            "src/weft/csrc/weft_lr_layout.hpp",
            "src/weft/csrc/weft_lr_sync.hpp",
            "src/weft/csrc/weft_denovo_pe.hpp",
            "src/weft/csrc/weft_pe_base.hpp",
            "src/weft/csrc/weft_pe_span.hpp",
            "src/weft/csrc/weft_pe_graph.hpp",
            "src/weft/csrc/weft_pe_processing.hpp",
            "src/weft/csrc/weft_pe_ends.hpp",
            "src/weft/csrc/weft_pe_flow.hpp",
            "src/weft/csrc/weft_pe_overlap.hpp",
            "src/weft/csrc/weft_pe_paths.hpp",
            "src/weft/csrc/ref_guided/base.hpp",
            "src/weft/csrc/ref_guided/genome.hpp",
            "src/weft/csrc/ref_guided/guide.hpp",
            "src/weft/csrc/ref_guided/mend.hpp",
            "src/weft/csrc/ref_guided/bam.hpp",
            "src/weft/csrc/ref_guided/molecules.hpp",
            "src/weft/csrc/ref_guided/reads.hpp",
            "src/weft/csrc/ref_guided/sample.hpp",
            "src/weft/csrc/ref_guided/umis.hpp",
            "src/weft/csrc/ref_guided/regress.hpp",
            "src/weft/csrc/ref_guided/shares.hpp",
            "src/weft/csrc/ref_guided/beside.hpp",
            "src/weft/csrc/ref_guided/likeness.hpp",
            "src/weft/csrc/ref_guided/clues.hpp",
            "src/weft/csrc/ref_guided/tails.hpp",
            "src/weft/csrc/ref_guided/slips.hpp",
            "src/weft/csrc/ref_guided/sweep.hpp",
            "src/weft/csrc/ref_guided/plain.hpp",
            "src/weft/csrc/ref_guided/sides.hpp",
            "src/weft/csrc/ref_guided/exons.hpp",
            "src/weft/csrc/ref_guided/borders.hpp",
            "src/weft/csrc/ref_guided/ends.hpp",
            "src/weft/csrc/ref_guided/genes.hpp",
            "src/weft/csrc/ref_guided/unfinished.hpp",
            "src/weft/csrc/ref_guided/paths.hpp",
            "src/weft/csrc/ref_guided/learn.hpp",
            "src/weft/csrc/ref_guided/teacher.hpp",
            "src/weft/csrc/ref_guided/taught.hpp",
            "src/weft/csrc/ref_guided/lone.hpp",
            "src/weft/csrc/ref_guided/partly.hpp",
            "src/weft/csrc/ref_guided/amounts.hpp",
            "src/weft/csrc/ref_guided/frames.hpp",
            "src/weft/csrc/ref_guided/lines.hpp",
            "src/weft/csrc/ref_guided/cells.hpp",
            "src/weft/csrc/ref_guided/engine.hpp",
        ],
        libraries=["z", "dl"] if sys.platform.startswith("linux") else ["z"],
        language="c++",
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    )
]

setup(ext_modules=ext_modules)
