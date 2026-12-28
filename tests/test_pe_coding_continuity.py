"""Reading-frame changes are not molecular boundaries."""
import itertools
import random

import weft


def _reverse(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def test_uninterrupted_molecules_with_two_coding_regions(tmp_path):
    rng = random.Random(2026)
    # Random strings, no annotated templates. Two long signals in a single
    # fragmented molecule, with no interruption in physical coverage.
    alphabet = ["".join(t) for t in itertools.product("ACGT", repeat=3)]
    words = [w for w in alphabet if w not in {"ATG", "TAA", "TAG", "TGA"}]
    fragments, expected = [], []
    for _ in range(24):
        left = "".join(rng.choices(words, k=500))
        right = "".join(rng.choices(words, k=500))
        seq = left + "TAA" + "".join(rng.choices("ACGT", k=96)) + "TAG" + right
        expected.append(seq)
        for i in range(0, len(seq) - 220 + 1, 4):
            fragment = seq[i:i + 220]
            fragments.append((fragment[:150], _reverse(fragment[-150:])))
    paths = [tmp_path / "left.fq", tmp_path / "right.fq"]
    for side, path in enumerate(paths):
        with path.open("w") as f:
            for i, pair in enumerate(fragments):
                read = pair[side]
                f.write(f"@{i}\n{read}\n+\n{'I' * len(read)}\n")
    result = tmp_path / "out.fa"
    weft.assemble_denovo(str(paths[0]), str(result), r2_paths=str(paths[1]),
                         threads=4, stranded="unstranded")
    products = ["".join(r.splitlines()[1:]) for r in result.read_text().split(">")[1:]]
    observed = [*products, *map(_reverse, products)]
    for seq in expected:
        assert any(seq[100:-100] in s for s in observed)
