"""A repeated word at both ends of a linear molecule does not imply circularity."""
import random

import pytest
import weft


def _reverse(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


@pytest.mark.parametrize("pitch", [8, 16])
def test_observed_insert_order_beats_shared_ends(tmp_path, pitch):
    rng = random.Random(4401)
    templates, pairs = [], []
    for _ in range(24):
        end = "".join(rng.choices("ACGT", k=16))
        seq = end + "".join(rng.choices("ACGT", k=868)) + end
        templates.append(seq)
        # Tiled cropped inserts, with longer fragments bridging the center.
        for start in [*range(0, 380, pitch), *range(442, 830, pitch)]:
            frag = seq[start:start + rng.randint(70, 125)]
            pairs.append((frag[10:90], _reverse(frag[:80])))
        for start in range(320, 356, 2):
            pairs.append((seq[start:start + 100], _reverse(seq[start + 150:start + 250])))

    files = [tmp_path / "left.fq", tmp_path / "right.fq"]
    for side, path in enumerate(files):
        with path.open("w") as fh:
            for i, pair in enumerate(pairs):
                read = pair[side]
                fh.write(f"@{i}\n{read}\n+\n{'I' * len(read)}\n")
    out = tmp_path / "transcripts.fa"
    weft.assemble_denovo(str(files[0]), str(out), r2_paths=str(files[1]), threads=4, stranded="unstranded")
    contigs = ["".join(s.splitlines()[1:]) for s in out.read_text().split(">")[1:]]
    observed = [*contigs, *map(_reverse, contigs)]
    assert len(contigs) == len(templates)
    for seq in templates:
        assert any(seq[65:-65] in s for s in observed)
        assert not any(seq[-50:] + seq[16:50] in s for s in observed)
