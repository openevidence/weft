"""Physical supply of unprocessed RNA suppresses asymmetric low-rate retained introns without suppressing neutral alternatives or breaking continuous two-ORF RNAs."""
import itertools
import random

import weft


def _rc(s: str) -> str:
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def _write_fq(path, reads):
    with path.open("w", encoding="utf-8") as fh:
        for i, r in enumerate(reads):
            fh.write(f"@{i}\n{r}\n+\n{'I' * len(r)}\n")


def _build_fixture(case: str, seed: int = 17301):
    rng = random.Random(seed)
    triplets = ["".join(t) for t in itertools.product("ACGT", repeat=3)
                if "".join(t) not in {"TAG", "TGA", "TAA", "ATG"}]

    def _text(n: int) -> str:
        return "".join(rng.choices("ACGT", k=n))

    def _orf(n: int) -> str:
        return "ATG" + "".join(rng.choices(triplets, k=n)) + "TAA"

    pairs = []

    def _tile(seq: str, pitch: int) -> None:
        positions = sorted(set(list(range(0, len(seq) - 220 + 1, pitch)) + [len(seq) - 220]))
        for pos in positions:
            frag = seq[pos : pos + 220]
            pairs.append((frag[:150], _rc(frag[-150:])))

    junctions = []
    for _ in range(36):
        x, y = _orf(200), _orf(200)
        gap = ("GT" + _text(97) + "AG") if case == "retain" else _text(101)
        mature = x + y
        longer = x + gap + y
        _tile(mature, 5)
        _tile(longer, 18)
        junctions.append((mature, longer))

    continuous_controls = []
    for _ in range(12):
        u = _orf(260) + _text(160) + _orf(260)
        _tile(u, 4)
        continuous_controls.append(u)

    rng.shuffle(pairs)
    return pairs, junctions, continuous_controls


def _assemble(tmp_path, tag, pairs):
    r1_p, r2_p, out_fa = tmp_path / f"{tag}_1.fq", tmp_path / f"{tag}_2.fq", tmp_path / f"{tag}.fa"
    _write_fq(r1_p, [p[0] for p in pairs])
    _write_fq(r2_p, [p[1] for p in pairs])
    weft.assemble_denovo(str(r1_p), str(out_fa), r2_paths=str(r2_p), threads=4, stranded="unstranded")
    return out_fa


def _joint(fa_path) -> str:
    contigs = ["".join(r.splitlines()[1:]) for r in fa_path.read_text(encoding="utf-8").split(">")[1:]]
    return "|".join([*contigs, *(_rc(c) for c in contigs)])


def test_precursor_supply_suppresses_gt_ag_retentions_and_keeps_continuous(tmp_path):
    pairs, junctions, continuous = _build_fixture("retain", seed=17301)
    joint = _joint(_assemble(tmp_path, "retain", pairs))

    mature_ok = sum(1 for m, _ in junctions if m[75:-75] in joint)
    retained_emitted = sum(1 for _, r in junctions if r[75:-75] in joint)
    cont_ok = sum(1 for u in continuous if u[75:-75] in joint)

    assert mature_ok == len(junctions), f"Expected all {len(junctions)} mature spliced forms, got {mature_ok}"
    # v0.16.1 emits all 36/36 retained-intron branches; v0.17.0 suppresses them via processing::assign_branches().
    assert retained_emitted == 0, f"Expected 0 GT-AG retained-intron branches, got {retained_emitted}/{len(junctions)}"
    assert cont_ok == len(continuous), f"Expected all {len(continuous)} continuous two-ORF controls intact, got {cont_ok}"


def test_neutral_boundary_alternatives_are_preserved(tmp_path):
    pairs, junctions, _ = _build_fixture("neutral", seed=17302)
    joint = _joint(_assemble(tmp_path, "neutral", pairs))

    mature_ok = sum(1 for m, _ in junctions if m[75:-75] in joint)
    alt_ok = sum(1 for _, r in junctions if r[75:-75] in joint)
    assert mature_ok == len(junctions)
    assert alt_ok == len(junctions), f"Neutral alternatives must not be suppressed: {alt_ok}/{len(junctions)}"


def test_pe_physical_supply_exact_read_order_mateswap_and_rc_symmetry(tmp_path):
    pairs, _, _ = _build_fixture("retain", seed=17303)
    rng = random.Random(99)

    base = _assemble(tmp_path, "base", pairs).read_bytes()
    shuf = list(pairs); rng.shuffle(shuf)
    assert _assemble(tmp_path, "shuf", shuf).read_bytes() == base
    swapped = [(b, a) if (i % 2) else (a, b) for i, (a, b) in enumerate(shuf)]
    assert _assemble(tmp_path, "swap", swapped).read_bytes() == base
    rc_pairs = [(_rc(a), _rc(b)) for a, b in pairs]
    assert _assemble(tmp_path, "rc", rc_pairs).read_bytes() == base


def test_high_depth_symmetric_readthrough_terminus_resolve_no_ulp_crash_and_rc_exact(tmp_path):
    """End-to-end regression test for Terminus::resolve() floating-point absorption at ~510x equal depth.

    Reproduces RuntimeError ("status -5" / "two posterior medians exclude a required visit") on
    unpatched v0.17.0 R1 (0ad804bd) and verifies clean assembly plus exact RC symmetry on R2.
    """
    rng = random.Random(17309)
    triplets = ["".join(t) for t in itertools.product("ACGT", repeat=3)
                if "".join(t) not in {"TAG", "TGA", "TAA", "ATG"}]
    weights = [30 if (t[0] in "GA" and t[1] in "AT" and t[2] in "GC") else 1 for t in triplets]

    def _text(n: int) -> str:
        return "".join(rng.choices("ACGT", k=n))

    def _orf(n: int) -> str:
        return "ATG" + "".join(rng.choices(triplets, weights=weights, k=n)) + "TAA"

    pairs = []

    def _tile_var(seq: str, pitch: int) -> None:
        for fl in (130, 150, 160, 170):
            positions = sorted(set(list(range(0, len(seq) - fl + 1, pitch)) + [len(seq) - fl]))
            for pos in positions:
                frag = seq[pos : pos + fl]
                pairs.append((frag[:110], _rc(frag[-110:])))

    # 36 spliced GT-AG genes establishing library-level precursor supply.
    for _ in range(36):
        x, y = _orf(200), _orf(200)
        _tile_var(x + y, 12)
        _tile_var(x + "GT" + _text(97) + "AG" + y, 48)

    # 20 adjacent ~510x equal-depth 1,266-bp coding genes with 300-bp spacer and symmetric readthrough.
    gene_pairs = []
    for _ in range(20):
        g1, g2, sp = _orf(420), _orf(420), _text(300)
        _tile_var(g1, 1)
        _tile_var(g2, 1)
        full = g1 + sp + g2
        mid = len(g1) + len(sp) // 2
        for _rep in range(2):
            for off in range(5, 210, 10):
                for p0 in (mid - 80 - off, mid - 80 + off):
                    if 0 <= p0 and p0 + 160 <= len(full):
                        frag = full[p0 : p0 + 160]
                        pairs.append((frag[:110], _rc(frag[-110:])))
        gene_pairs.append((g1, g2))

    rng.shuffle(pairs)
    out_fwd = _assemble(tmp_path, "highdepth_fwd", pairs)
    joint = _joint(out_fwd)
    recovered = sum(1 for g1, g2 in gene_pairs if g1[100:-100] in joint and g2[100:-100] in joint)
    assert recovered == len(gene_pairs), f"Expected all {len(gene_pairs)} high-depth gene pairs recovered, got {recovered}"

    # Verify exact 0-byte reverse-complement symmetry on the resolved high-depth locus set.
    rc_pairs = [(_rc(a), _rc(b)) for a, b in pairs]
    out_rc = _assemble(tmp_path, "highdepth_rc", rc_pairs)
    assert out_rc.read_bytes() == out_fwd.read_bytes()
