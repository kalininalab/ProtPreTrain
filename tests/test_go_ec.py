"""The GO/EC build's PDB parsing and the F1max metric these tasks are scored with."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_go_ec import parse_chain, read_annotations  # noqa: E402
from paper_probe import f1max  # noqa: E402


def atom(serial: int, name: str, residue: str, chain: str, number: int, xyz: tuple) -> str:
    """One ATOM line, written the way the PDB format does: fixed columns, 3 decimals, 8 per coordinate."""
    return (
        f"ATOM  {serial:5d}  {name:<3s}{residue:>4s}{chain:>2s}{number:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 50.00           {name[0]}  "
    )


def test_a_residue_whose_coordinates_differ_in_width_stays_one_residue():
    """The text before the coordinates is the residue key; a minus sign shifts it, which once split one residue in two."""
    lines = [
        atom(1, "N", "SER", "A", 4, (-1.0, 2.0, 3.0)),
        atom(2, "CA", "SER", "A", 4, (100.0, 2.0, 3.0)),
        atom(3, "C", "SER", "A", 4, (-99.5, 2.0, 3.0)),
    ]
    sequence, ca, backbone, cb, cas = parse_chain("\n".join(lines))
    assert sequence == "S"
    assert cas == 1
    assert ca.shape == (1, 3) and backbone.shape == (1, 3, 3)
    assert ca[0][0] == 100.0
    assert np.isnan(cb).all()  # no CB line, so Foldseek is told this residue has none


def test_a_two_character_chain_id_does_not_shift_the_coordinates():
    """5XTH-AH and friends have two-character chain ids, which move every fixed column after the residue name."""
    standard = "\n".join(atom(i, n, "GLY", "A", 7, (1.5, 2.5, 3.5)) for i, n in enumerate(("N", "CA", "C"), 1))
    shifted = standard.replace(" A   7", " AH  7")
    assert parse_chain(shifted)[0] == parse_chain(standard)[0] == "G"
    assert np.allclose(parse_chain(shifted)[1], parse_chain(standard)[1])


def test_a_residue_missing_a_backbone_atom_is_dropped_but_counted():
    """Experimental structures lack atoms; the CA count is kept so the build can check how many residues survived."""
    lines = [atom(1, "N", "ALA", "A", 1, (0.0, 0.0, 0.0)), atom(2, "CA", "ALA", "A", 1, (1.0, 0.0, 0.0))]
    sequence, _, _, _, cas = parse_chain("\n".join(lines))
    assert sequence == "" and cas == 1


def test_read_annotations_skips_the_go_name_blocks():
    """The GO file lists human-readable names after each term block; only the term blocks have a label column."""
    text = "\n".join(
        [
            "### GO-terms (molecular_function)",
            "GO:1\tGO:2\t",
            "### GO-names (molecular_function)",
            "binding\tcatalysis\t",
            "### PDB-chain\tGO-terms (molecular_function)",
            "1ABC-A\tGO:2",
        ]
    )
    classes, labels = read_annotations(text)
    assert classes == {"mf": ["GO:1", "GO:2"]}
    assert labels["mf"]["1ABC-A"] == ["GO:2"]


def test_f1max_is_one_for_perfect_scores_and_matches_the_predict_everything_floor():
    """F1max over thresholds: 1.0 when the scores are the labels, and never below predicting every term."""
    y = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    assert f1max(y, y.copy()) == 1.0
    precision = float(np.mean(y.sum(1) / y.shape[1]))
    floor = 2 * precision / (precision + 1)
    assert abs(f1max(y, np.full_like(y, 0.5)) - floor) < 1e-9
    assert f1max(y, 1 - y) >= floor - 1e-9


def test_parallel_and_serial_per_label_fits_agree():
    """Fitting labels across cores must change only the wall clock, not the scores."""
    import os

    import numpy as np

    from scripts.paper_probe import PerLabelLogistic, f1max

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 12))
    y = np.stack([(x @ rng.normal(size=12) > 0).astype(int) for _ in range(6)], axis=1)
    y[:, 0] = 1  # a label with one class in train stays a constant, in both paths

    scores = {}
    for jobs in ("1", "-1"):
        os.environ["PROBE_JOBS"] = jobs
        try:
            scores[jobs] = f1max(y, PerLabelLogistic().fit(x, y).predict_proba(x))
        finally:
            del os.environ["PROBE_JOBS"]
    assert abs(scores["1"] - scores["-1"]) < 1e-3, scores
