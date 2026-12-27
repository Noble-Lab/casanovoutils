"""Tests for casanovoutils.select_psms."""

import csv
import os
import pathlib
import random
from collections import Counter
from typing import NamedTuple

import pytest

from casanovoutils.select_psms import (
    PSM,
    Run,
    convert_ptms,
    read_manifest,
    read_ptm_map,
    runs_from_files,
    sample_psms,
    select_psms,
)


def _block(seq="PEPTIDEK", charge="2+", scan=1):
    lines = ["BEGIN IONS", f"TITLE=scan={scan}", f"SCANS={scan}", "PEPMASS=500.25"]
    if charge is not None:
        lines.append(f"CHARGE={charge}")
    if seq is not None:
        lines.append(f"SEQ={seq}")
    return "\n".join(lines + ["100.12345 7.10", "200.0 3", "END IONS"]) + "\n"


class Input(NamedTuple):
    """Test input: the manifest and the MGF files it lists."""

    manifest: pathlib.Path
    files: list[pathlib.Path]

    @property
    def parent(self) -> pathlib.Path:
        return self.manifest.parent


@pytest.fixture
def make_input(tmp_path):
    """Write MGF files and a manifest from {(experiment, run): [block, ...]}."""

    def _make(files):
        rows = ["file\texperiment\trun"]
        paths = []
        for experiment, run in files:
            path = tmp_path / f"{experiment}_{run}.mgf"
            path.write_text("".join(files[experiment, run]))
            rows.append(f"{path.name}\t{experiment}\t{run}")
            paths.append(path)
        manifest = tmp_path / "manifest.tsv"
        manifest.write_text("\n".join(rows) + "\n")
        return Input(manifest, paths)

    return _make


def _run(data, use_manifest=True, **kwargs):
    """Run select_psms with or without the manifest, and read back its output."""
    out = data.parent / "out.mgf"
    table = data.parent / "out.tsv"
    if use_manifest:
        select_psms(outfile=out, manifest=data.manifest, selected_tsv=table, **kwargs)
    else:
        select_psms(*data.files, outfile=out, selected_tsv=table, **kwargs)
    with open(table) as f:
        return out.read_text(), list(csv.DictReader(f, delimiter="\t"))


# ---------------------------------------------------------------------------
# sample_psms
# ---------------------------------------------------------------------------


def _sample(layout, max_psms, seed=0):
    """Sample from [(experiment, number of PSMs), ...], one entry per run."""
    runs = [Run(None, exp, f"r{i}") for i, (exp, _) in enumerate(layout)]
    psms = [PSM(i, j) for i, (_, n) in enumerate(layout) for j in range(n)]
    result = sample_psms(psms, runs, max_psms, random.Random(seed))
    assert len(set(result)) == len(result) == min(max_psms, len(psms))
    return result, [runs[p.run].experiment for p in result]


@pytest.mark.parametrize("seed", range(20))
def test_prefers_different_experiments(seed):
    _, experiments = _sample([("A", 50), ("A", 50), ("B", 1), ("C", 1)], 3, seed)
    assert sorted(experiments) == ["A", "B", "C"]


@pytest.mark.parametrize("seed", range(20))
def test_then_prefers_different_runs(seed):
    result, experiments = _sample([("A", 50), ("A", 1), ("B", 50)], 3, seed)
    assert sorted(experiments) == ["A", "A", "B"]
    assert {p.run for p in result} == {0, 1, 2}


@pytest.mark.parametrize("seed", range(20))
def test_then_takes_different_spectra(seed):
    result, _ = _sample([("A", 50), ("B", 1)], 3, seed)
    assert Counter(p.run for p in result) == {0: 2, 1: 1}


@pytest.mark.parametrize("seed", range(20))
def test_extra_psms_are_spread_over_experiments(seed):
    _, experiments = _sample([("A", 1)] * 5 + [("B", 1)] * 2, 4, seed)
    assert Counter(experiments) == {"A": 2, "B": 2}


@pytest.mark.parametrize("seed", range(20))
def test_one_unnamed_experiment_still_spreads_over_runs(seed):
    """Without a manifest every run shares the empty experiment."""
    result, _ = _sample([("", 50), ("", 50), ("", 1)], 3, seed)
    assert {p.run for p in result} == {0, 1, 2}


@pytest.mark.parametrize("seed", range(20))
def test_unused_runs_beat_balancing_the_experiments(seed):
    """Three runs of A and one of B, cap 4: 3 and 1, using four runs, not three."""
    result, experiments = _sample([("A", 4)] * 3 + [("B", 4)], 4, seed)
    assert Counter(experiments) == {"A": 3, "B": 1}
    assert len({p.run for p in result}) == 4


@pytest.mark.parametrize("seed", range(20))
def test_run_priority_never_costs_an_experiment(seed):
    """B's only run holds one PSM; it is still used before A takes a second."""
    _, experiments = _sample([("A", 10), ("A", 10), ("B", 1)], 2, seed)
    assert sorted(experiments) == ["A", "B"]


def test_experiments_are_equally_likely():
    counts = Counter(
        _sample([("A", 9)] * 9 + [("B", 1)], 1, seed)[1][0] for seed in range(2000)
    )
    assert 900 < counts["A"] < 1100


def test_keeps_every_psm_when_there_are_few():
    result, _ = _sample([("A", 2), ("B", 1)], 5)
    assert sorted(result) == [PSM(0, 0), PSM(0, 1), PSM(1, 0)]


# ---------------------------------------------------------------------------
# select_psms
# ---------------------------------------------------------------------------


def test_caps_each_precursor_and_reports_available(make_input):
    data = make_input(
        {
            ("A", "r1"): [_block(scan=i) for i in range(1, 6)]
            + [_block(charge="3+", scan=9)],
            ("B", "r1"): [_block(scan=7), _block(seq="PEPTIDEKK", scan=8)],
        }
    )
    _, rows = _run(data)
    counts = Counter((r["sequence"], r["charge"]) for r in rows)
    assert counts == {("PEPTIDEK", "2"): 3, ("PEPTIDEK", "3"): 1, ("PEPTIDEKK", "2"): 1}
    available = {(r["sequence"], r["charge"]): r["n_available"] for r in rows}
    assert available == {
        ("PEPTIDEK", "2"): "6",
        ("PEPTIDEK", "3"): "1",
        ("PEPTIDEKK", "2"): "1",
    }
    assert {r["experiment"] for r in rows if r["n_available"] == "6"} == {"A", "B"}


def test_spectra_are_copied_unchanged_in_input_order(make_input):
    blocks = [_block(seq=s, scan=i) for i, s in enumerate(["CK", "AK", "BK"], 1)]
    data = make_input({("A", "r1"): blocks[:2], ("A", "r2"): blocks[2:]})
    text, rows = _run(data)
    assert text == "".join(blocks)
    assert [r["index"] for r in rows] == ["0", "1", "2"]
    assert [(r["run"], r["scan"]) for r in rows] == [
        ("r1", "1"),
        ("r1", "2"),
        ("r2", "3"),
    ]


def test_modified_forms(make_input):
    seqs = ["PEPM[Oxidation]K", "PEPMK", "[Acetyl]-PEPMK"]
    data = make_input({("A", "r1"): [_block(seq=s) for s in seqs]})
    assert len(_run(data, max_psms=1)[1]) == 3
    assert len(_run(data, max_psms=1, ignore_mods=True)[1]) == 1


def test_charge_notations_are_equivalent(make_input):
    data = make_input({("A", "r1"): [_block(charge=c) for c in ("2+", "2", "+2")]})
    assert len(_run(data, max_psms=1)[1]) == 1


def test_skips_unusable_spectra(make_input, tmp_path):
    bad = [
        _block(seq=None),
        _block(seq=""),
        _block(charge=None),
        _block(charge="2+ and 3+"),
        _block(charge="0"),
    ]
    text, rows = _run(make_input({("A", "r1"): bad + [_block(scan=6)]}))
    assert [r["scan"] for r in rows] == ["6"]
    assert text == _block(scan=6)
    assert "Skipped 5 spectra" in (tmp_path / "out.log").read_text()


def test_seed_makes_selection_reproducible(make_input):
    data = make_input({("A", "r1"): [_block(scan=i) for i in range(200)]})
    first = _run(data, random_seed=1)
    assert first == _run(data, random_seed=1)
    assert first != _run(data, random_seed=2)


@pytest.mark.parametrize("max_psms", [0, -1, 1.5, True, "3"])
def test_rejects_bad_max_psms(make_input, tmp_path, max_psms):
    data = make_input({("A", "r1"): [_block()]})
    with pytest.raises(ValueError, match="max_psms"):
        select_psms(
            outfile=tmp_path / "out.mgf", manifest=data.manifest, max_psms=max_psms
        )


@pytest.mark.parametrize("random_seed", ["abc", 1.5, True])
def test_rejects_bad_random_seed(make_input, tmp_path, random_seed):
    data = make_input({("A", "r1"): [_block()]})
    with pytest.raises(ValueError, match="random_seed"):
        select_psms(
            outfile=tmp_path / "out.mgf",
            manifest=data.manifest,
            random_seed=random_seed,
        )


def test_rejects_a_table_in_a_missing_directory_before_writing(make_input, tmp_path):
    data = make_input({("A", "r1"): [_block()]})
    with pytest.raises(FileNotFoundError, match="no such directory"):
        select_psms(
            outfile=tmp_path / "out.mgf",
            manifest=data.manifest,
            selected_tsv=tmp_path / "missing" / "out.tsv",
        )
    assert not (tmp_path / "out.mgf").exists()


def test_names_an_output_used_twice(make_input, tmp_path):
    """An output ending in .log is also its own log."""
    data = make_input({("A", "r1"): [_block()]})
    with pytest.raises(ValueError, match=r"the same file is used twice \(.*out.log\)"):
        select_psms(outfile=tmp_path / "out.log", manifest=data.manifest)


@pytest.mark.parametrize("outfile, table", [("out.mgf", "OUT.mgf"), ("out.LOG", None)])
def test_rejects_new_outputs_differing_only_in_case(
    make_input, tmp_path, outfile, table
):
    """On a case-insensitive filesystem these would be one file."""
    data = make_input({("A", "r1"): [_block()]})
    with pytest.raises(ValueError, match="same file"):
        select_psms(
            outfile=tmp_path / outfile,
            manifest=data.manifest,
            selected_tsv=tmp_path / table if table else None,
        )
    assert not (tmp_path / outfile).exists()


def test_never_overwrites_a_hard_linked_input(make_input, tmp_path):
    """Two names for one file resolve differently, so compare file identity."""
    data = make_input({("A", "r1"): [_block()]})
    mgf = tmp_path / "A_r1.mgf"
    link = tmp_path / "link.mgf"
    os.link(mgf, link)
    with pytest.raises(ValueError, match="same file"):
        select_psms(outfile=link, manifest=data.manifest)
    assert mgf.read_text() == _block()
    with pytest.raises(ValueError, match="same file"):
        select_psms(
            outfile=tmp_path / "out.mgf",
            manifest=data.manifest,
            selected_tsv=link,
        )
    assert mgf.read_text() == _block()


def test_rejects_an_output_that_is_its_own_log(make_input, tmp_path):
    """The log takes the output's name with a .log suffix, so a symlink collides."""
    data = make_input({("A", "r1"): [_block()]})
    log = tmp_path / "taken.log"
    log.write_text("keep me\n")
    (tmp_path / "taken.mgf").symlink_to(log)
    with pytest.raises(ValueError, match="same file"):
        select_psms(outfile=tmp_path / "taken.mgf", manifest=data.manifest)
    assert log.read_text() == "keep me\n"


def test_rejects_a_log_that_is_an_input(tmp_path):
    """An input named like the log the output implies must not be written over."""
    spectra = tmp_path / "out.log"
    spectra.write_text(_block())
    with pytest.raises(ValueError, match="same file"):
        select_psms(spectra, outfile=tmp_path / "out.mgf")
    assert spectra.read_text() == _block()


def test_never_overwrites_an_input(make_input, tmp_path):
    data = make_input({("A", "r1"): [_block()]})
    mgf = tmp_path / "A_r1.mgf"
    with pytest.raises(ValueError, match="same file"):
        select_psms(outfile=mgf, manifest=data.manifest)
    with pytest.raises(ValueError, match="same file"):
        select_psms(
            outfile=tmp_path / "out.mgf",
            manifest=data.manifest,
            selected_tsv=data.manifest,
        )
    assert mgf.read_text() == _block()


# ---------------------------------------------------------------------------
# select_psms without a manifest
# ---------------------------------------------------------------------------


def test_files_without_a_manifest_are_spread_over_runs(make_input):
    data = make_input(
        {
            ("A", "r1"): [_block(scan=i) for i in range(1, 6)],
            ("A", "r2"): [_block(scan=6)],
        }
    )
    _, rows = _run(data, use_manifest=False)
    assert len(rows) == 3
    assert sorted(Counter(r["run"] for r in rows).values()) == [1, 2]
    assert {r["experiment"] for r in rows} == {""}
    assert {r["run"] for r in rows} == {"A_r1", "A_r2"}


def test_manifest_groups_runs_into_experiments(make_input):
    """Two runs of one experiment and one of another: the lone run is always used."""
    files = {
        ("A", "r1"): [_block(scan=i) for i in range(5)],
        ("A", "r2"): [_block(scan=10 + i) for i in range(5)],
        ("B", "r1"): [_block(scan=20 + i) for i in range(5)],
    }
    data = make_input(files)
    rows = _run(data)[1]
    # One PSM from B's only run, and one from each of A's two runs. The run name
    # "r1" is reused across experiments, which is allowed.
    assert Counter(r["experiment"] for r in rows) == {"A": 2, "B": 1}
    assert Counter((r["experiment"], r["run"]) for r in rows) == {
        ("A", "r1"): 1,
        ("A", "r2"): 1,
        ("B", "r1"): 1,
    }


def test_rejects_files_together_with_a_manifest(make_input, tmp_path):
    data = make_input({("A", "r1"): [_block()]})
    with pytest.raises(ValueError, match="not both"):
        select_psms(*data.files, outfile=tmp_path / "out.mgf", manifest=data.manifest)


def test_rejects_no_input(tmp_path):
    with pytest.raises(ValueError, match="No MGF files given"):
        select_psms(outfile=tmp_path / "out.mgf")


# ---------------------------------------------------------------------------
# runs_from_files
# ---------------------------------------------------------------------------


def test_runs_from_files(tmp_path):
    (tmp_path / "x.y.mgf").write_text("")
    assert runs_from_files([tmp_path / "x.y.mgf"]) == [
        Run(tmp_path / "x.y.mgf", "", "x.y")
    ]


def test_runs_from_files_errors(tmp_path):
    (tmp_path / "x.mgf").write_text("")
    with pytest.raises(FileNotFoundError, match="none.mgf"):
        runs_from_files([tmp_path / "none.mgf"])
    with pytest.raises(ValueError, match="listed twice"):
        runs_from_files([tmp_path / "x.mgf", tmp_path / "x.mgf"])


# ---------------------------------------------------------------------------
# read_manifest
# ---------------------------------------------------------------------------


def test_manifest_defaults_run_to_file_name(tmp_path):
    (tmp_path / "x.y.mgf").write_text("")
    (tmp_path / "m.tsv").write_text("experiment\tfile\nA\tx.y.mgf\n")
    assert read_manifest(tmp_path / "m.tsv") == [Run(tmp_path / "x.y.mgf", "A", "x.y")]


@pytest.mark.parametrize(
    "text, error, match",
    [
        ("file\nx.mgf\n", ValueError, "missing column"),
        ("", ValueError, "missing column"),
        ("file\texperiment\n", ValueError, "no MGF files"),
        ("file\texperiment\nx.mgf\t\n", ValueError, "empty file or experiment"),
        ("file\texperiment\nnone.mgf\tA\n", FileNotFoundError, "none.mgf"),
        ("file\texperiment\nx.mgf\tA\nx.mgf\tB\n", ValueError, "listed twice"),
        (
            "file\texperiment\trun\nx.mgf\tA\tr\ny.mgf\tA\tr\n",
            ValueError,
            "run 'r' is listed twice",
        ),
    ],
)
def test_manifest_errors(tmp_path, text, error, match):
    for name in ("x.mgf", "y.mgf"):
        (tmp_path / name).write_text("")
    (tmp_path / "m.tsv").write_text(text)
    with pytest.raises(error, match=match):
        read_manifest(tmp_path / "m.tsv")


# ---------------------------------------------------------------------------
# ptm_map
# ---------------------------------------------------------------------------

PTM_MAP = (
    "site\tmodification\tbecomes_site\tbecomes_modification\toccurrences\n"
    "K\tEthyl\tK\tDimethyl\t211\n"
    "N-term\tEthyl\tN-term\tDimethyl\t221\n"
    "C-term\tMethyl\t\tAmidated\t5\n"
    "N\tDeamidated\tD\t\t365062\n"
    "Q\tDeamidated\tE\t\t370172\n"
)


def _ptm_map(tmp_path, text=PTM_MAP):
    path = tmp_path / "ptm_map.tsv"
    path.write_text(text)
    return path


def test_read_ptm_map(tmp_path):
    assert read_ptm_map(_ptm_map(tmp_path)) == {
        ("K", "Ethyl"): ("K", "Dimethyl"),
        ("N-term", "Ethyl"): ("N-term", "Dimethyl"),
        ("C-term", "Methyl"): ("C-term", "Amidated"),
        ("N", "Deamidated"): ("D", None),
        ("Q", "Deamidated"): ("E", None),
    }


@pytest.mark.parametrize(
    "rows, match",
    [
        ("", "missing column"),
        ("site\tmodification\tbecomes_site\n", "missing column"),
        ("k\tEthyl\tK\tDimethyl\n", "not a residue"),
        ("K\tEthyl\tKK\tDimethyl\n", "not a residue"),
        ("K\t\tK\tDimethyl\n", "empty modification"),
        ("N-term\tEthyl\tK\tDimethyl\n", "cannot move"),
        ("N-term\tEthyl\tC-term\tEthyl\n", "cannot move"),
        ("K\tEthyl\tN-term\tEthyl\n", "cannot become a terminus"),
        ("K\tEthyl\tK\tDimethyl\nK\tEthyl\tK\tMethyl\n", "listed twice"),
        (
            "K\tEthyl\tK\tPropyl\nK\tPropyl\tK\tDimethyl\n",
            "itself rewritten",
        ),
    ],
)
def test_ptm_map_errors(tmp_path, rows, match):
    header = "site\tmodification\tbecomes_site\tbecomes_modification\n"
    text = rows if rows == "" or rows.startswith("site") else header + rows
    with pytest.raises(ValueError, match=match):
        read_ptm_map(_ptm_map(tmp_path, text))


@pytest.mark.parametrize(
    "seq, expected",
    [
        ("PEPK[Ethyl]TIDE", "PEPK[Dimethyl]TIDE"),
        ("PEPKTIDE", "PEPKTIDE"),  # nothing to rewrite
        ("PEPT[Ethyl]IDE", "PEPT[Ethyl]IDE"),  # Ethyl on T is not in the table
        ("[Ethyl]-PEPTIDEK", "[Dimethyl]-PEPTIDEK"),
        ("PEPTIDEK-[Methyl]", "PEPTIDEK-[Amidated]"),
        ("PEPN[Deamidated]IDE", "PEPDIDE"),
        ("PEQN[Deamidated]K[Ethyl]", "PEQDK[Dimethyl]"),
        ("N[Deamidated][Phospho]PEPK", "D[Phospho]PEPK"),
        ("R[Deamidated]PEPK", "R[Deamidated]PEPK"),  # only N and Q are rewritten
        (
            "[Acetyl]-N[Deamidated]PEPK[Ethyl]-[Methyl]",
            "[Acetyl]-DPEPK[Dimethyl]-[Amidated]",
        ),
    ],
)
def test_convert_ptms(tmp_path, seq, expected):
    assert convert_ptms(seq, read_ptm_map(_ptm_map(tmp_path))) == expected


@pytest.mark.parametrize(
    "seq",
    [
        "<[Carbamidomethyl]@C>PEPCIDE",
        "PEP(TI)[Phospho]DE",
        "{Glycan:Hex}PEPK",
        "PEPK/2",
    ],
)
def test_convert_ptms_leaves_other_proforma_alone(tmp_path, seq):
    assert convert_ptms(seq, read_ptm_map(_ptm_map(tmp_path))) is None


def test_ptm_map_merges_precursors_before_selecting(make_input, tmp_path):
    """Two spellings of one modification are one precursor, so only one is kept."""
    blocks = {
        ("A", "r1"): [_block(seq="PEPK[Ethyl]TIDE", scan=1)],
        ("B", "r1"): [_block(seq="PEPK[Dimethyl]TIDE", scan=2)],
    }
    data = make_input(blocks)
    assert len(_run(data, max_psms=1)[1]) == 2
    text, rows = _run(data, max_psms=1, ptm_map=_ptm_map(tmp_path))
    assert [r["n_available"] for r in rows] == ["2"]
    assert [r["sequence"] for r in rows] == ["PEPK[Dimethyl]TIDE"]
    assert rows[0]["original_sequence"] in ("PEPK[Ethyl]TIDE", "PEPK[Dimethyl]TIDE")
    assert "SEQ=PEPK[Dimethyl]TIDE\n" in text and "Ethyl" not in text


def test_ptm_map_rewrites_the_selected_spectrum_only_in_its_seq_line(
    make_input, tmp_path
):
    data = make_input({("A", "r1"): [_block(seq="PEQN[Deamidated]K", scan=4)]})
    text, rows = _run(data, ptm_map=_ptm_map(tmp_path))
    assert text == _block(seq="PEQDK", scan=4)
    assert rows[0]["sequence"] == "PEQDK"
    assert rows[0]["original_sequence"] == "PEQN[Deamidated]K"


def test_deamidated_residue_and_its_product_are_one_precursor(make_input, tmp_path):
    data = make_input(
        {
            ("A", "r1"): [_block(seq="PEPN[Deamidated]K", scan=1)],
            ("B", "r1"): [_block(seq="PEPDK", scan=2)],
        }
    )
    _, rows = _run(data, max_psms=1, ptm_map=_ptm_map(tmp_path))
    assert len(rows) == 1 and rows[0]["n_available"] == "2"


def test_without_ptm_map_the_table_has_no_original_sequence(make_input):
    data = make_input({("A", "r1"): [_block()]})
    assert "original_sequence" not in _run(data)[1][0]


def test_ptm_map_leaves_other_proforma_alone_and_says_so(make_input, tmp_path):
    seq = "PEP(TI)[Phospho]DE"
    data = make_input({("A", "r1"): [_block(seq=seq)]})
    text, rows = _run(data, ptm_map=_ptm_map(tmp_path))
    assert rows[0]["sequence"] == seq and text == _block(seq=seq)
    assert "Left 1 sequences as they are" in (tmp_path / "out.log").read_text()


def test_a_bad_ptm_map_fails_before_anything_is_written(make_input, tmp_path):
    data = make_input({("A", "r1"): [_block()]})
    bad = _ptm_map(tmp_path, "site\tmodification\n")
    with pytest.raises(ValueError, match="missing column"):
        select_psms(outfile=tmp_path / "out.mgf", manifest=data.manifest, ptm_map=bad)
    assert not (tmp_path / "out.mgf").exists()


def test_never_overwrites_the_ptm_map(make_input, tmp_path):
    data = make_input({("A", "r1"): [_block()]})
    path = _ptm_map(tmp_path)
    with pytest.raises(ValueError, match="same file"):
        select_psms(outfile=path, manifest=data.manifest, ptm_map=path)
    assert path.read_text() == PTM_MAP


def _map_text(*rows):
    header = "site\tmodification\tbecomes_site\tbecomes_modification\n"
    return header + "".join("\t".join(row) + "\n" for row in rows)


@pytest.mark.parametrize(
    "target", ["[Dimethyl]", "Dimethyl]", '"a\nb"', '"a\rb"', '"\n"', '" \r"']
)
def test_ptm_map_rejects_modification_text_that_would_break_seq(tmp_path, target):
    text = _map_text(("K", "Ethyl", "K", target))
    with pytest.raises(ValueError, match="bracket or a control character"):
        read_ptm_map(_ptm_map(tmp_path, text))


def test_retained_modifications_follow_a_residue_that_changes(tmp_path):
    """N[Deamidated][Ethyl] is D[Ethyl], which then merges like any other D[Ethyl]."""
    ptm_map = read_ptm_map(
        _ptm_map(
            tmp_path,
            _map_text(("N", "Deamidated", "D", ""), ("D", "Ethyl", "D", "Dimethyl")),
        )
    )
    assert convert_ptms("PEPN[Deamidated][Ethyl]K", ptm_map) == "PEPD[Dimethyl]K"
    assert convert_ptms("PEPD[Ethyl]K", ptm_map) == "PEPD[Dimethyl]K"


def test_two_residue_changes_on_one_residue_are_not_guessed(tmp_path):
    ptm_map = read_ptm_map(
        _ptm_map(
            tmp_path,
            _map_text(("N", "+0.984016", "D", ""), ("N", "+14.01565", "Q", "")),
        )
    )
    assert convert_ptms("PEN[+0.984016][+14.01565]K", ptm_map) is None
    assert convert_ptms("PEN[+14.01565][+0.984016]K", ptm_map) is None
    assert convert_ptms("PEN[+0.984016]K", ptm_map) == "PEDK"


def test_an_ambiguous_sequence_is_left_alone_and_counted(make_input, tmp_path, caplog):
    seq = "PEN[+0.984016][+14.01565]K"
    ptm_map = _ptm_map(
        tmp_path, _map_text(("N", "+0.984016", "D", ""), ("N", "+14.01565", "Q", ""))
    )
    data = make_input({("A", "r1"): [_block(seq=seq)]})
    text, rows = _run(data, ptm_map=ptm_map)
    assert rows[0]["sequence"] == seq and text == _block(seq=seq)
    assert "Left 1 sequences as they are" in caplog.text


def test_a_map_without_rows_still_reports_and_adds_the_column(
    make_input, tmp_path, caplog
):
    caplog.set_level("INFO")
    data = make_input({("A", "r1"): [_block(seq="PEP(TI)[Phospho]DE"), _block(scan=2)]})
    _, rows = _run(data, ptm_map=_ptm_map(tmp_path, _map_text()))
    assert all(r["original_sequence"] == r["sequence"] for r in rows)
    assert "Rewrote the modifications of 0 of 2 PSMs" in caplog.text
    assert "Left 1 sequences as they are" in caplog.text


def test_an_empty_target_still_removes_the_modification(tmp_path):
    ptm_map = read_ptm_map(_ptm_map(tmp_path, _map_text(("K", "Ethyl", "K", ""))))
    assert convert_ptms("PEPK[Ethyl]", ptm_map) == "PEPK"


def test_a_fallback_row_that_moves_the_modification_is_not_half_applied(tmp_path):
    """N[Deamidated][+14.01565]: the D row would also turn D into E."""
    ptm_map = read_ptm_map(
        _ptm_map(
            tmp_path,
            _map_text(("N", "Deamidated", "D", ""), ("D", "+14.01565", "E", "")),
        )
    )
    assert convert_ptms("PEPN[Deamidated][+14.01565]K", ptm_map) is None
    assert convert_ptms("PEPD[+14.01565]K", ptm_map) == "PEPEK"
