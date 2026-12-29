"""Tests for casanovoutils.filter_psms."""

import os

import pytest

from casanovoutils.filter_psms import filter_psms


def _block(seq, charge, scan):
    lines = ["BEGIN IONS", f"TITLE=scan={scan}", "PEPMASS=500.25"]
    if charge is not None:
        lines.append(f"CHARGE={charge}")
    if seq is not None:
        lines.append(f"SEQ={seq}")
    return "\n".join(lines + ["100.1 7", "END IONS"]) + "\n"


def _scans(path):
    return [
        line.split("=")[-1]
        for line in path.read_text().splitlines()
        if line.startswith("TITLE=")
    ]


@pytest.fixture
def mgf(tmp_path):
    blocks = [
        _block("PEPTIDEK", "2+", 1),  # kept
        _block("PEPTIDEK", "1+", 2),  # charge too low
        _block("PEPTIDEK", "5+", 3),  # charge too high
        _block("PEPTK", "2+", 4),  # too short
        _block("P" * 51, "2+", 5),  # too long
        _block("PEPTIDEK", "4+", 6),  # kept, boundary
        _block("PEPTIDEK", None, 7),  # no charge
        _block(None, "1+", 8),  # not a PSM
        _block("PEPTM[Oxidation]DEK", "3+", 9),  # modification adds no length
        _block("PEPTIDEK", "2+3+", 10),  # ambiguous charge
        _block("PEPTID", "2+", 11),  # length 7 vs 6 boundary
        _block("PEPTI", "2+", 12),  # length 5, too short
        _block("P" * 50, "2+", 13),  # length 50, kept
    ]
    path = tmp_path / "in.mgf"
    path.write_text("".join(blocks))
    return path


def test_filters_charge_and_length(mgf, tmp_path):
    out = tmp_path / "out.mgf"
    filter_psms(mgf, out, min_charge=2, max_charge=4, min_length=6, max_length=50)
    assert _scans(out) == ["1", "6", "8", "9", "11", "13"]


def test_no_limits_copies_everything(mgf, tmp_path):
    out = tmp_path / "out.mgf"
    filter_psms(mgf, out)
    assert len(_scans(out)) == 13


def test_only_a_length_limit_ignores_missing_charge(mgf, tmp_path):
    out = tmp_path / "out.mgf"
    filter_psms(mgf, out, min_length=6)
    assert "7" in _scans(out) and "4" not in _scans(out)


def test_refuses_to_overwrite(mgf, tmp_path):
    out = tmp_path / "out.mgf"
    out.write_text("x")
    with pytest.raises(FileExistsError):
        filter_psms(mgf, out)
    filter_psms(mgf, out, overwrite=True)
    assert out.read_text() != "x"


def test_output_must_differ_from_input(mgf):
    with pytest.raises(ValueError):
        filter_psms(mgf, mgf, overwrite=True)


def test_ptm_map_rewrites_before_filtering(tmp_path):
    ptm_map = tmp_path / "map.tsv"
    ptm_map.write_text(
        "site\tmodification\tbecomes_site\tbecomes_modification\n"
        "K\tEthyl\tK\tDimethyl\n"
        "N\tDeamidated\tD\t\n"
    )
    path = tmp_path / "in.mgf"
    path.write_text(
        _block("PEPTIDEK[Ethyl]", "2+", 1)
        + _block("PEPN[Deamidated]TIDEK", "2+", 2)
        + _block("PEPTIDEK[Oxidation]", "2+", 3)
        + _block("PEPK[Ethyl]", "2+", 4)
    )
    out = tmp_path / "out.mgf"
    filter_psms(path, out, min_length=6, ptm_map=ptm_map)
    text = out.read_text()
    assert "SEQ=PEPTIDEK[Dimethyl]" in text
    assert "SEQ=PEPDTIDEK" in text
    assert "SEQ=PEPTIDEK[Oxidation]" in text
    assert "Ethyl" not in text and _scans(out) == ["1", "2", "3"]


@pytest.mark.parametrize("link", [os.link, os.symlink])
def test_output_must_not_be_a_link_to_the_input(mgf, tmp_path, link):
    out = tmp_path / "out.mgf"
    link(mgf, out)
    before = mgf.read_text()
    with pytest.raises(ValueError):
        filter_psms(mgf, out, overwrite=True)
    assert mgf.read_text() == before


@pytest.mark.parametrize("overwrite", [False, True])
def test_missing_input_leaves_no_trace(tmp_path, overwrite):
    out = tmp_path / "out.mgf"
    if overwrite:
        out.write_text("previous")
    with pytest.raises(FileNotFoundError):
        filter_psms(tmp_path / "absent.mgf", out, overwrite=overwrite)
    assert [p.name for p in tmp_path.iterdir()] == (["out.mgf"] if overwrite else [])
    assert not overwrite or out.read_text() == "previous"


def test_does_not_replace_output_created_meanwhile(mgf, tmp_path, monkeypatch):
    out = tmp_path / "out.mgf"

    def _other_run_creates_output():
        out.write_text("other run")

    # configure_logging runs between the existence check and the write.
    monkeypatch.setattr(
        "casanovoutils.filter_psms.configure_logging", _other_run_creates_output
    )
    with pytest.raises(FileExistsError):
        filter_psms(mgf, out)
    assert out.read_text() == "other run"


def test_unparseable_sequence_is_counted_separately(tmp_path, caplog):
    path, out = tmp_path / "in.mgf", tmp_path / "out.mgf"
    path.write_text(_block("PEPTM+15.995IDEK", "2+", 1))
    with caplog.at_level("INFO"):
        filter_psms(path, out, min_length=6)
    assert _scans(out) == []
    assert any("unparseable" in m and m.endswith(" 1") for m in caplog.messages)
    assert any("removed: length" in m and m.endswith(" 0") for m in caplog.messages)
