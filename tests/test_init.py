import pathlib

from casanovoutils import get_residues, dump_residues, get_pep_dict_mgf


def test_get_residues_returns_expected_keys():
    """Default residues include standard amino acids."""
    residues = get_residues()
    assert isinstance(residues, dict)
    # Check a few standard amino acids are present
    for aa in ["G", "A", "L", "K"]:
        assert aa in residues


def test_get_residues_custom_path(tmp_path):
    """A custom YAML path is loaded correctly."""
    custom = tmp_path / "custom.yaml"
    custom.write_text('"X": 999.0\n"Y": 111.0\n')
    residues = get_residues(custom)
    assert residues == {"X": 999.0, "Y": 111.0}


def test_dump_residues_copies_file(tmp_path):
    """dump_residues copies the bundled residues.yaml to destination."""
    dest = tmp_path / "residues_copy.yaml"
    dump_residues(dest)
    assert dest.exists()
    # Should match the bundled file
    bundled = (
        pathlib.Path(__file__).resolve().parent.parent
        / "src"
        / "casanovoutils"
        / "residues.yaml"
    )
    assert dest.read_text() == bundled.read_text()


def test_get_pep_dict_mgf_groups_by_sequence(tmp_path):
    """Spectra are grouped by their SEQ= parameter."""
    mgf_path = tmp_path / "test.mgf"
    mgf_path.write_text(
        "BEGIN IONS\n"
        "SEQ=AAA\n"
        "100 1000\n"
        "END IONS\n"
        "BEGIN IONS\n"
        "SEQ=BBB\n"
        "200 2000\n"
        "END IONS\n"
        "BEGIN IONS\n"
        "SEQ=AAA\n"
        "300 3000\n"
        "END IONS\n"
    )
    result = get_pep_dict_mgf(str(mgf_path))
    assert set(result.keys()) == {"AAA", "BBB"}
    assert len(result["AAA"]) == 2
    assert len(result["BBB"]) == 1
