import logging

import numpy as np
import polars as pl
import polars.testing
import pytest

from casanovoutils.constants import Constants
from casanovoutils.preccov import (
    GraphPrecCov,
    _aa_match_batch,
    _aa_match_prefix,
    _add_fused_token_masses,
    _match_residues,
    average_precision,
    calc_precision_coverage,
    cumulative_precision_coverage,
    fill_null_columns,
    get_prec_cov_df,
    handle_skipped_spectra,
    load_ground_truth_df,
    mass_match_and_explode,
    precision_at_coverage,
    restrict_aa_positions,
)

# ── fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def pred_col():
    return "mztab_sequence"


@pytest.fixture
def pc_input_df():
    # "K" is used as the known matching pair (K=128.095 in residues.yaml).
    # "C" is intentionally avoided: only "C[Carbamidomethyl]" is in the
    # residues.yaml vocabulary, so bare "C" is an unknown token.
    return pl.DataFrame(
        {
            Constants.predicted_tokens: ["A", "A", "K", "D"],
            Constants.ground_truth_tokens: ["A", "A", "K", "Y"],
            Constants.pep_score_column: [0.9, 0.8, 0.7, 0.6],
            Constants.aa_scores_column: ["", "", "", ""],
        }
    )


# ── fill_null_columns ─────────────────────────────────────────────────────────


@pytest.fixture
def nullable_df():
    return pl.DataFrame(
        {
            "mztab_sequence": [None, "PEPTIDE"],
            Constants.aa_scores_column: [None, "0.9,0.8"],
            Constants.pep_score_column: [None, 0.95],
        }
    )


def test_fill_null_columns_fills_predicted(nullable_df):
    result = fill_null_columns(nullable_df, "mztab_sequence")
    assert result["mztab_sequence"][0] == ""


def test_fill_null_columns_fills_aa_scores(nullable_df):
    result = fill_null_columns(nullable_df, "mztab_sequence")
    assert result[Constants.aa_scores_column][0] == ""


def test_fill_null_columns_fills_pep_score(nullable_df):
    result = fill_null_columns(nullable_df, "mztab_sequence")
    assert result[Constants.pep_score_column][0] == -1.0


def test_fill_null_columns_preserves_non_null(nullable_df):
    result = fill_null_columns(nullable_df, "mztab_sequence")
    assert result["mztab_sequence"][1] == "PEPTIDE"
    assert result[Constants.aa_scores_column][1] == "0.9,0.8"
    assert result[Constants.pep_score_column][1] == pytest.approx(0.95)


# ── load_ground_truth_df ──────────────────────────────────────────────────────


def test_load_ground_truth_df_raises_without_inputs():
    with pytest.raises(ValueError, match="--mgf_df and --mztab_df must be provided"):
        load_ground_truth_df(None, None, None)


@pytest.fixture
def simple_df():
    return pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})


def test_load_ground_truth_df_raises_with_only_mgf(simple_df):
    with pytest.raises(ValueError, match="--mgf_df and --mztab_df must be provided"):
        load_ground_truth_df(None, simple_df, None)


def test_load_ground_truth_df_raises_with_only_mztab(simple_df):
    with pytest.raises(ValueError, match="--mgf_df and --mztab_df must be provided"):
        load_ground_truth_df(None, None, simple_df)


def test_load_ground_truth_df_passthrough(simple_df):
    result = load_ground_truth_df(simple_df, None, None)
    polars.testing.assert_frame_equal(result, simple_df)


# ── calc_precision_coverage ───────────────────────────────────────────────────


def test_calc_precision_coverage_unknown_token_raises():
    pc_df = pl.DataFrame(
        {
            Constants.predicted_tokens: ["A", "B", "K", "D"],
            Constants.ground_truth_tokens: ["A", "X", "K", "Y"],
            Constants.pep_score_column: [0.9, 0.8, 0.7, 0.6],
            Constants.aa_scores_column: ["", "", "", ""],
        }
    )
    with pytest.raises(ValueError, match="missing from the residue map"):
        calc_precision_coverage(pc_df, Constants.pep_score_column)


def test_calc_precision_coverage_output_columns(pc_input_df):
    result = calc_precision_coverage(pc_input_df, Constants.pep_score_column)
    assert Constants.precision_column in result.columns
    assert Constants.coverage_column in result.columns
    assert "pc_is_correct" in result.columns


def test_calc_precision_coverage_correctness_flag(pc_input_df):
    result = calc_precision_coverage(pc_input_df, Constants.pep_score_column)
    # sorted descending by score: A(0.9), B(0.8), C(0.7), D(0.6)
    # A vs A: same known token → match.
    # A vs A: same known token → match.
    # C vs C: same known token → match.
    # D (115.03 Da) vs Y (163.06 Da): delta ~48 Da > 0.5 → no match.
    assert result["pc_is_correct"].to_list() == [True, True, True, False]


def test_calc_precision_coverage_precision_range(pc_input_df):
    result = calc_precision_coverage(pc_input_df, Constants.pep_score_column)
    assert all(0.0 <= p <= 1.0 for p in result[Constants.precision_column].to_list())


def test_calc_precision_coverage_coverage_range(pc_input_df):
    result = calc_precision_coverage(pc_input_df, Constants.pep_score_column)
    assert all(0.0 <= c <= 1.0 for c in result[Constants.coverage_column].to_list())


def test_calc_precision_coverage_ends_at_full_coverage(pc_input_df):
    result = calc_precision_coverage(pc_input_df, Constants.pep_score_column)
    assert result[Constants.coverage_column][-1] == pytest.approx(1.0)


def test_calc_precision_coverage_sorted_descending(pc_input_df):
    result = calc_precision_coverage(pc_input_df, Constants.pep_score_column)
    scores = result[Constants.pep_score_column].to_list()
    assert scores == sorted(scores, reverse=True)


def test_calc_precision_coverage_all_correct():
    # Use only tokens present in residues.yaml (bare "C" is not; only
    # "C[Carbamidomethyl]" is).
    df = pl.DataFrame(
        {
            Constants.predicted_tokens: ["A", "K", "G"],
            Constants.ground_truth_tokens: ["A", "K", "G"],
            Constants.pep_score_column: [0.9, 0.8, 0.7],
            Constants.aa_scores_column: ["", "", ""],
        }
    )
    result = calc_precision_coverage(df, Constants.pep_score_column)
    assert all(
        p == pytest.approx(1.0) for p in result[Constants.precision_column].to_list()
    )


def test_calc_precision_coverage_all_wrong():
    # Use known amino acids whose masses are clearly distinct so mass-based
    # matching correctly identifies them as non-matching.
    # A=71.04, Q=128.06, W=186.08 vs X(unk,0), Y=163.06, V=99.07 — all deltas > 0.5 Da.
    df = pl.DataFrame(
        {
            Constants.predicted_tokens: ["A", "Q", "W"],
            Constants.ground_truth_tokens: ["Q", "Y", "V"],
            Constants.pep_score_column: [0.9, 0.8, 0.7],
            Constants.aa_scores_column: ["", "", ""],
        }
    )
    result = calc_precision_coverage(df, Constants.pep_score_column)
    assert all(
        p == pytest.approx(0.0) for p in result[Constants.precision_column].to_list()
    )


# ── mass-based matching helpers ───────────────────────────────────────────────

# Monoisotopic masses used in residues.yaml (a subset sufficient for these tests)
_RESIDUES = {
    "G": 57.021464,
    "A": 71.037114,
    "L": 113.084064,
    "I": 113.084064,  # same mass as L
    "D": 115.026943,
    "E": 129.042593,
}


def test_aa_match_prefix_identical():
    """Identical sequences fully match."""
    aa_matches, pep_match = _aa_match_prefix(
        ["A", "G", "L"], ["A", "G", "L"], _RESIDUES, 0.5, 0.1
    )
    assert pep_match is True
    assert aa_matches.all()


def test_aa_match_prefix_il_equivalent():
    """I and L have the same mass and are treated as a match."""
    aa_matches, pep_match = _aa_match_prefix(
        ["A", "I", "G"], ["A", "L", "G"], _RESIDUES, 0.5, 0.1
    )
    assert pep_match is True
    assert aa_matches.all()


def test_aa_match_prefix_mass_mismatch():
    """Residues with clearly different masses do not match."""
    aa_matches, pep_match = _aa_match_prefix(["A"], ["E"], _RESIDUES, 0.5, 0.1)
    assert pep_match is False
    assert not aa_matches.any()


def test_aa_match_prefix_length_mismatch():
    """Sequences of different lengths never fully match."""
    aa_matches, pep_match = _aa_match_prefix(
        ["A", "G"], ["A", "G", "L"], _RESIDUES, 0.5, 0.1
    )
    assert pep_match is False


def test_aa_match_prefix_ind_mass_threshold():
    """A residue pair matches only when its mass difference is within the
    per-residue tolerance."""
    masses = {"A": 100.0, "B": 100.05, "C": 100.2}
    _, close = _aa_match_prefix(["A"], ["B"], masses, 0.5, 0.1)
    _, far = _aa_match_prefix(["A"], ["C"], masses, 0.5, 0.1)
    _, far_loose = _aa_match_prefix(["A"], ["C"], masses, 0.5, 0.3)
    assert close is True
    assert far is False
    assert far_loose is True


def test_aa_match_prefix_cum_mass_threshold():
    """The cumulative-mass tolerance decides whether a position is compared
    at all."""
    masses = {"A": 100.0, "E": 100.4}
    _, within = _aa_match_prefix(["A"], ["E"], masses, 0.5, 1.0)
    _, outside = _aa_match_prefix(["A"], ["E"], masses, 0.3, 1.0)
    assert within is True
    assert outside is False


def test_aa_match_batch_single_token_strings():
    """A string element is one token, so a modified residue is not split."""
    masses = {"M[Oxidation]": 147.035, "M": 131.040}
    batch, n1, n2 = _aa_match_batch(
        ["M[Oxidation]", "M"], ["M[Oxidation]", "M[Oxidation]"], masses
    )
    assert batch[0][1] is True
    assert batch[1][1] is False
    assert (n1, n2) == (2, 2)


def test_calc_precision_coverage_forwards_thresholds(tmp_path):
    """calc_precision_coverage passes the tolerances and residue file through."""
    residues = tmp_path / "residues.yaml"
    residues.write_text('"A": 100.0\n"B": 100.05\n')
    df = pl.DataFrame(
        {
            Constants.predicted_tokens: [["A"]],
            Constants.ground_truth_tokens: [["B"]],
            Constants.pep_score_column: [0.9],
            Constants.aa_scores_column: [""],
        }
    )
    tight = calc_precision_coverage(
        df, Constants.pep_score_column, 0.5, 0.01, residues_path=residues
    )
    loose = calc_precision_coverage(
        df, Constants.pep_score_column, 0.5, 0.1, residues_path=residues
    )
    assert tight["pc_is_correct"].to_list() == [False]
    assert loose["pc_is_correct"].to_list() == [True]


def test_aa_match_batch_il_equivalence():
    """_aa_match_batch marks I/L substitutions as correct at peptide level."""
    batch, _, _ = _aa_match_batch(
        [["A", "I", "D"], ["G", "L"]],
        [["A", "L", "D"], ["G", "I"]],
        _RESIDUES,
    )
    assert batch[0][1] is True  # LAID ≈ WALD (I/L swap)
    assert batch[1][1] is True  # GL ≈ GI (I/L swap)


def test_calc_precision_coverage_il_match():
    """I/L-swapped predictions are counted as correct by default."""
    df = pl.DataFrame(
        {
            Constants.predicted_tokens: [["A", "I", "G"], ["A", "L", "G"]],
            Constants.ground_truth_tokens: [["A", "L", "G"], ["A", "I", "G"]],
            Constants.pep_score_column: [0.9, 0.8],
            Constants.aa_scores_column: ["", ""],
        }
    )
    result = calc_precision_coverage(df, Constants.pep_score_column)
    assert result["pc_is_correct"].to_list() == [True, True]


# ── tests for Constants.get_aa_scores_column ─────────────────────────────────


def test_get_aa_scores_column_opt_global():
    """opt_global_aa_scores (current pyteomics) is detected correctly."""
    df = pl.DataFrame({"mztab_opt_global_aa_scores": ["0.9,0.8"]})
    assert Constants.get_aa_scores_column(df) == "mztab_opt_global_aa_scores"


def test_get_aa_scores_column_opt_ms_run():
    """opt_ms_run[1]_aa_scores (older pyteomics) is detected as fallback."""
    df = pl.DataFrame({"mztab_opt_ms_run[1]_aa_scores": ["0.9,0.8"]})
    assert Constants.get_aa_scores_column(df) == "mztab_opt_ms_run[1]_aa_scores"


def test_get_aa_scores_column_prefers_opt_global():
    """opt_global_* is preferred when both columns are present."""
    df = pl.DataFrame(
        {
            "mztab_opt_global_aa_scores": ["0.9,0.8"],
            "mztab_opt_ms_run[1]_aa_scores": ["0.9,0.8"],
        }
    )
    assert Constants.get_aa_scores_column(df) == "mztab_opt_global_aa_scores"


def test_get_aa_scores_column_raises_when_missing():
    """ValueError is raised when neither column variant is present."""
    df = pl.DataFrame({"mztab_sequence": ["PEPTIDE"]})
    with pytest.raises(ValueError, match="mztab_opt_global_aa_scores"):
        Constants.get_aa_scores_column(df)


# ── tests for Constants.get_pred_sequence_column ─────────────────────────────


def test_get_pred_sequence_column_cv_proforma():
    """CV-term ProForma column (current Casanovo) is preferred."""
    col = "mztab_opt_global_cv_MS:1003169_proforma_peptidoform_sequence"
    df = pl.DataFrame({col: ["PEPTIDE"], "mztab_sequence": ["PEPTIDE"]})
    assert Constants.get_pred_sequence_column(df) == col


def test_get_pred_sequence_column_old_proforma():
    """Older opt_ms_run[1]_proforma column is detected as fallback."""
    df = pl.DataFrame(
        {"mztab_opt_ms_run[1]_proforma": ["PEPTIDE"], "mztab_sequence": ["PEPTIDE"]}
    )
    assert Constants.get_pred_sequence_column(df) == "mztab_opt_ms_run[1]_proforma"


def test_get_pred_sequence_column_cv_preferred_over_old():
    """CV-term ProForma column is preferred when both ProForma variants present."""
    cv_col = "mztab_opt_global_cv_MS:1003169_proforma_peptidoform_sequence"
    df = pl.DataFrame(
        {cv_col: ["PEPTIDE"], "mztab_opt_ms_run[1]_proforma": ["PEPTIDE"]}
    )
    assert Constants.get_pred_sequence_column(df) == cv_col


def test_get_pred_sequence_column_fallback_to_sequence():
    """Falls back to mztab_sequence when no ProForma column is present."""
    df = pl.DataFrame({"mztab_sequence": ["PEPTIDE"]})
    assert Constants.get_pred_sequence_column(df) == "mztab_sequence"


def test_get_prec_cov_df_aa_level_nterm_mod():
    """An N-terminally modified prediction keeps one score per residue at the
    amino-acid level, and matches itself."""
    from casanovoutils.preccov import get_prec_cov_df

    df = pl.DataFrame(
        {
            Constants.ground_truth_sequence_column: ["[Acetyl]-PEPK"],
            "mztab_sequence": ["[Acetyl]-PEPK"],
            Constants.pep_score_column: [0.9],
            Constants.aa_scores_column: ["0.9,0.8,0.7,0.6"],
        }
    )
    out = get_prec_cov_df(ground_truth_df=df, aa_level=True)
    assert out.height == 4
    assert out[Constants.aa_scores_column].to_list() == [0.9, 0.8, 0.7, 0.6]
    assert out["pc_is_correct"].all()


# ── restrict_aa_positions ─────────────────────────────────────────────────────


@pytest.fixture
def exploded_df():
    # One row per ground truth residue.
    return pl.DataFrame(
        {
            Constants.ground_truth_tokens: ["I", "L", "I", "A", "K"],
            Constants.predicted_tokens: ["L", "A", "-", "A", "K"],
            Constants.aa_scores_column: [0.9, 0.5, -1.0, 0.7, 0.6],
        }
    )


def test_restrict_aa_positions_nested_brackets():
    """A Unimod name may contain brackets, e.g. "Cation:Ca[II]" (#55)."""
    df = pl.DataFrame(
        {
            Constants.ground_truth_tokens: [
                "[Cation:Ca[II]]-P",
                "[Acetyl]-P",
                "K",
            ],
            Constants.predicted_tokens: ["P", "P", "K"],
            Constants.aa_scores_column: [0.9, 0.5, 0.7],
        }
    )
    # A fused N-terminal modification keeps the residue it is fused to,
    # whether or not its label contains brackets.
    result = restrict_aa_positions(df, "P")
    assert result[Constants.ground_truth_tokens].to_list() == [
        "[Cation:Ca[II]]-P",
        "[Acetyl]-P",
    ]


def test_restrict_aa_positions_list(exploded_df):
    result = restrict_aa_positions(exploded_df, ["I", "L"])
    assert result[Constants.ground_truth_tokens].to_list() == ["I", "L", "I"]


def test_restrict_aa_positions_comma_string(exploded_df):
    result = restrict_aa_positions(exploded_df, "I, L")
    assert result[Constants.ground_truth_tokens].to_list() == ["I", "L", "I"]


def test_restrict_aa_positions_none_is_noop(exploded_df):
    result = restrict_aa_positions(exploded_df, None)
    polars.testing.assert_frame_equal(result, exploded_df)


def test_restrict_aa_positions_empty_raises(exploded_df):
    with pytest.raises(ValueError):
        restrict_aa_positions(exploded_df, ",")


@pytest.fixture
def modified_df():
    return pl.DataFrame(
        {
            Constants.ground_truth_tokens: [
                "L",
                "[Acetyl]-L",
                "M",
                "M[Oxidation]",
                "[Acetyl]-M[Oxidation]",
                "C[Carbamidomethyl]",
                "[+25.980265]-K",
                "K",
            ]
        }
    )


def test_restrict_aa_positions_keeps_modified_forms(modified_df):
    result = restrict_aa_positions(modified_df, "L,M,C")
    assert result[Constants.ground_truth_tokens].to_list() == [
        "L",
        "[Acetyl]-L",
        "M",
        "M[Oxidation]",
        "[Acetyl]-M[Oxidation]",
        "C[Carbamidomethyl]",
    ]
    result = restrict_aa_positions(modified_df, ["K"])
    assert result[Constants.ground_truth_tokens].to_list() == ["[+25.980265]-K", "K"]


def test_restrict_aa_positions_modified_token_is_exact(modified_df):
    result = restrict_aa_positions(modified_df, ["M[Oxidation]"])
    assert result[Constants.ground_truth_tokens].to_list() == ["M[Oxidation]"]


def test_restrict_aa_positions_duplicate_token_raises(modified_df):
    with pytest.raises(ValueError, match="more than once"):
        restrict_aa_positions(modified_df, "L,L,I")
    with pytest.raises(ValueError, match="more than once"):
        restrict_aa_positions(modified_df, ["M", " M"])


def test_restrict_aa_positions_warns_for_absent_token(modified_df, caplog):
    # With I converted to L before the filter, "I" matches nothing.
    with caplog.at_level(logging.WARNING):
        result = restrict_aa_positions(modified_df, "I,L")
    assert result[Constants.ground_truth_tokens].to_list() == ["L", "[Acetyl]-L"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "'I'" in warnings[0]


def test_calc_precision_coverage_il_distinct_with_zero_threshold():
    # With ind_mass_threshold=0, I and L (identical masses) no longer match.
    df = pl.DataFrame(
        {
            Constants.predicted_tokens: [["P", "L", "K"], ["P", "I", "K"]],
            Constants.ground_truth_tokens: [["P", "I", "K"], ["P", "I", "K"]],
            Constants.pep_score_column: [0.9, 0.8],
            Constants.aa_scores_column: ["", ""],
        }
    )
    result = calc_precision_coverage(
        df, Constants.pep_score_column, ind_mass_threshold=0.0
    )
    assert result["pc_is_correct"].to_list() == [False, True]


def test_graph_prec_cov_add_series_shows_average_precision():
    df = pl.DataFrame(
        {
            Constants.precision_column: [1.0, 0.5],
            Constants.coverage_column: [0.5, 1.0],
        }
    )
    graph = GraphPrecCov()
    graph.add_series(df, "test")
    assert graph.ax.get_legend_handles_labels()[1] == ["test 0.7500"]


def test_average_precision_is_mean():
    assert average_precision([1.0, 0.5, 2 / 3]) == pytest.approx((1 + 0.5 + 2 / 3) / 3)


def test_average_precision_empty_is_nan():
    assert np.isnan(average_precision([]))


def test_precision_at_coverage():
    precision = [1.0, 1.0, 2 / 3, 0.5]
    assert precision_at_coverage(precision, 0.25) == 1.0
    assert precision_at_coverage(precision, 0.6) == pytest.approx(2 / 3)
    assert precision_at_coverage(precision, 1.0) == 0.5
    # At least one prediction.
    assert precision_at_coverage(precision, 0.01) == 1.0


def test_precision_at_coverage_exact_grid_point():
    # 0.07 * 100 is 7.000000000000001 in floating point; rank 7 is still used.
    precision = [1.0] * 7 + [7 / 8] + [0.5] * 92
    assert precision_at_coverage(precision, 0.07) == 1.0
    assert precision_at_coverage(precision, 0.071) == 7 / 8


def test_precision_at_coverage_rejects_out_of_range():
    with pytest.raises(ValueError):
        precision_at_coverage([1.0], 0.0)


# ── handle_skipped_spectra ────────────────────────────────────────────────────


def test_handle_skipped_spectra_drops_when_not_penalized(nullable_df, pred_col):
    result = handle_skipped_spectra(nullable_df, pred_col, False)
    assert result[pred_col].to_list() == ["PEPTIDE"]


def test_handle_skipped_spectra_penalize_keeps_with_min_score(nullable_df, pred_col):
    result = fill_null_columns(
        handle_skipped_spectra(nullable_df, pred_col, True), pred_col
    )
    assert len(result) == 2
    assert result[Constants.pep_score_column].to_list() == [-1.0, 0.95]


def test_handle_skipped_spectra_drops_empty_prediction(nullable_df, pred_col):
    # A DataFrame already passed through fill_null_columns has "" instead of
    # null for a skipped spectrum; it must be dropped too.
    filled = fill_null_columns(nullable_df, pred_col)
    assert filled[pred_col].to_list() == ["", "PEPTIDE"]
    result = handle_skipped_spectra(filled, pred_col, False)
    assert result[pred_col].to_list() == ["PEPTIDE"]


# ── _match_residues (prefix/suffix mass matching) ─────────────────────────────

AA = {
    "A": 71.037114,
    "L": 113.084064,
    "I": 113.084064,
    "T": 101.047670,
    "H": 137.058912,
    "E": 129.042593,
    "K": 128.094963,
    "Q": 128.058578,
    "G": 57.021464,
    "N": 114.042927,
    "[Acetyl]-": 42.010565,
}


def test_match_residues_identical():
    correct, paired = _match_residues(list("TAEK"), list("TAEK"), AA, 0.5, 0)
    assert correct.all()
    assert paired == [0, 1, 2, 3]


def test_match_residues_swap():
    # Reference TAATLATHE, prediction TAATALTHE: the swapped A and L are
    # wrong; prefix TAAT and suffix THE are right.
    correct, paired = _match_residues(list("TAATALTHE"), list("TAATLATHE"), AA, 0.5, 0)
    assert correct.tolist() == [True] * 4 + [False, False] + [True] * 3
    # The suffix walk pairs the reference L (index 4) with the predicted A
    # (index 4): suffixes LATHE and ALTHE have equal mass.
    assert paired[4] == 4


def test_match_residues_il_distinct_with_zero_threshold():
    correct, _ = _match_residues(list("TALK"), list("TAIK"), AA, 0.5, 0)
    assert correct.tolist() == [True, True, False, True]


def test_match_residues_il_equivalent_with_mass_threshold():
    correct, _ = _match_residues(list("TALK"), list("TAIK"), AA, 0.5, 0.1)
    assert correct.all()


def test_match_residues_kq_distinct_with_zero_threshold():
    correct, _ = _match_residues(list("TAKE"), list("TAQE"), AA, 0.5, 0)
    assert correct.tolist() == [True, True, False, True]


def test_match_residues_paired_by_cumulative_mass():
    # Prediction TGGK for reference TNK: GG and N have nearly equal mass, so
    # the reference N is paired with the second G (prefixes TGG and TN
    # agree) but is not correct.
    correct, paired = _match_residues(list("TGGK"), list("TNK"), AA, 0.5, 0)
    assert correct.tolist() == [True, False, True]
    assert paired == [0, 2, 3]


def test_match_residues_unpaired_reference_residue():
    # Prediction TK for reference TAK: no predicted prefix or suffix ends at
    # the reference A, so A is not paired.
    correct, paired = _match_residues(list("TK"), list("TAK"), AA, 0.5, 0)
    assert correct.tolist() == [True, False, True]
    assert paired == [0, None, 1]


def test_match_residues_combined_nterm_token():
    aa = _add_fused_token_masses(AA, {"[Acetyl]-T"})
    assert aa["[Acetyl]-T"] == pytest.approx(AA["[Acetyl]-"] + AA["T"])
    correct, _ = _match_residues(
        ["[Acetyl]-T", "A", "K"], ["[Acetyl]-T", "A", "K"], aa, 0.5, 0
    )
    assert correct.all()
    correct, _ = _match_residues(["T", "A", "K"], ["[Acetyl]-T", "A", "K"], aa, 0.5, 0)
    # Prefix masses differ by 42 Da; only the suffix (A, K) matches.
    assert correct.tolist() == [False, True, True]


def test_match_residues_no_predicted_residue_paired_twice():
    # Prediction TAK for reference TAKTAK: the prefix pass pairs the three
    # predicted residues with the first TAK; the suffix pass would pair them
    # again with the second TAK, so it skips them.
    correct, paired = _match_residues(list("TAK"), list("TAKTAK"), AA, 0.5, 0)
    assert correct.tolist() == [True] * 3 + [False] * 3
    assert paired == [0, 1, 2, None, None, None]


def test_match_residues_suffix_continues_past_conflicting_pair():
    # Real Casanovo test-set PSMs. In the first, the prefix pass pairs the
    # reference R (index 15) with the predicted G (index 16) by chance (PG
    # and R differ by 0.01 Da); the suffix pass then pairs that R with the
    # predicted P (index 15), and must continue to the equal-mass middle
    # LLFIGKILDP. In the second, the prefix pass pairs the predicted R
    # (index 21) with the reference A; the suffix pass meets that R paired
    # with the reference G and must continue to KGSVLFNIGALHT.
    aa = {
        **AA,
        "D": 115.026943,
        "F": 147.068414,
        "P": 97.052764,
        "R": 156.101111,
        "S": 87.032028,
        "V": 99.068414,
    }
    correct, paired = _match_residues(
        list("TTASSLLFLGKLLDPPGR"), list("TDTGALLFIGKILDPRGP"), aa, 0.5, 0
    )
    assert correct.tolist() == [True] + [False] * 4 + [True] * 3 + [
        False,
        True,
        True,
        False,
        True,
        True,
        True,
        False,
        False,
        False,
    ]
    assert paired[5:15] == list(range(5, 15))
    correct, _ = _match_residues(
        list("ALAFTKGSVLFNLGALHTSGPRK"),
        list("ALAFEKGSVLFNIGALHTQIGAR"),
        aa,
        0.5,
        0,
    )
    assert correct.sum() == 16
    assert correct[5:18].sum() == 12  # all but I (index 12)


def test_match_residues_substitution_of_different_mass_is_paired():
    # Reference TGEK, prediction TAEK: the masses before G and A are equal
    # (T), so the two pair although G and A differ by 14 Da. Casanovo, which
    # compares masses including the current residue, would leave G unpaired.
    correct, paired = _match_residues(list("TAEK"), list("TGEK"), AA, 0.5, 0.1)
    assert correct.tolist() == [True, False, True, True]
    assert paired == [0, 1, 2, 3]


def test_match_residues_first_residue_falls_back_to_prefix_pair():
    # Reference GAK, prediction AGK: the prefix pass pairs the first residues
    # (G with A, incorrect). The suffix pass pairs K and then the reference A
    # with the predicted G, and cannot reach the reference G, so G keeps its
    # prefix pair (the predicted A, unused by the suffix pass).
    correct, paired = _match_residues(list("AGK"), list("GAK"), AA, 0.5, 0)
    assert correct.tolist() == [False, False, True]
    assert paired == [0, 1, 2]


def test_match_residues_suffix_pass_starts_after_prefix_match():
    # Reference TAKEK, prediction TAKK: TAK is correct by prefix. The suffix
    # pass covers only reference EK and predicted K, so it cannot reuse the
    # predicted K at index 2.
    correct, paired = _match_residues(list("TAKK"), list("TAKEK"), AA, 0.5, 0)
    assert correct.tolist() == [True, True, True, False, True]
    assert paired == [0, 1, 2, None, 3]
    assert len({i for i in paired if i is not None}) == 4


def test_match_residues_keeps_correct_prefix_pairs_after_first_error():
    # Reference AGGSDE, prediction ANSDEW (N for GG, extra W). The prefix
    # pass falls back into step after N and pairs S, D, E correctly; the
    # suffix pass pairs E with W and never realigns. S, D, E must keep their
    # correct prefix pairs (reported in review of #57).
    correct, paired = _match_residues(list("ANSDEW"), list("AGGSDE"), AA, 0.5, 0)
    assert correct.tolist() == [True, False, False, True, True, True]
    assert paired == [0, 1, None, 2, 3, 4]


def test_match_residues_empty_prediction():
    correct, paired = _match_residues([], list("TAK"), AA, 0.5, 0)
    assert correct.tolist() == [False, False, False]
    assert paired == [None, None, None]


# ── mass_match_and_explode / cumulative_precision_coverage ───────────────────


@pytest.fixture
def tokenized_psms():
    return pl.DataFrame(
        {
            Constants.predicted_tokens: [list("TALK"), list("TAIK"), [], list("TK")],
            Constants.ground_truth_tokens: [
                list("TAIK"),
                list("TAIK"),
                list("GK"),
                list("TAK"),
            ],
            Constants.aa_scores_column: [
                [0.9, 0.8, 0.7, 0.6],
                [0.5, 0.4, 0.3],
                [],
                [0.2, 0.1],
            ],
            Constants.pep_score_column: [0.9, 0.5, -1.0, 0.2],
        }
    )


def test_mass_match_and_explode_one_row_per_reference_residue(tokenized_psms):
    result = mass_match_and_explode(tokenized_psms, 0.5, 0.0, None)
    assert result[Constants.ground_truth_tokens].to_list() == list("TAIKTAIKGKTAK")
    assert result["pc_is_correct"].to_list() == (
        [True, True, False, True] + [True] * 4 + [False, False] + [True, False, True]
    )


def test_mass_match_and_explode_scores(tokenized_psms):
    result = mass_match_and_explode(tokenized_psms, 0.5, 0.0, None)
    scores = result[Constants.aa_scores_column].to_list()
    assert scores[:4] == [0.9, 0.8, 0.7, 0.6]
    # Second PSM has 3 scores for 4 residues: every residue gets min_score.
    assert scores[4:8] == [Constants.min_score] * 4
    # Empty prediction: unpaired reference residues get min_score.
    assert scores[8:10] == [Constants.min_score] * 2
    # TK for TAK: A is unpaired.
    assert scores[10:] == [0.2, Constants.min_score, 0.1]
    assert result[Constants.predicted_tokens].to_list()[10:] == ["T", "-", "K"]


def test_cumulative_precision_coverage():
    df = pl.DataFrame({"s": [0.1, 0.9, 0.5], "pc_is_correct": [False, True, True]})
    result = cumulative_precision_coverage(df, "s")
    assert result["pc_precision"].to_list() == pytest.approx([1.0, 1.0, 2 / 3])
    assert result["pc_coverage"].to_list() == pytest.approx([1 / 3, 2 / 3, 1.0])


def test_get_prec_cov_df_aa_restrict_requires_aa_level(tokenized_psms):
    with pytest.raises(ValueError):
        get_prec_cov_df(ground_truth_df=tokenized_psms, aa_restrict="I,L")


def test_aa_match_prefix_identical_tokens_match_at_zero_threshold():
    # With ind_mass_threshold=0, identical tokens still match (I and L do not).
    matches, pep_match = _aa_match_prefix(list("PIK"), list("PIK"), AA, 0.5, 0.0)
    assert pep_match
    matches, pep_match = _aa_match_prefix(list("PLK"), list("PIK"), AA, 0.5, 0.0)
    assert not pep_match


def test_get_prec_cov_df_aa_level_unknown_token_raises():
    df = pl.DataFrame(
        {
            Constants.ground_truth_sequence_column: ["PEPK"],
            "mztab_sequence": ["PEPK"],
            Constants.pep_score_column: [0.9],
            Constants.aa_scores_column: ["0.9,0.8,0.7,0.6"],
        }
    )
    with pytest.raises(ValueError, match="missing from the residue map"):
        get_prec_cov_df(
            ground_truth_df=df, aa_level=True, residues_path=_residues_without_k()
        )


def _residues_without_k():
    import tempfile

    import yaml

    from casanovoutils.residues import get_residues

    residues = {k: v for k, v in get_residues().items() if k != "K"}
    path = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(residues, path)
    path.close()
    return path.name


def test_get_prec_cov_df_penalizes_skipped_spectra_by_default():
    df = pl.DataFrame(
        {
            Constants.ground_truth_sequence_column: ["PEPK", "GGK"],
            "mztab_sequence": ["PEPK", None],
            Constants.pep_score_column: [0.9, None],
            Constants.aa_scores_column: ["0.9,0.8,0.7,0.6", None],
        }
    )
    penalized = get_prec_cov_df(ground_truth_df=df)
    assert penalized.height == 2
    assert penalized[Constants.pep_score_column].to_list() == [0.9, -1.0]
    dropped = get_prec_cov_df(ground_truth_df=df, penalize_skipped_spectra=False)
    assert dropped.height == 1
    # Amino acid level: every residue of the skipped spectrum gets -1.
    aa = get_prec_cov_df(ground_truth_df=df, aa_level=True)
    assert aa.height == 7
    assert aa[Constants.aa_scores_column].to_list()[4:] == [-1.0] * 3


def test_get_prec_cov_df_rejects_duplicate_aa_restrict_before_loading():
    # The check runs before any data is loaded (none is given here), so a
    # typo stops the run at once rather than after residue matching.
    with pytest.raises(ValueError, match="more than once"):
        get_prec_cov_df(aa_level=True, aa_restrict="I,L,I")
