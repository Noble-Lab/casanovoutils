"""
Precision-coverage computation for peptide and amino acid evaluation.

Provides an end-to-end pipeline that takes predicted and ground truth PSM
DataFrames, judges predictions by prefix/suffix mass matching, and computes
cumulative precision-coverage (Prec-Cov) curves. Results can be exported as DataFrames
or rendered as matplotlib figures.

The main entry points are:

- :func:`get_prec_cov_df` — builds a precision-coverage DataFrame at either
  peptide or amino acid level.
- :func:`graph_prec_cov` — plots pre-computed precision-coverage DataFrames.
- :class:`GraphPrecCov` — stateful plot builder, intended for programmatic or
  CLI use via Fire.

The module is also executable as a CLI via ``python -m casanovoutils.prec_cov``
(or the installed ``casanovoutils`` entry point), exposing ``get_pc_df`` and
``graph_prec_cov`` as subcommands.
"""

import dataclasses
import logging
import pathlib
from os import PathLike
from typing import Optional

import fire
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import tqdm

from .constants import Constants
from .denovoutils import (
    DfPath,
    configure_logging,
    get_ground_truth_df,
    read_dataframe,
    tokenize_sequences,
    write_dataframe,
)
from .proforma import BRACKET
from .residues import get_residues
from .types import Commands


def average_precision(precision: np.ndarray) -> float:
    """
    Average precision: the mean precision over all coverage levels.

    ``precision`` is the cumulative precision at each rank, as in
    ``Constants.precision_column`` (predictions sorted by descending score).
    Coverage advances by the same step at every rank, so this mean is the
    area under the precision-coverage curve. (In information retrieval,
    "average precision" often means the mean precision at the ranks of the
    correct predictions only; this is the mean over all ranks.)

    Parameters
    ----------
    precision : np.ndarray
        Cumulative precision values, one per rank.

    Returns
    -------
    float
        The mean, or NaN if ``precision`` is empty.
    """
    precision = np.asarray(precision, dtype=float)
    return float(precision.mean()) if precision.size else float("nan")


def precision_at_coverage(precision: np.ndarray, coverage: float) -> float:
    """
    Precision of the top-scoring predictions at a given coverage.

    Returns the cumulative precision over the top ``ceil(coverage * n)``
    of the ``n`` ranked predictions (at least one).

    Parameters
    ----------
    precision : np.ndarray
        Cumulative precision values, one per rank, as in
        ``Constants.precision_column``.
    coverage : float
        Coverage level in (0, 1].

    Returns
    -------
    float
        The precision at that coverage, or NaN if ``precision`` is empty.
    """
    if not 0 < coverage <= 1:
        raise ValueError(f"coverage must be in (0, 1], not {coverage}")
    precision = np.asarray(precision, dtype=float)
    if not precision.size:
        return float("nan")
    # Smallest k with k / n >= coverage; the tolerance keeps, e.g., 0.07 * 100
    # (7.000000000000001 in floating point) at rank 7.
    k = max(int(np.ceil(coverage * precision.size - 1e-9)), 1)
    return float(precision[k - 1])


@dataclasses.dataclass
class GraphPrecCov:
    """
    Plot and compare peptide-level precision-coverage (Prec-Cov) curves.

    This class accumulates multiple datasets onto a single precision-coverage
    plot. For each dataset, predicted peptide correctness and scores are
    extracted via ``get_ground_truth()``, and a precision-coverage curve is
    computed using ``prec_cov()``. The average precision (the mean precision
    over all coverage levels; see :func:`average_precision`) is displayed in
    the legend.

    Designed for command-line use with Fire, multiple datasets can be added in
    a single process before saving or showing the figure.

    Parameters
    ----------
    fig_width : float, default=4.0
        Width of the matplotlib figure in inches.
    fig_height : float, default=4.0
        Height of the matplotlib figure in inches.
    fig_dpi : int, default=150
        Figure resolution in dots per inch.
    legend_border : bool, default=False
        Whether to draw a border around the legend frame.
    legend_location : str, default="lower left"
        Legend location string passed to ``matplotlib.axes.Axes.legend``.
    ax_x_label : str, default="Coverage"
        Label for the x-axis.
    ax_y_label : str, default="Precision"
        Label for the y-axis.
    ax_title : str, default=""
        Base title for the plot. "(Amino Acid)" is appended automatically.

    Notes
    -----
    Each call to ``add_peptides()`` adds a new curve to the same axes. Use
    ``clear()`` to reset the figure.

    All commands operate on the same instance, so state (the accumulated
    curves) is preserved.
    """

    fig_width: float = 4.0
    fig_height: float = 4.0
    fig_dpi: int = 150
    legend_border: bool = False
    legend_location: str = "lower left"
    ax_x_label: str = "Coverage"
    ax_y_label: str = "Precision"
    ax_title: str = ""

    def __post_init__(self):
        """Initialize an empty plot upon instantiation."""
        self.clear()

    def add_series(
        self,
        pc_df: pl.DataFrame,
        series_name: str,
        color: Optional[str] = None,
        linestyle: Optional[str] = None,
    ) -> None:
        """
        Add a precision-coverage curve for a single dataset to the plot.

        Extracts precision and coverage columns from ``pc_df``, computes the
        average precision (:func:`average_precision`), and plots the curve
        with ``series_name`` and the average precision in the legend label.

        Parameters
        ----------
        pc_df : pl.DataFrame
            A DataFrame containing ``Constants.precision_column`` and
            ``Constants.coverage_column`` columns, as produced by
            :func:`calc_precision_coverage`.
        series_name : str
            Display name for this dataset in the plot legend.
        color : str, optional
            Line color passed to ``matplotlib.axes.Axes.plot``. If ``None``
            (default), matplotlib's automatic color cycling is used.
        linestyle : str, optional
            Line style passed to ``matplotlib.axes.Axes.plot`` (e.g. ``"-"``,
            ``"--"``, ``":"``). If ``None`` (default), matplotlib's default
            solid line style is used.

        Returns
        -------
        None
        """
        precision = pc_df.get_column(Constants.precision_column).to_numpy()
        coverage = pc_df.get_column(Constants.coverage_column).to_numpy()
        ap = average_precision(precision)

        kwargs = {}
        if color is not None:
            kwargs["color"] = color
        if linestyle is not None:
            kwargs["linestyle"] = linestyle

        self.ax.plot(coverage, precision, label=f"{series_name} {ap:.4f}", **kwargs)
        self.ax.legend(loc="lower left")

    def clear(self) -> None:
        """
        Reset the figures and axes to blank precision-coverage plots.

        Creates two matplotlib figures + axes:
        1) amino-acid-level precision/coverage plot
        2) peptide-level precision/coverage plot

        Returns
        -------
        None
        """
        self.fig, self.ax = plt.subplots(
            figsize=(self.fig_width, self.fig_height),
            dpi=self.fig_dpi,
        )

        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.set_xlabel(self.ax_x_label)
        self.ax.set_ylabel(self.ax_y_label)
        self.ax.set_title(self.ax_title)

    def save(self, save_path: PathLike) -> None:
        """
        Save the current plot to a file.

        Parameters
        ----------
        save_path : PathLike
            Output file path. The file extension (e.g., .png, .pdf, .svg)
            determines the format written by matplotlib.

        Returns
        -------
        None
        """
        self.fig.tight_layout()
        self.fig.savefig(save_path)

    def show(self) -> None:
        """
        Display the current precision-coverage plot.

        Returns
        -------
        None
        """
        self.fig.show()


def _aa_match_prefix(
    peptide1: list[str],
    peptide2: list[str],
    aa_dict: dict[str, float],
    cum_mass_threshold: float,
    ind_mass_threshold: float,
) -> tuple[np.ndarray, bool]:
    """Match the longest mass-consistent prefix between two tokenized peptides.

    Walks both sequences simultaneously, advancing whichever side has the lower
    cumulative mass when the two sides fall out of sync, similar to the DeepNovo
    evaluation criterion.

    This differs from Casanovo's ``aa_match_prefix`` in how tokens absent from
    ``aa_dict`` are treated.  Casanovo gives them mass 0 and therefore lets any
    two unknown tokens match each other; here unknown tokens are never matched
    by mass.  Identical tokens always match, so ``ind_mass_threshold=0``
    requires an exact token match (e.g. I and L distinct).

    Parameters
    ----------
    peptide1, peptide2 : list[str]
        Tokenized amino acid sequences (one token per residue).
    aa_dict : dict[str, float]
        Mapping of token → monoisotopic mass (Da).  Unknown tokens map to 0.
    cum_mass_threshold : float
        Maximum allowed difference (Da) between cumulative masses at a matched
        position.
    ind_mass_threshold : float
        Maximum allowed mass difference (Da) between two individually matched
        residues.

    Returns
    -------
    aa_matches : np.ndarray of bool, length max(len(p1), len(p2))
        True at position i when the residues at that aligned position match.
    pep_match : bool
        True when every position matches (full-sequence match).
    """
    aa_matches = np.zeros(max(len(peptide1), len(peptide2)), dtype=bool)
    i1, i2, cum1, cum2 = 0, 0, 0.0, 0.0
    while i1 < len(peptide1) and i2 < len(peptide2):
        m1 = aa_dict.get(peptide1[i1], 0.0)
        m2 = aa_dict.get(peptide2[i2], 0.0)
        m1_known = peptide1[i1] in aa_dict
        m2_known = peptide2[i2] in aa_dict
        if abs((cum1 + m1) - (cum2 + m2)) < cum_mass_threshold:
            # Identical tokens match; different tokens match only if both are
            # known residues whose masses agree within ind_mass_threshold
            # (unknown tokens, mass defaulting to 0.0, must not match each
            # other). With ind_mass_threshold=0 only identical tokens match.
            aa_matches[max(i1, i2)] = peptide1[i1] == peptide2[i2] or (
                m1_known and m2_known and abs(m1 - m2) < ind_mass_threshold
            )
            i1, i2 = i1 + 1, i2 + 1
            cum1, cum2 = cum1 + m1, cum2 + m2
        elif cum2 + m2 > cum1 + m1:
            i1, cum1 = i1 + 1, cum1 + m1
        else:
            i2, cum2 = i2 + 1, cum2 + m2
    return aa_matches, bool(aa_matches.all())


def _aa_match_prefix_suffix(
    peptide1: list[str],
    peptide2: list[str],
    aa_dict: dict[str, float],
    cum_mass_threshold: float,
    ind_mass_threshold: float,
) -> tuple[np.ndarray, bool]:
    """Match the longest mass-consistent prefix **and** suffix between two peptides.

    Runs :func:`_aa_match_prefix` forward first; if the sequences do not fully
    match, a backward pass is run from the C-terminus down to the first
    unmatched position, and the results are merged.
    """
    aa_matches, pep_match = _aa_match_prefix(
        peptide1, peptide2, aa_dict, cum_mass_threshold, ind_mass_threshold
    )
    if pep_match:
        return aa_matches, pep_match
    # Backward pass from C-terminus to first unmatched position.
    i_stop = int(np.argwhere(~aa_matches)[0, 0])
    i1, i2, cum1, cum2 = len(peptide1) - 1, len(peptide2) - 1, 0.0, 0.0
    while i1 >= i_stop and i2 >= i_stop:
        m1 = aa_dict.get(peptide1[i1], 0.0)
        m2 = aa_dict.get(peptide2[i2], 0.0)
        m1_known = peptide1[i1] in aa_dict
        m2_known = peptide2[i2] in aa_dict
        if abs((cum1 + m1) - (cum2 + m2)) < cum_mass_threshold:
            aa_matches[max(i1, i2)] = peptide1[i1] == peptide2[i2] or (
                m1_known and m2_known and abs(m1 - m2) < ind_mass_threshold
            )
            i1, i2 = i1 - 1, i2 - 1
            cum1, cum2 = cum1 + m1, cum2 + m2
        elif cum2 + m2 > cum1 + m1:
            i1, cum1 = i1 - 1, cum1 + m1
        else:
            i2, cum2 = i2 - 1, cum2 + m2
    return aa_matches, bool(aa_matches.all())


def _aa_match_batch(
    peptides1: list,
    peptides2: list,
    aa_dict: dict[str, float],
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
) -> tuple[list[tuple[np.ndarray, bool]], int, int]:
    """Apply mass-based matching to a batch of predicted/ground-truth pairs.

    Mirrors the ``aa_match_batch`` function from Casanovo without depending on
    that package.  Each element is a list of residue tokens from
    :func:`.denovoutils.tokenize_sequences`, or a string holding a single
    token.  A string counts as one token and is not split, so
    ``"M[Oxidation]"`` stays intact.

    Parameters
    ----------
    peptides1, peptides2 : list
        Parallel iterables of peptide sequences, each a list[str] or one
        token as str.
    aa_dict : dict[str, float]
        Residue mass dictionary from :func:`.residues.get_residues`.
    cum_mass_threshold : float
        Cumulative-mass tolerance (Da), default 0.5.
    ind_mass_threshold : float
        Per-residue mass tolerance (Da), default 0.1.

    Returns
    -------
    aa_matches_batch : list[tuple[np.ndarray, bool]]
        Per-pair match arrays and peptide-level booleans.
    n_aa1, n_aa2 : int
        Total residue counts across all sequences in each list.
    """
    results: list[tuple[np.ndarray, bool]] = []
    n_aa1, n_aa2 = 0, 0
    for p1, p2 in zip(peptides1, peptides2, strict=True):
        # A string is one exploded residue, not a sequence. Splitting it on
        # uppercase letters would turn "M[Oxidation]" into "M[" and "Oxidation]".
        if isinstance(p1, str):
            p1 = [p1] if p1 else []
        if isinstance(p2, str):
            p2 = [p2] if p2 else []
        if not p1 and not p2:
            results.append((np.empty(0, dtype=bool), False))
            continue
        if not p1 or not p2:
            stub = p1 if p2 is None or len(p2) == 0 else p2
            results.append((np.zeros(len(stub), dtype=bool), False))
            n_aa1 += len(p1) if p1 else 0
            n_aa2 += len(p2) if p2 else 0
            continue
        n_aa1 += len(p1)
        n_aa2 += len(p2)
        results.append(
            _aa_match_prefix_suffix(
                p1, p2, aa_dict, cum_mass_threshold, ind_mass_threshold
            )
        )
    return results, n_aa1, n_aa2


def _add_fused_token_masses(
    aa_dict: dict[str, float], tokens: set[str]
) -> dict[str, float]:
    """Add masses for fused N-terminal tokens to a residue mass table.

    Casanovo folds the N-terminal modification's score into the first
    residue, so tokenization fuses them too (``"[Carbamyl]-L"``). Each such
    token in ``tokens`` whose two halves are in ``aa_dict`` gets their summed
    mass.

    Parameters
    ----------
    aa_dict : dict[str, float]
        Residue mass table; not modified.
    tokens : set[str]
        Tokens that occur in the sequences.

    Returns
    -------
    dict[str, float]
        A copy of ``aa_dict`` with the fused tokens added.
    """
    aa_dict = dict(aa_dict)
    for token in tokens - aa_dict.keys():
        head, sep, residue = token.partition("]-")
        if sep and head + sep in aa_dict and residue in aa_dict:
            aa_dict[token] = aa_dict[head + sep] + aa_dict[residue]
    return aa_dict


def _residue_mass_table(
    pc_df: pl.DataFrame, residues_path: Optional[PathLike]
) -> dict[str, float]:
    """Residue masses for every token in the tokenized PSMs.

    Loads the residue table, adds fused N-terminal tokens
    (:func:`_add_fused_token_masses`), and checks that every predicted and
    ground truth token has a mass.

    Parameters
    ----------
    pc_df : pl.DataFrame
        PSMs with ``Constants.predicted_tokens`` and
        ``Constants.ground_truth_tokens`` columns holding token lists (or one
        token per row as a string).
    residues_path : PathLike, optional
        Residue mass YAML; the bundled one if ``None``.

    Returns
    -------
    dict[str, float]
        Token -> mass.

    Raises
    ------
    ValueError
        If any token is missing from the residue map.
    """
    pred_tokens = pc_df.get_column(Constants.predicted_tokens).to_list()
    truth_tokens = pc_df.get_column(Constants.ground_truth_tokens).to_list()
    seen = {
        t
        for row in pred_tokens + truth_tokens
        for t in ([row] if isinstance(row, str) else (row or []))
    }
    aa_dict = _add_fused_token_masses(get_residues(residues_path), seen)

    unknown = seen - aa_dict.keys() - {"-", ""}
    if unknown:
        id_col = Constants.get_spectrum_id_column(pc_df)
        if pc_df.schema[Constants.predicted_tokens] == pl.String:
            # One token per row.
            bad = pc_df.filter(
                pl.col(Constants.predicted_tokens).is_in(unknown)
                | pl.col(Constants.ground_truth_tokens).is_in(unknown)
            )
        else:
            bad = pc_df.filter(
                pl.col(Constants.predicted_tokens)
                .list.eval(pl.element().is_in(unknown))
                .list.any()
                | pl.col(Constants.ground_truth_tokens)
                .list.eval(pl.element().is_in(unknown))
                .list.any()
            )
        where = f"{id_col}={bad[id_col][0]}" if id_col else f"row {bad.height}"
        raise ValueError(
            f"{bad.height} spectra contain tokens missing from the residue map "
            f"({sorted(unknown)}); first at {where}. Add them to the file passed "
            "with --residues_path."
        )
    return aa_dict


def _walk_pairs(
    pred_idx: list[int],
    gt_idx: list[int],
    pred_mass: list[float],
    gt_mass: list[float],
    cum_mass_threshold: float,
) -> dict[int, int]:
    """Pair residues by walking two index sequences in step.

    At each step the current predicted and ground truth residues are paired
    if the masses of the residues already walked past on each side (not
    counting the current ones) differ by less than ``cum_mass_threshold``.
    Otherwise the side with the smaller walked mass advances alone, leaving
    its current residue unpaired.

    Parameters
    ----------
    pred_idx, gt_idx : list[int]
        Residue indices in walking order (ascending for the prefix pass,
        descending for the suffix pass).
    pred_mass, gt_mass : list[float]
        Residue masses, indexed by residue index.
    cum_mass_threshold : float
        Prefix/suffix mass tolerance (Da).

    Returns
    -------
    dict[int, int]
        Ground truth index -> paired predicted index.
    """
    pairs: dict[int, int] = {}
    a = b = 0
    cum1 = cum2 = 0.0
    while a < len(pred_idx) and b < len(gt_idx):
        i1, i2 = pred_idx[a], gt_idx[b]
        if abs(cum1 - cum2) < cum_mass_threshold:
            pairs[i2] = i1
            cum1, cum2 = cum1 + pred_mass[i1], cum2 + gt_mass[i2]
            a, b = a + 1, b + 1
        elif cum1 < cum2:
            cum1, a = cum1 + pred_mass[i1], a + 1
        else:
            cum2, b = cum2 + gt_mass[i2], b + 1
    return pairs


def _match_residues(
    predicted: list[str],
    ground_truth: list[str],
    aa_dict: dict[str, float],
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
) -> tuple[np.ndarray, list[Optional[int]]]:
    """Pair each ground truth residue with at most one predicted residue.

    Two residues are paired when the masses of the residues *preceding* them
    (the prefix pass) or *following* them (the suffix pass) differ by less
    than ``cum_mass_threshold``. A ground truth residue is correct when its
    paired predicted residue is the same token or, if
    ``ind_mass_threshold > 0``, a known residue whose mass differs by less
    than ``ind_mass_threshold``.

    The passes follow Casanovo's order:

    1. The prefix pass walks both whole sequences from the N-terminus
       (:func:`_walk_pairs`).
    2. Let ``k`` be the first ground truth residue that the prefix pass does
       not pair correctly. Residues before ``k`` keep their prefix pairs. If
       there is no such residue, matching is done.
    3. The suffix pass walks from the C-terminus over the ground truth
       residues from ``k`` on and the predicted residues after the one paired
       with residue ``k - 1``.
    4. Each ground truth residue from ``k`` on takes, in this order of
       preference, a correct prefix pair, a correct suffix pair, an
       incorrect suffix pair, or an incorrect prefix pair, skipping any
       predicted residue already taken. So a residue counts as correct if
       either pass pairs it correctly, as in Casanovo (e.g. after a
       compensating substitution the prefix pass falls back into step).

    Each predicted residue is paired with at most one ground truth
    residue. Unlike Casanovo, which compares masses *including* the current
    residues, a substituted residue of a different mass is still paired (and
    incorrect), so it keeps the predicted residue's score.

    Parameters
    ----------
    predicted, ground_truth : list[str]
        Tokenized sequences.
    aa_dict : dict[str, float]
        Residue masses, including any fused N-terminal tokens (see
        :func:`_residue_mass_table`). Unknown tokens count as mass 0 and match
        only an identical token.
    cum_mass_threshold : float
        Prefix/suffix mass tolerance (Da). Default 0.5.
    ind_mass_threshold : float
        Residue mass tolerance (Da) for different tokens to match. Default
        0.1; 0 requires the same token.

    Returns
    -------
    correct : np.ndarray of bool, length ``len(ground_truth)``
        Whether each ground truth residue is correctly predicted.
    paired : list of int or None, length ``len(ground_truth)``
        Index of the predicted residue paired with each ground truth residue,
        or ``None`` if it is not paired.
    """
    n_pred, n_gt = len(predicted), len(ground_truth)
    pred_mass = [aa_dict.get(t) or 0.0 for t in predicted]
    gt_mass = [aa_dict.get(t) or 0.0 for t in ground_truth]

    def is_match(i: int, j: int) -> bool:
        if predicted[i] == ground_truth[j]:
            return True
        return (
            predicted[i] in aa_dict
            and ground_truth[j] in aa_dict
            and abs(pred_mass[i] - gt_mass[j]) < ind_mass_threshold
        )

    prefix = _walk_pairs(
        list(range(n_pred)), list(range(n_gt)), pred_mass, gt_mass, cum_mass_threshold
    )
    k = next(
        (j for j in range(n_gt) if j not in prefix or not is_match(prefix[j], j)),
        None,
    )
    paired: list[Optional[int]] = [None] * n_gt
    if k is None:
        for j, i in prefix.items():
            paired[j] = i
    else:
        for j in range(k):
            paired[j] = prefix[j]
        first_pred = prefix[k - 1] + 1 if k > 0 else 0
        suffix = _walk_pairs(
            list(range(n_pred - 1, first_pred - 1, -1)),
            list(range(n_gt - 1, k - 1, -1)),
            pred_mass,
            gt_mass,
            cum_mass_threshold,
        )
        used = set(paired[:k])

        def assign(j: int, i: Optional[int]) -> None:
            if i is not None and paired[j] is None and i not in used:
                paired[j] = i
                used.add(i)

        rest = range(k, n_gt)
        # Correct pairs first, prefix before suffix; then incorrect ones,
        # suffix before prefix. A predicted residue is used at most once.
        for j in rest:
            if j in prefix and is_match(prefix[j], j):
                assign(j, prefix[j])
        for j in rest:
            if j in suffix and is_match(suffix[j], j):
                assign(j, suffix[j])
        for j in rest:
            assign(j, suffix.get(j))
            assign(j, prefix.get(j))

    correct = np.array(
        [i is not None and is_match(i, j) for j, i in enumerate(paired)], dtype=bool
    )
    return correct, paired


def mass_match_and_explode(
    df: pl.DataFrame,
    cum_mass_threshold: float,
    ind_mass_threshold: float,
    residues_path: Optional[PathLike],
    gap: str = "-",
) -> pl.DataFrame:
    """
    Judge each ground truth residue by prefix/suffix mass matching, one row each.

    Applies :func:`_match_residues` to every PSM and explodes to one row per
    ground truth residue, with its correctness (``"pc_is_correct"``), the
    paired predicted residue in ``Constants.predicted_tokens`` (``gap`` if
    none), and that predicted residue's score in
    ``Constants.aa_scores_column``. ``Constants.aa_idx_column`` holds each
    row's 0-based position in the ground truth sequence; it is not the
    paired predicted residue's position. A ground truth residue with no paired
    predicted residue gets ``Constants.min_score`` and is incorrect, as is
    every residue of a PSM with no prediction. PSMs whose number of
    per-residue scores differs from the number of predicted tokens get
    ``Constants.min_score`` for every residue.

    Parameters
    ----------
    df : pl.DataFrame
        Tokenized PSMs with parsed per-residue scores.
    cum_mass_threshold, ind_mass_threshold : float
        Passed to :func:`_match_residues`.
    residues_path : PathLike, optional
        Residue mass YAML; the bundled one if ``None``.
    gap : str, optional
        Marker for "no paired predicted residue". Default ``"-"``.

    Returns
    -------
    pl.DataFrame
        One row per ground truth residue.
    """
    aa_dict = _residue_mass_table(df, residues_path)
    correct_col, pred_col, score_col = [], [], []
    n_score_mismatch = 0
    rows = df.select(
        Constants.predicted_tokens,
        Constants.ground_truth_tokens,
        Constants.aa_scores_column,
    ).iter_rows()
    for pred, truth, scores in tqdm.tqdm(rows, desc="Matching residues", total=len(df)):
        pred = list(pred or [])
        truth = list(truth or [])
        correct, paired = _match_residues(
            pred, truth, aa_dict, cum_mass_threshold, ind_mass_threshold
        )
        scores = list(scores or [])
        if len(scores) != len(pred):
            if pred:
                n_score_mismatch += 1
            scores = [Constants.min_score] * len(pred)
        correct_col.append(correct.tolist())
        pred_col.append([gap if k is None else pred[k] for k in paired])
        score_col.append(
            [Constants.min_score if k is None else scores[k] for k in paired]
        )
    if n_score_mismatch:
        logging.warning(
            "%d predictions had a per-residue score count different from their "
            "token count; their residues get score %s",
            n_score_mismatch,
            Constants.min_score,
        )
    df = df.with_columns(
        pl.Series(Constants.predicted_tokens, pred_col, dtype=pl.List(pl.String)),
        pl.Series(Constants.aa_scores_column, score_col, dtype=pl.List(pl.Float64)),
        pl.Series("pc_is_correct", correct_col, dtype=pl.List(pl.Boolean)),
        pl.col(Constants.ground_truth_tokens)
        .list.len()
        .map_elements(lambda n: list(range(n)), return_dtype=pl.List(pl.Int64))
        .alias(Constants.aa_idx_column),
    )
    df = df.explode(
        [
            Constants.predicted_tokens,
            Constants.ground_truth_tokens,
            Constants.aa_scores_column,
            "pc_is_correct",
            Constants.aa_idx_column,
        ]
    ).filter(pl.col(Constants.ground_truth_tokens).is_not_null())
    logging.info("Exploded to %d ground truth residues", len(df))
    return df


def cumulative_precision_coverage(pc_df: pl.DataFrame, score_col: str) -> pl.DataFrame:
    """
    Sort by score and add cumulative precision and coverage columns.

    Requires a boolean ``"pc_is_correct"`` column.

    Parameters
    ----------
    pc_df : pl.DataFrame
        DataFrame with ``score_col`` and ``"pc_is_correct"``.
    score_col : str
        Column to sort by, descending.

    Returns
    -------
    pl.DataFrame
        The sorted DataFrame with ``"pc_precision"`` and ``"pc_coverage"``.
    """
    pc_df = pc_df.sort(score_col, descending=True, maintain_order=True)
    is_correct = pc_df.get_column("pc_is_correct").to_numpy()
    if len(is_correct) == 0:
        logging.warning("No predictions to evaluate")
        return pc_df.with_columns(
            pl.lit(None).alias("pc_precision"), pl.lit(None).alias("pc_coverage")
        )
    logging.info(
        "Correctness: %d / %d (%.1f%%)",
        is_correct.sum(),
        len(is_correct),
        100 * is_correct.sum() / len(is_correct),
    )
    ranks = np.arange(1, len(is_correct) + 1)
    return pc_df.with_columns(
        pl.Series("pc_precision", np.cumsum(is_correct) / ranks),
        pl.Series("pc_coverage", ranks / ranks[-1]),
    )


def calc_precision_coverage(
    pc_df: pl.DataFrame,
    score_col: str,
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
    residues_path: Optional[PathLike] = None,
) -> pl.DataFrame:
    """
    Compute cumulative precision and coverage curves sorted by score.

    Sorts the DataFrame by ``score_col`` in descending order, determines
    peptide correctness using mass-based matching (so mass-equivalent residues
    such as I and L are treated as identical), then calculates cumulative
    precision and coverage at each rank threshold.

    Parameters
    ----------
    pc_df : pl.DataFrame
        Input DataFrame containing predicted and ground truth sequence columns
        and a score column.
    score_col : str
        Name of the column to sort by. Typically either the peptide-level
        score column or the per-amino-acid score column depending on whether
        evaluation is at peptide or amino acid level.
    cum_mass_threshold : float
        Maximum cumulative mass difference (Da) allowed when aligning two
        sequences.  Default 0.5 Da.
    ind_mass_threshold : float
        Maximum per-residue mass difference (Da) for a position to be counted
        as a match.  Default 0.1 Da.
    residues_path : PathLike, optional
        Path to a residue mass YAML file.  If ``None``, the bundled
        ``residues.yaml`` is used.

    Returns
    -------
    pl.DataFrame
        The input DataFrame sorted by ``score_col`` with three additional
        columns: ``"pc_is_correct"`` (bool), ``"pc_precision"`` (float),
        and ``"pc_coverage"`` (float).

    Raises
    ------
    ValueError
        If any token in the predicted or ground truth sequences is missing from
        the residue map (see :func:`_residue_mass_table`).
    """
    logging.debug("Computing precision-coverage using score column '%s'", score_col)

    pc_df = pc_df.sort(score_col, descending=True)

    aa_dict = _residue_mass_table(pc_df, residues_path)
    pred_tokens = pc_df.get_column(Constants.predicted_tokens).to_list()
    truth_tokens = pc_df.get_column(Constants.ground_truth_tokens).to_list()
    batch, _, _ = _aa_match_batch(
        pred_tokens, truth_tokens, aa_dict, cum_mass_threshold, ind_mass_threshold
    )
    pep_matches = np.array([m[1] for m in batch], dtype=bool)
    pc_df = pc_df.with_columns(pl.Series("pc_is_correct", pep_matches))

    is_correct = pc_df.get_column("pc_is_correct").to_numpy()

    if len(is_correct) == 0:
        logging.warning("No correct predictions found")
        return pc_df.with_columns(
            pl.lit(None).alias("pc_precision"),
            pl.lit(None).alias("pc_coverage"),
        )

    n_correct = is_correct.sum()
    logging.info(
        "Correctness: %d / %d (%.1f%%)",
        n_correct,
        len(is_correct),
        100 * n_correct / len(is_correct),
    )

    total_coverage = np.arange(1, len(is_correct) + 1)
    total_precision = np.cumsum(is_correct)
    precision = total_precision / total_coverage
    coverage = total_coverage / total_coverage[-1]

    logging.debug(
        "Precision-coverage curve: precision at full coverage = %.3f", precision[-1]
    )

    pc_df = pc_df.with_columns(
        pl.Series("pc_precision", precision), pl.Series("pc_coverage", coverage)
    )

    return pc_df


def load_ground_truth_df(
    ground_truth_df: Optional[DfPath],
    mgf_df: Optional[DfPath],
    mztab_df: Optional[DfPath],
) -> pl.DataFrame:
    """
    Load or construct a ground truth PSM DataFrame.

    If ``ground_truth_df`` is provided, it is loaded via :func:`read_dataframe`.
    Otherwise, the ground truth is constructed from the provided MGF and mzTab
    files via :func:`get_ground_truth_df`.

    Parameters
    ----------
    ground_truth_df : DfPath, optional
        Path to or an already-loaded ground truth DataFrame.
    mgf_df : DfPath, optional
        Path to or an already-loaded MGF PSM DataFrame. Required when
        ``ground_truth_df`` is ``None``.
    mztab_df : DfPath, optional
        Path to or an already-loaded mzTab DataFrame. Required when
        ``ground_truth_df`` is ``None``.

    Returns
    -------
    pl.DataFrame
        The loaded or constructed ground truth DataFrame.

    Raises
    ------
    ValueError
        If ``ground_truth_df`` is ``None`` and either ``mgf_df`` or
        ``mztab_df`` is also ``None``.
    """
    if ground_truth_df is None and (mgf_df is None or mztab_df is None):
        raise ValueError(
            "--mgf_df and --mztab_df must be provided if --ground_truth_df is not"
            " provided."
        )

    if ground_truth_df is not None:
        logging.info("Loading ground truth DataFrame from provided source")
        result = read_dataframe(ground_truth_df)
        logging.info("Loaded ground truth DataFrame with %d rows", len(result))
        return result

    logging.info("Constructing ground truth DataFrame from MGF and mzTab sources")
    result = get_ground_truth_df(mgf_df, mztab_df)
    logging.info("Constructed ground truth DataFrame with %d rows", len(result))
    return result


def fill_null_columns(df: pl.DataFrame, pred_col: str) -> pl.DataFrame:
    """
    Replace null values in score and sequence columns with safe defaults.

    Fills nulls in the predicted sequence column and the per-amino-acid scores
    column with empty strings, and nulls in the peptide score column with
    ``-1.0``.

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame containing the columns to fill.
    pred_col : str
        Name of the predicted sequence column.

    Returns
    -------
    pl.DataFrame
        The DataFrame with null values replaced.
    """
    n_null_pred = df[pred_col].null_count()
    n_null_aa = df[Constants.aa_scores_column].null_count()
    n_null_pep = df[Constants.pep_score_column].null_count()

    if any(n > 0 for n in [n_null_pred, n_null_aa, n_null_pep]):
        logging.debug(
            "Filling nulls — %s: %d, %s: %d, %s: %d",
            pred_col,
            n_null_pred,
            Constants.aa_scores_column,
            n_null_aa,
            Constants.pep_score_column,
            n_null_pep,
        )

    return df.with_columns(
        pl.col([pred_col, Constants.aa_scores_column]).fill_null("")
    ).with_columns(pl.col(Constants.pep_score_column).fill_null(-1.0))


def handle_skipped_spectra(
    df: pl.DataFrame, pred_col: str, penalize: bool
) -> pl.DataFrame:
    """
    Drop or keep ground truth spectra that have no prediction.

    A spectrum has no prediction when its predicted sequence is null (it
    has no row in the mzTab file: Casanovo skipped it) or empty (as after
    :func:`fill_null_columns`).

    Parameters
    ----------
    df : pl.DataFrame
        Ground truth DataFrame left-joined with the predictions.
    pred_col : str
        Name of the predicted sequence column.
    penalize : bool
        If ``False``, drop spectra with no prediction. If ``True``, keep them;
        :func:`fill_null_columns` then gives them a score of -1 and an empty
        prediction.

    Returns
    -------
    pl.DataFrame
        The DataFrame, with skipped spectra dropped unless ``penalize``.
    """
    has_prediction = pl.col(pred_col).fill_null("") != ""
    n_skipped = len(df) - df.select(has_prediction.sum()).item()
    if penalize:
        logging.info(
            "Spectra with no prediction: %d of %d, kept with score -1",
            n_skipped,
            len(df),
        )
        return df
    logging.info("Spectra with no prediction: %d of %d, dropped", n_skipped, len(df))
    return df.filter(has_prediction)


def tokenize_and_parse_scores(
    df: pl.DataFrame,
    pred_col: str,
    residues_path: Optional[PathLike],
    replace_isoleucine_with_leucine: bool,
) -> pl.DataFrame:
    """
    Tokenize predicted and ground truth sequences and parse per-AA score strings.

    Applies :func:`tokenize_sequences` to both the ground truth and predicted
    sequence columns, then parses the comma-separated per-amino-acid score
    strings in the aa scores column into lists of floats.

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame containing sequence and score columns.
    pred_col : str
        Name of the predicted sequence column.
    residues_path : PathLike, optional
        Path to a residue mass YAML file. If ``None``, the bundled
        ``residues.yaml`` is used.
    replace_isoleucine_with_leucine : bool
        If ``True``, isoleucine (I) is replaced with leucine (L) during
        tokenization, treating them as equivalent.

    Returns
    -------
    pl.DataFrame
        The DataFrame with added token columns and the aa scores column
        converted from comma-separated strings to lists of floats.
    """
    logging.info(
        "Tokenizing sequences (replace_isoleucine_with_leucine=%s)",
        replace_isoleucine_with_leucine,
    )
    logging.debug(
        "Tokenizing ground truth column '%s'", Constants.ground_truth_sequence_column
    )
    df = tokenize_sequences(
        df,
        seq_column=Constants.ground_truth_sequence_column,
        residues_path=residues_path,
        replace_isoleucine_with_leucine=replace_isoleucine_with_leucine,
    )

    logging.debug("Tokenizing predicted column '%s'", pred_col)
    df = tokenize_sequences(
        df,
        seq_column=pred_col,
        residues_path=residues_path,
        replace_isoleucine_with_leucine=replace_isoleucine_with_leucine,
    )

    logging.debug(
        "Parsing per-amino-acid score strings in column '%s'",
        Constants.aa_scores_column,
    )
    aa_score_fun = lambda x: [] if x == "" else [float(c) for c in x.split(",")]
    return df.with_columns(
        pl.col(Constants.aa_scores_column).map_elements(
            aa_score_fun, return_dtype=pl.List(pl.Float64)
        )
    )


# Leading N-terminal modification(s) ("[Acetyl]-") then the residue letter;
# anything after the letter (e.g. "[Oxidation]") is its modification.
_BASE_RESIDUE_PATTERN = rf"^(?:{BRACKET}-?)*([A-Za-z])"


def _parse_aa_restrict(
    aa_restrict: str | list[str] | tuple[str, ...],
) -> list[str]:
    """Split and check an ``aa_restrict`` value.

    Raises
    ------
    ValueError
        If it names no token, or names a token more than once.
    """
    if isinstance(aa_restrict, str):
        aa_restrict = aa_restrict.split(",")
    keep = [t.strip() for t in aa_restrict if t.strip()]
    if not keep:
        raise ValueError("aa_restrict must name at least one token")
    repeated = sorted({t for t in keep if keep.count(t) > 1})
    if repeated:
        raise ValueError(f"aa_restrict lists a token more than once: {repeated}")
    return keep


def restrict_aa_positions(
    df: pl.DataFrame,
    aa_restrict: Optional[str | list[str] | tuple[str, ...]],
) -> pl.DataFrame:
    """
    Keep only ground truth residues of the given types.

    A requested single-letter residue keeps every form of it, unmodified or
    modified: ``"M"`` keeps ``"M"`` and ``"M[Oxidation]"``, ``"C"`` keeps
    ``"C[Carbamidomethyl]"``, and ``"L"`` keeps a residue with a fused
    N-terminal modification such as ``"[Acetyl]-L"``. Any other requested
    token (e.g. ``"M[Oxidation]"``) keeps only that exact token.

    The filter sees tokens after tokenization, so when isoleucine is
    replaced with leucine every I is already L. A warning is logged for each
    requested token that matches no ground truth residue.

    Parameters
    ----------
    df : pl.DataFrame
        Output of :func:`mass_match_and_explode`: one row per ground truth
        residue.
    aa_restrict : str or list of str, optional
        Residues to keep, as a list or a comma-separated string, each named
        once. If ``None``, the DataFrame is returned unchanged.

    Returns
    -------
    pl.DataFrame
        The filtered DataFrame.

    Raises
    ------
    ValueError
        If ``aa_restrict`` names no token, or names a token more than once.
    """
    if aa_restrict is None:
        return df
    keep = _parse_aa_restrict(aa_restrict)
    token = pl.col(Constants.ground_truth_tokens)
    base = token.str.extract(_BASE_RESIDUE_PATTERN, 1)
    hits = {
        t: (base == t) if len(t) == 1 and t.isalpha() else (token == t) for t in keep
    }
    counts = df.select(
        **{f"n{k}": h.fill_null(False).sum() for k, h in enumerate(hits.values())}
    ).row(0)
    for t, n in zip(keep, counts):
        if n == 0:
            hint = (
                " (with replace_isoleucine_with_leucine, I is converted to L "
                "before this filter)"
                if t == "I"
                else ""
            )
            logging.warning(
                "aa_restrict: no ground truth residue matches %r%s", t, hint
            )
    n_before = len(df)
    df = df.filter(pl.any_horizontal(*hits.values()).fill_null(False))
    logging.info(
        "Restricted to ground truth residues %s: %d of %d residues",
        ",".join(keep),
        len(df),
        n_before,
    )
    return df


def get_prec_cov_df(
    ground_truth_df: Optional[DfPath] = None,
    mgf_df: Optional[DfPath] = None,
    mztab_df: Optional[DfPath] = None,
    residues_path: Optional[DfPath] = None,
    replace_isoleucine_with_leucine: bool = True,
    aa_level: bool = False,
    out_path: Optional[PathLike] = None,
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
    aa_restrict: Optional[str | list[str] | tuple[str, ...]] = None,
    penalize_skipped_spectra: bool = True,
) -> pl.DataFrame:
    """
    Build a precision-coverage DataFrame from predicted and ground truth PSMs.

    Loads or constructs a ground truth DataFrame, tokenizes both predicted and
    ground truth sequences, parses per-amino-acid scores, and computes
    precision-coverage metrics. When ``aa_level`` is ``True``, each ground
    truth amino acid is judged by prefix/suffix mass matching and the
    result has one row per ground truth amino acid rather than per peptide.

    Parameters
    ----------
    ground_truth_df : DfPath, optional
        Path to or an already-loaded ground truth DataFrame. If ``None``,
        both ``mgf_df`` and ``mztab_df`` must be provided and the ground
        truth DataFrame will be constructed via :func:`get_ground_truth_df`.
    mgf_df : DfPath, optional
        Path to or an already-loaded MGF PSM DataFrame. Required when
        ``ground_truth_df`` is ``None``.
    mztab_df : DfPath, optional
        Path to or an already-loaded mzTab DataFrame. Required when
        ``ground_truth_df`` is ``None``.
    residues_path : DfPath, optional
        Path to a residue mass YAML file passed through to
        :func:`tokenize_sequences`. If ``None``, the bundled
        ``residues.yaml`` is used.
    replace_isoleucine_with_leucine : bool, optional
        If ``True`` (default), isoleucine (I) is replaced with leucine (L)
        during tokenization, treating them as equivalent.
    aa_level : bool, optional
        If ``True``, evaluate each ground truth amino acid instead of each
        peptide. Each ground truth residue is paired with at most one
        predicted residue: two residues pair when the masses of the residues
        preceding them (or following them) differ by less than
        ``cum_mass_threshold`` (see :func:`_match_residues`). A ground truth
        residue is correct if its paired predicted residue matches it. Each residue is ranked by the score of its
        paired predicted residue; an unpaired residue gets
        ``Constants.min_score`` and is incorrect. If ``False`` (default),
        each peptide is evaluated, ranked by peptide score, and is correct
        if all its residues are.
    out_path : PathLike, optional
        If provided, the resulting DataFrame is written to this path before
        being returned. The format is inferred from the file extension.
    cum_mass_threshold : float, optional
        Maximum cumulative mass difference (Da) allowed when aligning two
        sequences for correctness. Defaults to 0.5.
    ind_mass_threshold : float, optional
        Maximum mass difference (Da) for two different residues to count as
        a match. Defaults to 0.1, under which isobaric residues (I and L)
        and near-isobaric ones (K and Q) match. Set to 0 to require an exact
        token match, e.g. to evaluate I and L as distinct (together with
        ``replace_isoleucine_with_leucine=False``).
    aa_restrict : str or list of str, optional
        Amino acid level only. If given, keep only ground truth residues of
        these types (a list, or a comma-separated string such as ``"I,L"``)
        before computing precision and coverage. A single-letter residue
        also keeps its modified forms, including those with a fused
        N-terminal modification (``"L"`` keeps ``"[Acetyl]-L"``; see
        :func:`restrict_aa_positions`). The filter is applied after
        tokenization, so with ``replace_isoleucine_with_leucine=True`` every
        I is already L. A requested token matching no ground truth residue
        logs a warning.
    penalize_skipped_spectra : bool, optional
        How to treat ground truth spectra with no prediction (spectra that
        Casanovo skipped, e.g. because they had too few peaks, or for which
        it found no valid peptide). If ``True`` (default), they are kept
        with a prediction score of -1 and an empty prediction, so they rank
        last, count as incorrect (at the amino acid level, every residue of
        such a spectrum does), and coverage is relative to all ground truth
        spectra. If ``False``, they are dropped, so coverage is relative to
        the predicted spectra.

    Returns
    -------
    pl.DataFrame
        A DataFrame with precision and coverage metrics. At peptide level,
        each row is one PSM; at amino acid level (``aa_level=True``), each
        row is one ground truth amino acid.

    Raises
    ------
    ValueError
        If ``ground_truth_df`` is ``None`` and either ``mgf_df`` or
        ``mztab_df`` is also ``None``.
    """
    logging.info(
        "Building precision-coverage DataFrame (aa_level=%s)",
        aa_level,
    )

    if not aa_level and aa_restrict is not None:
        raise ValueError("aa_restrict requires aa_level=True")
    if aa_restrict is not None:
        _parse_aa_restrict(aa_restrict)  # Fail before the slow matching step.

    pc_df = load_ground_truth_df(ground_truth_df, mgf_df, mztab_df)

    pred_col = Constants.get_pred_sequence_column(pc_df)
    logging.debug("Using predicted sequence column '%s'", pred_col)

    aa_col = Constants.get_aa_scores_column(pc_df)
    if aa_col != Constants.aa_scores_column:
        logging.debug(
            "Renaming aa scores column '%s' -> '%s'", aa_col, Constants.aa_scores_column
        )
        if Constants.aa_scores_column in pc_df.columns:
            pc_df = pc_df.drop(Constants.aa_scores_column)
        pc_df = pc_df.rename({aa_col: Constants.aa_scores_column})

    pc_df = handle_skipped_spectra(pc_df, pred_col, penalize_skipped_spectra)
    pc_df = fill_null_columns(pc_df, pred_col)
    pc_df = tokenize_and_parse_scores(
        pc_df, pred_col, residues_path, replace_isoleucine_with_leucine
    )

    if aa_level:
        pc_df = mass_match_and_explode(
            pc_df, cum_mass_threshold, ind_mass_threshold, residues_path
        )
        pc_df = restrict_aa_positions(pc_df, aa_restrict)
        pc_df = cumulative_precision_coverage(pc_df, Constants.aa_scores_column)
    else:
        pc_df = calc_precision_coverage(
            pc_df,
            Constants.pep_score_column,
            cum_mass_threshold,
            ind_mass_threshold,
            residues_path,
        )

    logging.info(
        "Precision-coverage DataFrame complete: %d rows, %d columns",
        len(pc_df),
        len(pc_df.columns),
    )

    if out_path is not None:
        logging.info("Writing precision coverage DataFrame to %s", str(out_path))
        write_dataframe(pc_df, out_path)

    return pc_df


def graph_prec_cov(*pc_df_paths: PathLike, out_path: Optional[PathLike] = None) -> None:
    """
    Plot precision-coverage curves from one or more pre-computed DataFrames.

    Loads each DataFrame from ``pc_df_paths``, adds it as a series to a
    :class:`GraphPrecCov` plot using the file stem as the series name, and
    then either saves the figure, displays it, or both.

    Parameters
    ----------
    *pc_df_paths : PathLike
        One or more paths to DataFrames containing
        ``Constants.precision_column`` and ``Constants.coverage_column``
        columns, as produced by :func:`get_prec_cov_df`. The file stem of each
        path is used as the series label in the legend.
    out_path : PathLike, optional
        If provided, the figure is saved to this path. The file extension
        determines the format (e.g. ``.png``, ``.pdf``, ``.svg``).

    Returns
    -------
    None

    Warns
    -----
    Logs a warning if the plot cannot be displayed, which typically occurs
    when no graphical backend is available (e.g. in a headless environment).
    In that case, saving via ``out_path`` still works normally.
    """
    graph_pc = GraphPrecCov()
    for curr_path in pc_df_paths:
        curr_path = pathlib.Path(curr_path)
        curr_name = curr_path.stem
        curr_df = read_dataframe(curr_path)
        graph_pc.add_series(curr_df, curr_name)

    if out_path is not None:
        graph_pc.save(out_path)

    try:
        graph_pc.show()
    except Exception:
        logging.warning("Tried to show precision coverage plot.")
        logging.warning("Is a graphical backend installed?")
        logging.warning(
            "Note: If you are just trying to save a plot you can ignore this."
        )


COMMANDS: Commands = {
    "get_pc_df": get_prec_cov_df,
    "graph_prec_cov": graph_prec_cov,
}


def main() -> None:
    """CLI entry"""
    configure_logging()
    fire.Fire(COMMANDS)


if __name__ == "__main__":
    main()
