#!/usr/bin/env python
"""MGF file visualization tools.

fragment-coverage:
    Calculate two complementary measures of fragment ion coverage for each
    spectrum in an annotated MGF file:

      * intensity coverage: the proportion of total peak intensity explained
        by b- and y-ions (including water and ammonia losses);
      * ion coverage: the proportion of the peptide's theoretical b- and
        y-ions that are matched by a peak. An ion counts as matched if its
        own peak is present or if its water or ammonia loss peak is (isotope
        peaks of these included), so this measures how much of the fragment
        ion series is seen. Neither measure counts other neutral losses.

    The peptide annotation is read from the SEQ= field (ProForma notation).

    Outputs:
      1. A TSV with columns: scan, filename, sequence, charge, n_peaks,
         n_matched, proportion_matched, n_ions_matched, n_ions_total,
         proportion_ions_matched
      2. A histogram (PNG) of each of the two proportion distributions.

charge-distribution:
    Compute the global charge state distribution from an MGF file.

    Outputs:
      1. A TSV with columns: charge, count
      2. A bar chart (PNG) of the distribution.

peak-counts:
    Count the number of peaks per spectrum in an MGF file.

    Outputs:
      1. A TSV with columns: n_peaks, count
      2. A histogram (PNG) of the distribution.

peptide-lengths:
    Measure peptide lengths for annotated spectra in an MGF file.
    Requires SEQ= field in ProForma notation.

    Outputs:
      1. A TSV with columns: length, count
      2. A histogram (PNG) of the distribution.

summarize-mgf:
    Produce a self-contained HTML summary of an MGF file with basic statistics
    and embedded histograms for charge state distribution, peaks per spectrum,
    peptide lengths, and fragment ion coverage.

Requires: pyteomics, spectrum_utils, numpy, matplotlib
"""

import csv
import html as html_mod
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from os import PathLike
from typing import Iterable

import fire

# isort: off
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# isort: on
import numpy as np

from .denovoutils import get_mgf_psms_df, process_spectrum

try:
    from lark.exceptions import LarkError
    from pyteomics import mgf, proforma as pyteomics_proforma
    from spectrum_utils import proforma as su_proforma
    from spectrum_utils.spectrum import MsmsSpectrum
except ImportError as e:
    print(f"Error: failed to import required packages: {e}", file=sys.stderr)
    print("Try: pip install --upgrade spectrum_utils numba pyteomics", file=sys.stderr)
    sys.exit(1)

# ---------------------------------------------------------------------------
# Shared plot helpers
# ---------------------------------------------------------------------------


def _make_charge_fig(counts: dict) -> plt.Figure:
    """Create a bar chart figure for charge state distribution."""
    charges = sorted(counts)
    vals = [counts[c] for c in charges]
    total = sum(vals)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(c) for c in charges], vals, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Charge state")
    ax.set_ylabel("Number of spectra")
    ax.set_title(f"Charge state distribution (n={total:,})")
    fig.tight_layout()
    return fig


def _make_cterm_bar_fig(counts: Counter) -> plt.Figure:
    """Create a horizontal bar chart for C-terminal amino acid counts."""
    total = sum(counts.values())
    tokens = sorted(counts, key=lambda t: -counts[t])
    vals = [counts[t] for t in tokens]
    fig, ax = plt.subplots(figsize=(7, min(max(3, 0.4 * len(tokens)), 12)))
    ax.barh(tokens[::-1], vals[::-1], edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Number of PSMs")
    ax.set_ylabel("C-terminal residue")
    ax.set_title(f"C-terminal amino acid distribution (n={total:,})")
    fig.tight_layout()
    return fig


def _make_histogram_fig(
    values, xlabel: str, title: str, integer_bins: bool = False
) -> plt.Figure:
    """Create a histogram figure."""
    fig, ax = plt.subplots(figsize=(7, 4))
    if integer_bins and len(values) > 0:
        arr = np.asarray(values)
        bins = np.arange(arr.min(), arr.max() + 2) - 0.5
        ax.hist(values, bins=bins, edgecolor="black", linewidth=0.5)
    else:
        ax.hist(values, bins=50, edgecolor="black", linewidth=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of spectra")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def _make_histogram_fig_from_counter(
    counter: Counter, xlabel: str, title: str, integer_bins: bool = False
) -> plt.Figure:
    """Create a histogram figure from a Counter without expanding to raw values."""
    keys = np.array(sorted(counter.keys()), dtype=float)
    weights = np.array([counter[k] for k in sorted(counter.keys())], dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4))
    if integer_bins and len(keys) <= 200:
        ax.bar(keys, weights, edgecolor="black", linewidth=0.5)
    else:
        n_bins = min(50, len(keys))
        bin_counts, bin_edges = np.histogram(keys, bins=n_bins, weights=weights)
        centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        width = (bin_edges[1] - bin_edges[0]) * 0.9
        ax.bar(centers, bin_counts, width=width, edgecolor="black", linewidth=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of spectra")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def _make_histogram_fig_from_bins(
    bin_counts: np.ndarray, bin_edges: np.ndarray, xlabel: str, title: str
) -> plt.Figure:
    """Create a histogram figure from pre-binned data."""
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    width = (bin_edges[1] - bin_edges[0]) * 0.9
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(centers, bin_counts, width=width, edgecolor="black", linewidth=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of spectra")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def _counter_stats(counter: Counter) -> dict | None:
    """Compute min, max, median, mean from a Counter of numeric values."""
    if not counter:
        return None
    total = sum(counter.values())
    min_val = min(counter)
    max_val = max(counter)
    mean_val = sum(k * v for k, v in counter.items()) / total
    mid = total / 2.0
    cumsum = 0
    median_val = min_val
    for k in sorted(counter):
        cumsum += counter[k]
        if cumsum >= mid:
            median_val = k
            break
    return {"min": min_val, "max": max_val, "median": median_val, "mean": mean_val}


# ---------------------------------------------------------------------------
# C-terminal token extraction
# ---------------------------------------------------------------------------

# Matches a trailing ProForma C-terminal sequence tag, e.g. "-[Amidated]".
_CTERM_TAG_RE = re.compile(r"-\[[^\]]*\]$")

# Matches the last residue token in a ProForma sequence: an uppercase letter
# optionally followed by one or more bracketed modification labels,
# e.g. "K", "K[+229.163]", "K[Acetyl][+229.163]".
_LAST_RESIDUE_RE = re.compile(r"([A-Z](?:\[[^\]]*\])*)$")


def _extract_cterm_token(seq: str) -> str | None:
    """Return the C-terminal residue token from a ProForma sequence string.

    Includes any modification labels attached to that residue (e.g.
    ``"K[+229.163]"``).  C-terminal sequence tags (``"-[mod]"``) are
    stripped before extraction.  Returns ``None`` if the sequence is empty
    or the last token cannot be identified.

    Parameters
    ----------
    seq : str
        Peptide sequence in ProForma notation.

    Returns
    -------
    str or None
        The last residue token, e.g. ``"K"``, ``"K[+229.163]"``, or
        ``None`` if extraction fails.
    """
    seq = _CTERM_TAG_RE.sub("", seq)
    m = _LAST_RESIDUE_RE.search(seq)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# Charge parsing helper
# ---------------------------------------------------------------------------


def _parse_single_charge(charge_raw) -> int | None:
    """Return the charge as an int, or None if ambiguous or malformed.

    Accepts a scalar value or a single-element list as returned by pyteomics.
    Returns None for empty lists, multi-element lists, and values that cannot
    be converted to int.
    """
    try:
        if isinstance(charge_raw, list):
            if len(charge_raw) != 1:
                return None
            return int(charge_raw[0])
        return int(charge_raw)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Charge distribution
# ---------------------------------------------------------------------------


def count_charge_states(spectra: Iterable) -> tuple[dict[int, int], int]:
    """Count precursor charge states across spectra.

    Parameters
    ----------
    spectra : iterable
        Iterable of pyteomics spectrum dicts.

    Returns
    -------
    counts : dict[int, int]
        Mapping of charge state to count.
    n_skipped : int
        Number of spectra skipped (missing, empty, or multiple charge states).
    """
    counts: Counter[int] = Counter()
    n_skipped = 0
    for spectrum in spectra:
        charge = _parse_single_charge(spectrum["params"].get("charge", []))
        if charge is None:
            n_skipped += 1
            continue
        counts[charge] += 1
    return counts, n_skipped


def charge_distribution(
    mgf_file: PathLike,
    output_tsv: PathLike = "charge_distribution.tsv",
    output_plot: PathLike = "charge_distribution.png",
) -> None:
    """Charge state distribution for an MGF file.

    Parameters
    ----------
    mgf_file : PathLike
        Input MGF file.
    output_tsv : PathLike
        Output TSV path (default: charge_distribution.tsv).
    output_plot : PathLike
        Output bar chart path (default: charge_distribution.png).
    """
    with mgf.MGF(mgf_file) as reader:
        counts, n_skipped = count_charge_states(reader)

    total = sum(counts.values())
    print(f"Processed {total + n_skipped} spectra total.", file=sys.stderr)
    if n_skipped:
        print(
            f"  Warning: {n_skipped} spectra with multiple or missing charge"
            " states were skipped.",
            file=sys.stderr,
        )
    for charge in sorted(counts):
        print(f"  charge {charge}: {counts[charge]}", file=sys.stderr)

    if not counts:
        print(
            "  Warning: no spectra with valid charge states found.",
            file=sys.stderr,
        )

    # -- TSV output (sorted by charge) ----------------------------------------
    with open(output_tsv, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["charge", "count"])
        for charge in sorted(counts):
            w.writerow([charge, counts[charge]])
    print(f"Wrote {output_tsv}", file=sys.stderr)

    # -- Bar chart ------------------------------------------------------------
    fig = _make_charge_fig(counts)
    fig.savefig(output_plot, dpi=150)
    plt.close(fig)
    print(f"Wrote {output_plot}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Peak counts
# ---------------------------------------------------------------------------


def count_peaks(spectra: Iterable) -> list[int]:
    """Return the number of peaks for each spectrum.

    Parameters
    ----------
    spectra : Iterable
        Iterable of pyteomics spectrum dicts.

    Returns
    -------
    list[int]
        Peak count for each spectrum, in input order.
    """
    return [len(s["m/z array"]) for s in spectra]


def peak_counts(
    mgf_file: PathLike,
    output_tsv: PathLike = "peak_counts.tsv",
    output_plot: PathLike = "peak_counts.png",
) -> None:
    """Number of peaks per spectrum in an MGF file.

    Parameters
    ----------
    mgf_file : PathLike
        Input MGF file.
    output_tsv : PathLike
        Output TSV path (default: peak_counts.tsv).
    output_plot : PathLike
        Output histogram path (default: peak_counts.png).
    """
    df = get_mgf_psms_df(mgf_file)
    counts_map = Counter(df["mgf_n_peaks"].to_list())
    total = len(df)
    print(f"Processed {total} spectra total.", file=sys.stderr)

    # -- TSV output (sorted by n_peaks) ----------------------------------------
    with open(output_tsv, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["n_peaks", "count"])
        for n_peaks in sorted(counts_map):
            w.writerow([n_peaks, counts_map[n_peaks]])
    print(f"Wrote {output_tsv}", file=sys.stderr)

    # -- Histogram ------------------------------------------------------------
    if counts_map:
        arr = np.array(df["mgf_n_peaks"].to_list())
        title = f"Peaks per spectrum (n={total:,}, median={int(np.median(arr))})"
        fig = _make_histogram_fig(
            arr,
            xlabel="Number of peaks",
            title=title,
        )
        fig.savefig(output_plot, dpi=150)
        plt.close(fig)
        print(f"Wrote {output_plot}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Peptide lengths
# ---------------------------------------------------------------------------


def measure_peptide_lengths(spectra: Iterable) -> tuple[list[int], int]:
    """Return (lengths, n_skipped) for annotated spectra.

    Spectra without SEQ= or with invalid ProForma sequences are counted
    as skipped.
    """
    lengths = []
    n_skipped = 0
    for spectrum in spectra:
        seq = spectrum["params"].get("seq", "")
        if not seq:
            n_skipped += 1
            continue
        try:
            parsed_seq, _ = pyteomics_proforma.parse(seq)
            lengths.append(len(parsed_seq))
        except Exception:
            n_skipped += 1
            continue
    return lengths, n_skipped


def peptide_lengths(
    mgf_file: PathLike,
    output_tsv: PathLike = "peptide_lengths.tsv",
    output_plot: PathLike = "peptide_lengths.png",
) -> None:
    """Peptide length distribution for annotated spectra in an MGF file.

    Parameters
    ----------
    mgf_file : PathLike
        Input MGF file.
    output_tsv : PathLike
        Output TSV path (default: peptide_lengths.tsv).
    output_plot : PathLike
        Output histogram path (default: peptide_lengths.png).
    """
    with mgf.MGF(mgf_file) as reader:
        lengths, n_skipped = measure_peptide_lengths(reader)

    total = len(lengths) + n_skipped
    print(f"Processed {total} spectra total.", file=sys.stderr)
    if n_skipped:
        print(
            f"  Warning: {n_skipped} spectra without SEQ= or with invalid"
            " ProForma sequences were skipped.",
            file=sys.stderr,
        )

    if not lengths:
        print(
            "Error: no spectra with valid SEQ= in ProForma notation found."
            " Nothing to output.",
            file=sys.stderr,
        )
        sys.exit(1)

    counts_map = Counter(lengths)

    # -- TSV output (sorted by length) ----------------------------------------
    with open(output_tsv, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["length", "count"])
        for length in sorted(counts_map):
            w.writerow([length, counts_map[length]])
    print(f"Wrote {output_tsv}", file=sys.stderr)

    # -- Histogram ------------------------------------------------------------
    if lengths:
        arr = np.array(lengths)
        title = (
            f"Peptide length distribution (n={len(lengths):,},"
            f" median={int(np.median(arr))})"
        )
        fig = _make_histogram_fig(
            lengths,
            xlabel="Peptide length (residues)",
            title=title,
            integer_bins=True,
        )
        fig.savefig(output_plot, dpi=150)
        plt.close(fig)
        print(f"Wrote {output_plot}", file=sys.stderr)


# ---------------------------------------------------------------------------
# C-terminal amino acid distribution
# ---------------------------------------------------------------------------


def count_cterm_aas(spectra: Iterable) -> tuple[Counter, int]:
    """Count C-terminal residue tokens across annotated spectra at PSM level.

    The full residue token is used, including any modification label (e.g.
    ``"K[+229.163]"`` is tallied separately from ``"K"``).

    Parameters
    ----------
    spectra : Iterable
        Iterable of pyteomics spectrum dicts.

    Returns
    -------
    counts : Counter[str]
        Mapping of C-terminal residue token to PSM count.
    n_skipped : int
        Number of spectra skipped (missing ``SEQ=``, invalid ProForma, or
        unrecognisable C-terminal token).
    """
    counts: Counter[str] = Counter()
    n_skipped = 0
    for spectrum in spectra:
        seq = spectrum["params"].get("seq", "")
        if not seq:
            n_skipped += 1
            continue
        try:
            pyteomics_proforma.parse(seq)
        except Exception:
            n_skipped += 1
            continue
        token = _extract_cterm_token(seq)
        if token is None:
            n_skipped += 1
            continue
        counts[token] += 1
    return counts, n_skipped


def cterm_aa_distribution(
    mgf_file: PathLike,
    output_tsv: PathLike = "cterm_aas.tsv",
    output_plot: PathLike = "cterm_aas.png",
) -> None:
    """C-terminal amino acid distribution for annotated spectra in an MGF file.

    Counts at PSM level (one tally per spectrum, not per unique peptide).
    The full residue token is used, including any modification label (e.g.
    ``K[+229.163]`` is counted separately from ``K``).  Spectra without a
    ``SEQ=`` field are skipped.

    Parameters
    ----------
    mgf_file : PathLike
        Input MGF file (requires ``SEQ=`` in ProForma notation).
    output_tsv : PathLike
        Output TSV path (default: cterm_aas.tsv).
    output_plot : PathLike
        Output horizontal bar chart path (default: cterm_aas.png).
    """
    with mgf.MGF(mgf_file) as reader:
        counts, n_skipped = count_cterm_aas(reader)

    total = sum(counts.values())
    print(f"Processed {total + n_skipped} spectra total.", file=sys.stderr)
    if n_skipped:
        print(
            f"  Warning: {n_skipped} spectra without SEQ= or with invalid"
            " ProForma sequences were skipped.",
            file=sys.stderr,
        )

    # -- TSV output (sorted by count descending) ------------------------------
    with open(output_tsv, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["amino_acid", "count", "percentage"])
        for token in sorted(counts, key=lambda t: -counts[t]):
            pct = 100.0 * counts[token] / total if total else 0.0
            w.writerow([token, counts[token], f"{pct:.2f}"])
    print(f"Wrote {output_tsv}", file=sys.stderr)

    # -- Bar chart ------------------------------------------------------------
    if counts:
        fig = _make_cterm_bar_fig(counts)
        fig.savefig(output_plot, dpi=150)
        plt.close(fig)
        print(f"Wrote {output_plot}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Fragment coverage — shared scoring helpers
# ---------------------------------------------------------------------------


def _n_theoretical_by_ions(seq: str, charge: int, max_charge: str) -> int:
    """Number of theoretical b/y ions for a peptide.

    A peptide of *n* residues has n-1 b ions and n-1 y ions per fragment
    charge state, and fragment charges 1..k are annotated, where *k* is the
    precursor charge (``max_charge='max'``) or the precursor charge minus one,
    at least one (``max_charge='1less'``). This matches the set of ions
    ``spectrum_utils`` generates for ``ion_types='by'``.

    Returns 0 for a single-residue peptide (no fragments) or an unparseable
    sequence.
    """
    try:
        n_residues = len(pyteomics_proforma.parse(seq)[0])
    except Exception:
        # pyteomics rejects some forms that are annotated, such as modified
        # ranges. Fall back to the annotation parser, which is much slower.
        try:
            n_residues = len(su_proforma.parse(seq)[0].sequence)
        except Exception:
            return 0
    if n_residues < 2:
        return 0
    max_ion_charge = charge if max_charge == "max" else max(1, charge - 1)
    return 2 * (n_residues - 1) * max_ion_charge


# The only neutral losses annotated, for both coverage measures: water and
# ammonia. The many rarer losses match so many peaks by chance that they would
# blur right and wrong peptides.
_NEUTRAL_LOSSES = {"NH3": -17.026549, "H2O": -18.010565}


def _count_matched_by_ions(spectrum) -> int:
    """Number of distinct theoretical b/y ions matched by a peak.

    An ion counts as matched if any peak is annotated with it as the ion
    itself or as its water or ammonia loss, isotope peaks included.
    Each (ion, fragment charge) pair is counted once however many peaks carry
    it.
    """
    matched = set()
    for ann in spectrum.annotation:
        for frag in ann.fragment_annotations:
            ion_type = getattr(frag, "ion_type", "")
            if ion_type[:1] in ("b", "y"):
                matched.add((ion_type, frag.charge))
    return len(matched)


def _ion_proportion(n_matched: int, n_total: int) -> float | None:
    """Proportion of theoretical ions matched, or None when there are none."""
    if n_total <= 0:
        return None
    return n_matched / n_total


# ---------------------------------------------------------------------------
# Fragment coverage — multiprocessing worker
# ---------------------------------------------------------------------------

_CHUNK_SIZE = 500


def _annotate_chunk(args):
    """Annotate a chunk of spectra for fragment coverage.

    Defined at module level so it is picklable for multiprocessing spawn.

    Parameters
    ----------
    args : tuple
        (chunk, tolerance, tolerance_unit, max_charge, neutral_losses)
        where *chunk* is a list of
        (scan, filename, seq, charge, precursor_mz, obs_mz, obs_int).

    Returns
    -------
    list of tagged tuples:
        ("ok",         scan, filename, seq, charge, n_peaks, n_matched, prop,
                       n_ions_matched, n_ions_total)
        ("lark_error", scan, seq, err_str)
        ("error",      scan, seq, err_str)
    """
    chunk, tolerance, tolerance_unit, max_charge, neutral_losses = args
    results = []
    for scan, filename, seq, charge, precursor_mz, obs_mz, obs_int in chunk:
        max_ion_charge = charge if max_charge == "max" else None
        try:
            spectrum = MsmsSpectrum(
                identifier=scan,
                precursor_mz=precursor_mz,
                precursor_charge=charge,
                mz=obs_mz,
                intensity=obs_int.astype(np.float32),
            )
            spectrum.annotate_proforma(
                seq,
                fragment_tol_mass=tolerance,
                fragment_tol_mode=tolerance_unit,
                ion_types="by",
                max_isotope=1,
                max_ion_charge=max_ion_charge,
                neutral_losses=_NEUTRAL_LOSSES if neutral_losses else False,
            )
        except LarkError as e:
            results.append(("lark_error", scan, seq, str(e)))
            continue
        except Exception as e:
            results.append(("error", scan, seq, str(e)))
            continue

        n_peaks = len(obs_mz)
        n_matched = sum(
            1 for ann in spectrum.annotation if len(ann.fragment_annotations) > 0
        )
        matched_intensity = sum(
            spectrum.intensity[i]
            for i, ann in enumerate(spectrum.annotation)
            if len(ann.fragment_annotations) > 0
        )
        total_intensity = spectrum.intensity.sum()
        prop = (
            float(matched_intensity / total_intensity) if total_intensity > 0 else 0.0
        )
        n_ions_matched = _count_matched_by_ions(spectrum)
        n_ions_total = _n_theoretical_by_ions(seq, charge, max_charge)
        results.append(
            (
                "ok",
                scan,
                filename,
                seq,
                charge,
                n_peaks,
                n_matched,
                prop,
                n_ions_matched,
                n_ions_total,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Fragment coverage — core computation helper
# ---------------------------------------------------------------------------


def _compute_coverage_results(
    spectra,
    tolerance: float = 10.0,
    tolerance_unit: str = "ppm",
    workers: int = 1,
    max_charge: str = "1less",
    neutral_losses: bool = True,
) -> tuple[list, int]:
    """Compute fragment ion coverage for all spectra.

    Returns (results, n_skipped).
    results is a list of (scan, filename, seq, charge, n_peaks, n_matched, prop,
    n_ions_matched, n_ions_total), where *prop* is the proportion of peak
    intensity matched by b/y ions and *n_ions_matched* / *n_ions_total* count
    the theoretical b/y ions seen and expected.

    Parameters
    ----------
    spectra : iterable
        Iterable of pyteomics spectrum dicts.
    tolerance : float
        Fragment mass tolerance.
    tolerance_unit : str
        'ppm' or 'Da'.
    workers : int
        Number of worker processes. 1 = sequential (default).
    max_charge : str
        Maximum charge for fragment ions: 'max' (precursor charge) or
        '1less' (precursor charge minus one, the spectrum_utils default).
    neutral_losses : bool
        Whether to include neutral losses in annotation.
    """
    if not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a positive integer, got {workers!r}")

    if workers == 1:
        # Sequential path
        results = []
        n_skipped = 0
        count = 0
        for spectrum_data in spectra:
            count += 1
            if count % 10000 == 0:
                print(f"  {count} spectra processed ...", file=sys.stderr)

            params = spectrum_data["params"]
            scan = str(params.get("scans", params.get("scan", f"idx_{count}")))
            filename = str(params.get("filename", ""))
            seq = params.get("seq", "")
            charge = _parse_single_charge(params.get("charge", []))
            if charge is None:
                n_skipped += 1
                continue
            pepmass_raw = params.get("pepmass", (0.0,))
            precursor_mz = float(
                pepmass_raw[0]
                if isinstance(pepmass_raw, (list, tuple))
                else pepmass_raw
            )

            if not seq:
                n_skipped += 1
                continue

            obs_mz = spectrum_data["m/z array"]
            obs_int = spectrum_data["intensity array"]
            max_ion_charge = charge if max_charge == "max" else None

            try:
                spectrum = MsmsSpectrum(
                    identifier=scan,
                    precursor_mz=precursor_mz,
                    precursor_charge=charge,
                    mz=obs_mz,
                    intensity=obs_int.astype(np.float32),
                )
                spectrum.annotate_proforma(
                    seq,
                    fragment_tol_mass=tolerance,
                    fragment_tol_mode=tolerance_unit,
                    ion_types="by",
                    max_isotope=1,
                    max_ion_charge=max_ion_charge,
                    neutral_losses=_NEUTRAL_LOSSES if neutral_losses else False,
                )
            except LarkError as e:
                raise RuntimeError(
                    f"Failed to parse sequence {seq!r} as ProForma (scan {scan}).\n"
                    f"Modifications must use bracket notation, e.g. 'M[+15.995]' "
                    f"not 'M+15.995'.\nParser error: {e}"
                ) from None
            except Exception as e:
                print(f"  Skipping scan {scan} ({seq!r}): {e}", file=sys.stderr)
                n_skipped += 1
                continue

            n_peaks = len(obs_int)
            n_matched = sum(
                1 for ann in spectrum.annotation if len(ann.fragment_annotations) > 0
            )
            matched_intensity = sum(
                spectrum.intensity[i]
                for i, ann in enumerate(spectrum.annotation)
                if len(ann.fragment_annotations) > 0
            )
            total_intensity = spectrum.intensity.sum()
            prop = (
                float(matched_intensity / total_intensity)
                if total_intensity > 0
                else 0.0
            )
            results.append(
                (
                    scan,
                    filename,
                    seq,
                    charge,
                    n_peaks,
                    n_matched,
                    prop,
                    _count_matched_by_ions(spectrum),
                    _n_theoretical_by_ions(seq, charge, max_charge),
                )
            )

        return results, n_skipped

    # Parallel path
    results = []
    n_skipped = 0
    count = 0
    chunk: list = []
    futures = []

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for spectrum_data in spectra:
            count += 1
            if count % 10000 == 0:
                print(f"  {count} spectra read ...", file=sys.stderr)

            params = spectrum_data["params"]
            seq = params.get("seq", "")
            if not seq:
                n_skipped += 1
                continue

            scan = str(params.get("scans", params.get("scan", f"idx_{count}")))
            filename = str(params.get("filename", ""))
            charge = _parse_single_charge(params.get("charge", []))
            if charge is None:
                n_skipped += 1
                continue
            pepmass_raw = params.get("pepmass", (0.0,))
            precursor_mz = float(
                pepmass_raw[0]
                if isinstance(pepmass_raw, (list, tuple))
                else pepmass_raw
            )
            obs_mz = spectrum_data["m/z array"]
            obs_int = spectrum_data["intensity array"]

            chunk.append((scan, filename, seq, charge, precursor_mz, obs_mz, obs_int))
            if len(chunk) >= _CHUNK_SIZE:
                futures.append(
                    executor.submit(
                        _annotate_chunk,
                        (chunk, tolerance, tolerance_unit, max_charge, neutral_losses),
                    )
                )
                chunk = []

        if chunk:
            futures.append(
                executor.submit(
                    _annotate_chunk,
                    (chunk, tolerance, tolerance_unit, max_charge, neutral_losses),
                )
            )

        n_scored = 0
        for future in futures:
            for item in future.result():
                if item[0] == "ok":
                    results.append(item[1:])
                    n_scored += 1
                    if n_scored % 10000 == 0:
                        print(f"  {n_scored} spectra scored ...", file=sys.stderr)
                elif item[0] == "lark_error":
                    _, scan, seq, err_str = item
                    raise RuntimeError(
                        f"Failed to parse sequence {seq!r} as ProForma (scan {scan}).\n"
                        f"Modifications must use bracket notation, e.g. 'M[+15.995]' "
                        f"not 'M+15.995'.\nParser error: {err_str}"
                    )
                else:
                    _, scan, seq, err_str = item
                    print(
                        f"  Skipping scan {scan} ({seq!r}): {err_str}", file=sys.stderr
                    )
                    n_skipped += 1

    return results, n_skipped


# ---------------------------------------------------------------------------
# Fragment coverage — main function
# ---------------------------------------------------------------------------


def fragment_coverage(
    mgf_file,
    tolerance=0.05,
    tolerance_unit="Da",
    output_tsv="fragment_coverage.tsv",
    output_full_tsv="fragment_coverage.full.tsv",
    output_plot="fragment_coverage.png",
    output_ion_plot="ion_coverage.png",
    workers=1,
    max_charge="1less",
    neutral_losses=True,
):
    """Fragment ion coverage for annotated MGF spectra.

    Parameters
    ----------
    mgf_file : str
        Annotated MGF file (with SEQ= in ProForma notation).
    tolerance : float
        Mass tolerance (default: 10).
    tolerance_unit : str
        Tolerance unit: 'ppm' or 'Da' (default: ppm).
    output_tsv : str
        Output TSV path (default: fragment_coverage.tsv).
    output_full_tsv : str
        Output per-spectrum TSV path (default: fragment_coverage.full.tsv).
    output_plot : str
        Output intensity coverage histogram path
        (default: fragment_coverage.png).
    output_ion_plot : str
        Output ion coverage histogram path (default: ion_coverage.png).
    workers : int
        Number of parallel worker processes (default: 1).
    max_charge : str
        Maximum charge state for fragment ions: 'max' (precursor charge)
        or '1less' (precursor charge minus one, default).
    neutral_losses : bool
        Include neutral losses in annotation (default: True).
    """
    if tolerance_unit not in ("ppm", "Da"):
        raise ValueError(
            f"tolerance_unit must be 'ppm' or 'Da', got '{tolerance_unit}'"
        )
    if max_charge not in ("max", "1less"):
        raise ValueError(f"max_charge must be 'max' or '1less', got '{max_charge}'")

    with mgf.MGF(mgf_file) as reader:
        results, n_skipped = _compute_coverage_results(
            reader,
            tolerance,
            tolerance_unit,
            workers=workers,
            max_charge=max_charge,
            neutral_losses=neutral_losses,
        )

    count = len(results) + n_skipped
    print(f"Processed {count} spectra total.", file=sys.stderr)
    print(f"  {len(results)} scored, {n_skipped} skipped.", file=sys.stderr)

    if not results:
        print(
            "Error: no spectra could be scored (all were skipped due to"
            " missing SEQ=, invalid ProForma, or missing/ambiguous charge)."
            " Nothing to output.",
            file=sys.stderr,
        )
        sys.exit(1)

    # -- Full per-spectrum TSV (in input order) --------------------------------
    with open(output_full_tsv, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["scan", "peptide", "charge", "coverage", "ion_coverage"])
        for scan, _, seq, charge, _, _, prop, n_ions_matched, n_ions_total in results:
            ion_prop = _ion_proportion(n_ions_matched, n_ions_total)
            w.writerow(
                [
                    scan,
                    seq,
                    charge,
                    f"{prop:.6f}",
                    "" if ion_prop is None else f"{ion_prop:.6f}",
                ]
            )
    print(f"Wrote {output_full_tsv}", file=sys.stderr)

    # -- TSV output (sorted by proportion_matched) ----------------------------
    results.sort(key=lambda r: r[6])
    with open(output_tsv, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(
            [
                "scan",
                "filename",
                "sequence",
                "charge",
                "n_peaks",
                "n_matched",
                "proportion_matched",
                "n_ions_matched",
                "n_ions_total",
                "proportion_ions_matched",
            ]
        )
        for (
            scan,
            filename,
            seq,
            charge,
            n_peaks,
            n_matched,
            prop,
            n_ions_matched,
            n_ions_total,
        ) in results:
            ion_prop = _ion_proportion(n_ions_matched, n_ions_total)
            w.writerow(
                [
                    scan,
                    filename,
                    seq,
                    charge,
                    n_peaks,
                    n_matched,
                    f"{prop:.6f}",
                    n_ions_matched,
                    n_ions_total,
                    "" if ion_prop is None else f"{ion_prop:.6f}",
                ]
            )
    print(f"Wrote {output_tsv}", file=sys.stderr)

    # -- Histograms ----------------------------------------------------------
    if results:
        proportions = np.array([r[6] for r in results])
        fig = _make_histogram_fig(
            proportions,
            xlabel="Proportion of intensity matched by b/y ions",
            title=(
                f"Fragment ion intensity coverage  (n={len(proportions):,}, "
                f"median={np.median(proportions):.3f})"
            ),
        )
        fig.savefig(output_plot, dpi=150)
        plt.close(fig)
        print(f"Wrote {output_plot}", file=sys.stderr)

        ion_proportions = np.array(
            [
                ion_prop
                for r in results
                if (ion_prop := _ion_proportion(r[7], r[8])) is not None
            ]
        )
        if ion_proportions.size:
            fig = _make_histogram_fig(
                ion_proportions,
                xlabel="Proportion of b/y ions matched by a peak",
                title=(
                    f"Fragment ion coverage  (n={ion_proportions.size:,}, "
                    f"median={np.median(ion_proportions):.3f})"
                ),
            )
            fig.savefig(output_ion_plot, dpi=150)
            plt.close(fig)
            print(f"Wrote {output_ion_plot}", file=sys.stderr)


# ---------------------------------------------------------------------------
# MGF summary — HTML builder
# ---------------------------------------------------------------------------


def _build_summary_html(
    mgf_file: str,
    total_spectra: int,
    n_with_charge: int,
    n_with_seq: int,
    charge_png: str,
    charge_counts: dict,
    peaks_png: str,
    peaks_stats: dict | None,
    lengths_png: str | None,
    lengths_stats: dict | None,
    coverage_png: str | None,
    coverage_stats: dict | None,
    ion_coverage_png: str | None = None,
    ion_coverage_stats: dict | None = None,
    mod_counts: Counter | None = None,
    cterm_counts: Counter | None = None,
    cterm_png: str | None = None,
    tolerance: float = 0.05,
    tolerance_unit: str = "Da",
    max_charge: str = "1less",
    neutral_losses: bool = True,
) -> str:
    """Build the HTML string for the MGF summary (links to external PNG/TSV)."""
    css = """
    body { font-family: sans-serif; margin: 2em; color: #222; }
    h1 { font-size: 1.6em; }
    h2 { font-size: 1.2em; margin-top: 2em; border-bottom: 1px solid #ccc; padding-bottom: 0.3em; }
    h3 { font-size: 1.05em; margin-top: 1.5em; }
    table { border-collapse: collapse; margin: 0.8em 0; font-size: 0.9em; }
    th, td { border: 1px solid #bbb; padding: 0.3em 0.8em; text-align: left; }
    th { background: #f0f0f0; }
    img { max-width: 700px; display: block; margin: 0.8em 0; }
    .note { color: #666; font-size: 0.85em; }
    """

    def _table(header_row, data_rows):
        ths = "".join(f"<th>{html_mod.escape(str(h))}</th>" for h in header_row)
        trs = "".join(
            "<tr>"
            + "".join(f"<td>{html_mod.escape(str(v))}</td>" for v in row)
            + "</tr>"
            for row in data_rows
        )
        return f"<table><tr>{ths}</tr>{trs}</table>"

    def _img(path):
        return f'<img src="{path}" alt="plot">'

    overview = _table(
        ["Metric", "Value"],
        [
            ("Total spectra", f"{total_spectra:,}"),
            ("Spectra with charge", f"{n_with_charge:,}"),
            ("Spectra with SEQ=", f"{n_with_seq:,}"),
        ],
    )

    charge_table = _table(
        ["Charge", "Count"],
        [(c, f"{charge_counts[c]:,}") for c in sorted(charge_counts)],
    )

    if peaks_stats:
        peaks_html = _table(
            ["Metric", "Value"],
            [
                ("Min peaks", f"{int(peaks_stats['min']):,}"),
                ("Max peaks", f"{int(peaks_stats['max']):,}"),
                ("Median peaks", f"{int(peaks_stats['median']):,}"),
                ("Mean peaks", f"{peaks_stats['mean']:.1f}"),
            ],
        )
    else:
        peaks_html = "<p class='note'>No data.</p>"

    lengths_section = ""
    if lengths_png is not None:
        if lengths_stats:
            lengths_html = _table(
                ["Metric", "Value"],
                [
                    ("Min length", f"{int(lengths_stats['min']):,}"),
                    ("Max length", f"{int(lengths_stats['max']):,}"),
                    ("Median length", f"{int(lengths_stats['median']):,}"),
                    ("Mean length", f"{lengths_stats['mean']:.1f}"),
                ],
            )
        else:
            lengths_html = "<p class='note'>No annotated spectra.</p>"
        lengths_section = f"<h2>Peptide Lengths</h2>{lengths_html}{_img(lengths_png)}"

    cterm_section = ""
    if cterm_png is not None and cterm_counts:
        total_cterm = sum(cterm_counts.values())
        cterm_rows = sorted(cterm_counts.items(), key=lambda x: -x[1])
        cterm_table = _table(
            ["Residue", "Count", "Percentage"],
            [
                (token, f"{count:,}", f"{100.0 * count / total_cterm:.2f}%")
                for token, count in cterm_rows
            ],
        )
        cterm_section = (
            f"<h2>C-terminal Amino Acids</h2>" f"{cterm_table}" f"{_img(cterm_png)}"
        )

    coverage_section = ""
    if coverage_png is not None:
        max_charge_label = (
            "precursor charge" if max_charge == "max" else "precursor charge - 1"
        )
        coverage_params = _table(
            ["Parameter", "Value"],
            [
                ("Ion types", "b, y"),
                ("Tolerance", f"{tolerance} {tolerance_unit}"),
                ("Max fragment charge", max_charge_label),
                ("Neutral losses", "yes" if neutral_losses else "no"),
            ],
        )
        if coverage_stats:
            coverage_stats_html = _table(
                ["Metric", "Value"],
                [
                    ("Spectra scored", f"{coverage_stats['n_scored']:,}"),
                    ("Min coverage", f"{coverage_stats['min']:.3f}"),
                    ("Max coverage", f"{coverage_stats['max']:.3f}"),
                    ("Median coverage", f"{coverage_stats['median']:.3f}"),
                    ("Mean coverage", f"{coverage_stats['mean']:.3f}"),
                ],
            )
        else:
            coverage_stats_html = "<p class='note'>No annotated spectra.</p>"
        if ion_coverage_stats:
            ion_coverage_stats_html = _table(
                ["Metric", "Value"],
                [
                    ("Spectra scored", f"{ion_coverage_stats['n_scored']:,}"),
                    ("Min ion coverage", f"{ion_coverage_stats['min']:.3f}"),
                    ("Max ion coverage", f"{ion_coverage_stats['max']:.3f}"),
                    ("Median ion coverage", f"{ion_coverage_stats['median']:.3f}"),
                    ("Mean ion coverage", f"{ion_coverage_stats['mean']:.3f}"),
                ],
            )
        else:
            ion_coverage_stats_html = "<p class='note'>No annotated spectra.</p>"
        ion_coverage_section = (
            "<h3>Proportion of b/y ions matched by a peak</h3>"
            "<p class='note'>Of the peptide's theoretical b and y ions, the"
            " proportion for which a peak was found. An ion counts as matched"
            " if the peak is the ion itself or its water or ammonia loss,"
            " isotopes included.</p>"
            f"{ion_coverage_stats_html}"
            + (_img(ion_coverage_png) if ion_coverage_png else "")
        )
        coverage_section = (
            f"<h2>Fragment Ion Coverage</h2>"
            f"{coverage_params}"
            "<h3>Proportion of intensity matched by b/y ions</h3>"
            f"{coverage_stats_html}"
            f"{_img(coverage_png)}"
            f"{ion_coverage_section}"
        )

    if mod_counts:
        mod_rows = sorted(mod_counts.items(), key=lambda x: -x[1])
        mods_section = "<h2>Amino Acid Modifications</h2>" + _table(
            ["Residue", "Modification", "Count"],
            [(residue, mod, f"{count:,}") for (residue, mod), count in mod_rows],
        )
    else:
        mods_section = ""

    charge_img = _img(charge_png) if charge_png else ""
    peaks_img = _img(peaks_png) if peaks_png else ""

    safe_name = html_mod.escape(os.path.basename(mgf_file))
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>MGF Summary: {safe_name}</title>
<style>{css}</style>
</head>
<body>
<h1>MGF Summary: {safe_name}</h1>
<h2>Overview</h2>
{overview}
{mods_section}
<h2>Charge State Distribution</h2>
{charge_table}
{charge_img}
<h2>Peaks per Spectrum</h2>
{peaks_html}
{peaks_img}
{lengths_section}
{cterm_section}
{coverage_section}
</body>
</html>"""
    return html


# ---------------------------------------------------------------------------
# MGF summary — stderr/log tee
# ---------------------------------------------------------------------------


class _Tee:
    """Write to multiple streams simultaneously."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)

    def flush(self):
        for s in self._streams:
            s.flush()

    def isatty(self):
        return False

    def fileno(self):
        raise AttributeError("_Tee does not support fileno()")


# ---------------------------------------------------------------------------
# MGF summary — main function
# ---------------------------------------------------------------------------


def summarize_mgf(
    mgf_file: PathLike,
    output_root: PathLike = "mgf_summary",
    tolerance: float = 0.05,
    tolerance_unit: str = "Da",
    workers: int = 1,
    max_charge: str = "1less",
    neutral_losses: bool = True,
) -> None:
    """Produce a self-contained HTML summary of an MGF file.

    Parameters
    ----------
    mgf_file : PathLike
        Input MGF file.
    output_root : PathLike
        Output directory name; the HTML file inside will share this basename
        (default: mgf_summary).
    tolerance : float
        Fragment mass tolerance for coverage calculation (default: 10).
    tolerance_unit : str
        Tolerance unit: 'ppm' or 'Da' (default: ppm).
    workers : int
        Number of parallel worker processes for coverage annotation (default: 1).
    max_charge : str
        Maximum charge state for fragment ions: 'max' (precursor charge)
        or '1less' (precursor charge minus one, default).
    neutral_losses : bool
        Include neutral losses in annotation (default: True).
    """
    if tolerance_unit not in ("ppm", "Da"):
        raise ValueError(
            f"tolerance_unit must be 'ppm' or 'Da', got '{tolerance_unit}'"
        )
    if max_charge not in ("max", "1less"):
        raise ValueError(f"max_charge must be 'max' or '1less', got '{max_charge}'")

    os.makedirs(output_root, exist_ok=True)
    # Written only when spectra are scored, so remove any earlier run's copy: it
    # must not pass for the medians of this input.
    medians_path = os.path.join(output_root, "coverage_medians.tsv")
    if os.path.exists(medians_path):
        os.remove(medians_path)

    stem = os.path.basename(output_root)
    log_path = os.path.join(output_root, stem + ".log")
    _real_stderr = sys.stderr

    with open(log_path, "w", encoding="utf-8") as log_fh:
        sys.stderr = _Tee(_real_stderr, log_fh)
        try:
            # ----------------------------------------------------------------
            # Pass 1: Fast streaming pass for charge/peak/length statistics.
            # No annotation — just counting.
            # ----------------------------------------------------------------
            total_spectra = 0
            n_with_seq = 0
            charge_counts: Counter[int] = Counter()
            peak_counts_counter: Counter[int] = Counter()
            length_counts: Counter[int] = Counter()
            cterm_counts: Counter[str] = Counter()

            mod_counts: Counter[tuple[str, str]] = Counter()

            n_parse_errors = 0
            print("Reading spectra ...", file=sys.stderr)
            with mgf.MGF(mgf_file) as reader:
                for spectrum_data in reader:
                    total_spectra += 1
                    if total_spectra % 1000 == 0:
                        print(
                            f"  {total_spectra:,} spectra loaded ...",
                            file=sys.stderr,
                        )

                    params = process_spectrum(spectrum_data)

                    # Charge distribution
                    charge = _parse_single_charge(params.get("charge", []))
                    if charge is not None:
                        charge_counts[charge] += 1

                    # Peak counts
                    n_peaks = params["n_peaks"]
                    peak_counts_counter[n_peaks] += 1

                    # Sequence-based analyses (length + modifications — no annotation)
                    seq = params.get("seq", "")
                    if not seq:
                        continue

                    n_with_seq += 1

                    try:
                        parsed_seq, props = pyteomics_proforma.parse(seq)
                        length_counts[len(parsed_seq)] += 1
                        for residue, mods in parsed_seq:
                            for mod in mods or []:
                                mod_counts[(residue, str(mod))] += 1
                        for mod in props.get("n_term") or []:
                            mod_counts[("N-term", str(mod))] += 1
                        for mod in props.get("c_term") or []:
                            mod_counts[("C-term", str(mod))] += 1
                        # C-terminal residue token (only for valid ProForma seqs)
                        cterm_token = _extract_cterm_token(seq)
                        if cterm_token is not None:
                            cterm_counts[cterm_token] += 1
                    except Exception:
                        n_parse_errors += 1

            n_with_charge = sum(charge_counts.values())
            print(f"  {total_spectra:,} spectra loaded.", file=sys.stderr)
            if n_parse_errors:
                print(
                    f"  Warning: {n_parse_errors} spectra with unparseable"
                    " SEQ= skipped.",
                    file=sys.stderr,
                )
            print("Computing charge distribution ...", file=sys.stderr)
            print(f"  Spectra with charge: {n_with_charge:,}", file=sys.stderr)
            print("Counting peaks per spectrum ...", file=sys.stderr)
            print("Measuring peptide lengths ...", file=sys.stderr)
            print(f"  Spectra with SEQ=: {n_with_seq:,}", file=sys.stderr)

            # ----------------------------------------------------------------
            # Pass 2: Fragment coverage annotation (sequential or parallel).
            # Reads the MGF file a second time.
            # ----------------------------------------------------------------
            print("Computing fragment ion coverage ...", file=sys.stderr)
            with mgf.MGF(mgf_file) as reader:
                cov_results, n_cov_skipped = _compute_coverage_results(
                    reader,
                    tolerance,
                    tolerance_unit,
                    workers=workers,
                    max_charge=max_charge,
                    neutral_losses=neutral_losses,
                )

            cov_n = len(cov_results)
            if n_cov_skipped:
                print(
                    f"  {n_cov_skipped} annotated spectra skipped (errors).",
                    file=sys.stderr,
                )
            print(f"  {cov_n:,} spectra scored.", file=sys.stderr)

            # Build pre-binned histogram from coverage results
            _N_COV_BINS = 50
            _cov_bin_edges = np.linspace(0.0, 1.0, _N_COV_BINS + 1)
            cov_bin_counts = np.zeros(_N_COV_BINS, dtype=np.int64)
            cov_min = 1.0
            cov_max = 0.0
            cov_sum = 0.0
            ion_bin_counts = np.zeros(_N_COV_BINS, dtype=np.int64)
            ion_n = 0
            ion_min = 1.0
            ion_max = 0.0
            ion_sum = 0.0
            for _, _, _, _, _, _, prop, n_ions_matched, n_ions_total in cov_results:
                bin_idx = min(int(prop * _N_COV_BINS), _N_COV_BINS - 1)
                cov_bin_counts[bin_idx] += 1
                if prop < cov_min:
                    cov_min = prop
                if prop > cov_max:
                    cov_max = prop
                cov_sum += prop

                ion_prop = _ion_proportion(n_ions_matched, n_ions_total)
                if ion_prop is None:
                    continue
                ion_n += 1
                ion_bin_counts[min(int(ion_prop * _N_COV_BINS), _N_COV_BINS - 1)] += 1
                if ion_prop < ion_min:
                    ion_min = ion_prop
                if ion_prop > ion_max:
                    ion_max = ion_prop
                ion_sum += ion_prop

            # -- Compute summary stats ----------------------------------------
            peaks_stats = _counter_stats(peak_counts_counter)
            lengths_stats = _counter_stats(length_counts) if length_counts else None
            coverage_stats = None
            if cov_n > 0:
                coverage_stats = {
                    "n_scored": cov_n,
                    "min": cov_min,
                    "max": cov_max,
                    "median": float(np.median([r[6] for r in cov_results])),
                    "mean": cov_sum / cov_n,
                }
            ion_coverage_stats = None
            if ion_n > 0:
                ion_coverage_stats = {
                    "n_scored": ion_n,
                    "min": ion_min,
                    "max": ion_max,
                    "median": float(
                        np.median(
                            [
                                p
                                for r in cov_results
                                if (p := _ion_proportion(r[7], r[8])) is not None
                            ]
                        )
                    ),
                    "mean": ion_sum / ion_n,
                }

            # -- Write TSV files ----------------------------------------------
            print("Writing TSV files ...", file=sys.stderr)

            def _write_tsv(path, header, rows):
                with open(path, "w", newline="") as fh:
                    w = csv.writer(fh, delimiter="\t")
                    w.writerow(header)
                    for row in rows:
                        w.writerow(row)
                print(f"  Wrote {path}", file=sys.stderr)

            _write_tsv(
                os.path.join(output_root, "charge_distribution.tsv"),
                ["charge", "count"],
                [(c, charge_counts[c]) for c in sorted(charge_counts)],
            )
            _write_tsv(
                os.path.join(output_root, "peak_counts.tsv"),
                ["n_peaks", "count"],
                [(n, peak_counts_counter[n]) for n in sorted(peak_counts_counter)],
            )
            if length_counts:
                _write_tsv(
                    os.path.join(output_root, "peptide_lengths.tsv"),
                    ["length", "count"],
                    [(ln, length_counts[ln]) for ln in sorted(length_counts)],
                )
            if cterm_counts:
                total_cterm = sum(cterm_counts.values())
                _write_tsv(
                    os.path.join(output_root, "cterm_aas.tsv"),
                    ["amino_acid", "count", "percentage"],
                    [
                        (
                            token,
                            cterm_counts[token],
                            f"{100.0 * cterm_counts[token] / total_cterm:.2f}",
                        )
                        for token in sorted(
                            cterm_counts, key=lambda t: -cterm_counts[t]
                        )
                    ],
                )
            if cov_n > 0:
                _write_tsv(
                    medians_path,
                    ["measure", "n_spectra", "median"],
                    [
                        (measure, stats["n_scored"], f"{stats['median']:.6f}")
                        for measure, stats in (
                            ("proportion_matched", coverage_stats),
                            ("proportion_ions_matched", ion_coverage_stats),
                        )
                        if stats
                    ],
                )
                cov_tsv_path = os.path.join(output_root, "fragment_coverage.tsv")
                _write_tsv(
                    cov_tsv_path,
                    [
                        "scan",
                        "filename",
                        "sequence",
                        "charge",
                        "n_peaks",
                        "n_matched",
                        "proportion_matched",
                        "n_ions_matched",
                        "n_ions_total",
                        "proportion_ions_matched",
                    ],
                    [
                        (
                            scan,
                            filename,
                            seq,
                            charge,
                            n_peaks,
                            n_matched,
                            f"{prop:.6f}",
                            n_ions_matched,
                            n_ions_total,
                            (
                                ""
                                if (
                                    ion_prop := _ion_proportion(
                                        n_ions_matched, n_ions_total
                                    )
                                )
                                is None
                                else f"{ion_prop:.6f}"
                            ),
                        )
                        for (
                            scan,
                            filename,
                            seq,
                            charge,
                            n_peaks,
                            n_matched,
                            prop,
                            n_ions_matched,
                            n_ions_total,
                        ) in cov_results
                    ],
                )

            # -- Save PNG files -----------------------------------------------
            print("Saving figures ...", file=sys.stderr)

            def _save_fig(fig, rel_name):
                path = os.path.join(output_root, rel_name)
                fig.savefig(path, dpi=150)
                plt.close(fig)
                print(f"  Wrote {path}", file=sys.stderr)
                return rel_name

            charge_png = ""
            if charge_counts:
                charge_png = _save_fig(
                    _make_charge_fig(charge_counts), "charge_distribution.png"
                )

            peaks_png = ""
            if peak_counts_counter and peaks_stats:
                peaks_png = _save_fig(
                    _make_histogram_fig_from_counter(
                        peak_counts_counter,
                        xlabel="Number of peaks",
                        title=(
                            f"Peaks per spectrum (n={total_spectra:,},"
                            f" median={int(peaks_stats['median'])})"
                        ),
                    ),
                    "peak_counts.png",
                )

            lengths_png: str | None = None
            if length_counts and lengths_stats:
                n_lengths = sum(length_counts.values())
                lengths_png = _save_fig(
                    _make_histogram_fig_from_counter(
                        length_counts,
                        xlabel="Peptide length (residues)",
                        title=(
                            f"Peptide length distribution (n={n_lengths:,},"
                            f" median={int(lengths_stats['median'])})"
                        ),
                        integer_bins=True,
                    ),
                    "peptide_lengths.png",
                )

            cterm_png: str | None = None
            if cterm_counts:
                cterm_png = _save_fig(
                    _make_cterm_bar_fig(cterm_counts),
                    "cterm_aas.png",
                )

            coverage_png: str | None = None
            if cov_n > 0 and coverage_stats:
                coverage_png = _save_fig(
                    _make_histogram_fig_from_bins(
                        cov_bin_counts,
                        _cov_bin_edges,
                        xlabel="Proportion of intensity matched by b/y ions",
                        title=(
                            f"Fragment ion intensity coverage (n={cov_n:,},"
                            f" median={coverage_stats['median']:.3f})"
                        ),
                    ),
                    "fragment_coverage.png",
                )

            ion_coverage_png: str | None = None
            if ion_n > 0 and ion_coverage_stats:
                ion_coverage_png = _save_fig(
                    _make_histogram_fig_from_bins(
                        ion_bin_counts,
                        _cov_bin_edges,
                        xlabel="Proportion of b/y ions matched by a peak",
                        title=(
                            f"Fragment ion coverage (n={ion_n:,},"
                            f" median={ion_coverage_stats['median']:.3f})"
                        ),
                    ),
                    "ion_coverage.png",
                )

            # -- Build and write HTML -----------------------------------------
            print("Writing HTML ...", file=sys.stderr)
            html = _build_summary_html(
                mgf_file=str(mgf_file),
                total_spectra=total_spectra,
                n_with_charge=n_with_charge,
                n_with_seq=n_with_seq,
                charge_png=charge_png,
                charge_counts=charge_counts,
                peaks_png=peaks_png,
                peaks_stats=peaks_stats,
                lengths_png=lengths_png,
                lengths_stats=lengths_stats,
                coverage_png=coverage_png,
                coverage_stats=coverage_stats,
                ion_coverage_png=ion_coverage_png,
                ion_coverage_stats=ion_coverage_stats,
                mod_counts=mod_counts,
                cterm_counts=cterm_counts,
                cterm_png=cterm_png,
                tolerance=tolerance,
                tolerance_unit=tolerance_unit,
                max_charge=max_charge,
                neutral_losses=neutral_losses,
            )

            out_path = os.path.join(output_root, stem + ".html")
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(html)
            print(f"Wrote {out_path}", file=sys.stderr)
            print(f"Wrote {log_path}", file=sys.stderr)

        finally:
            sys.stderr = _real_stderr


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


COMMANDS = {
    "summarize": summarize_mgf,
    "charge-distribution": charge_distribution,
    "count-cterm-aas": cterm_aa_distribution,
    "fragment-coverage": fragment_coverage,
    "peak-counts": peak_counts,
    "peptide-lengths": peptide_lengths,
}


def main() -> None:
    fire.Fire(COMMANDS)
