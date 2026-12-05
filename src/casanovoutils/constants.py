"""
Shared constants for column names and sentinel values used across the package.
"""

import logging
from typing import Optional

import polars as pl


class Constants:
    """
    Global constants for column names and sentinel values.

    ground_truth_sequence_column : str
        Name of the column holding ground truth peptide sequences.
    aa_scores_column : str
        Canonical name of the column holding per-amino-acid score strings
        (``"mztab_opt_global_aa_scores"``).  Use
        :meth:`get_aa_scores_column` to detect whichever variant is
        present in a DataFrame loaded from an mzTab file.
    aa_scores_column_legacy : str
        Legacy column name emitted by older versions of pyteomics
        (``"mztab_opt_ms_run[1]_aa_scores"``), kept for backwards
        compatibility with code that referenced the old constant value.
    pep_score_column : str
        Name of the column holding peptide-level search engine scores.
    aa_idx_column : str
        Name of the column holding per-amino-acid positional indices,
        added when PSMs are exploded to one row per ground-truth residue.
        The index is the residue's 0-based position in the ground-truth
        sequence, not in the prediction: after an insertion or deletion
        it differs from the paired predicted residue's position, so it
        must not be used to index predicted tokens or scores.
    precision_column : str
        Name of the column holding cumulative precision values computed
        by ``calc_precision_coverage``.
    coverage_column : str
        Name of the column holding cumulative coverage values computed
        by ``calc_precision_coverage``.
    proforma_column : str
        Name of the mzTab column holding the ProForma peptidoform sequence.
    min_score : float
        Sentinel score for missing predictions: skipped spectra (with
        ``penalize_skipped_spectra``) and residues without a per-residue
        score.
    """

    ground_truth_sequence_column: str = "mgf_seq"
    aa_scores_column: str = "mztab_opt_global_aa_scores"
    aa_scores_column_legacy: str = "mztab_opt_ms_run[1]_aa_scores"
    pep_score_column: str = "mztab_search_engine_score[1]"
    aa_idx_column: str = "pc_aa_idx"
    precision_column: str = "pc_precision"
    coverage_column: str = "pc_coverage"
    proforma_column: str = (
        "mztab_opt_global_cv_MS:1003169_proforma_peptidoform_sequence"
    )
    predicted_tokens: str = "mztab_tokens"
    ground_truth_tokens: str = "mgf_tokens"
    min_score: float = -1.0

    @staticmethod
    def get_spectrum_id_column(df: pl.DataFrame) -> Optional[str]:
        """Return the first column present that identifies a spectrum, or None."""
        for candidate in ("mztab_spectra_ref", "mgf_title", "mgf_scans", "mgf_scan"):
            if candidate in df.columns:
                return candidate
        return None

    @staticmethod
    def get_aa_scores_column(df: pl.DataFrame) -> str:
        """
        Determine the name of the per-amino-acid scores column.

        The mzTab spec requires optional columns that apply globally to be named
        ``opt_global_*``.  Older versions of pyteomics incorrectly expanded these
        to ``opt_ms_run[1]_*``; newer versions preserve the spec-correct name.
        This method checks for both conventions so that casanovoutils works
        regardless of the pyteomics version used to read the mzTab file.

        Parameters
        ----------
        df : pl.DataFrame
            A DataFrame expected to contain one of
            ``"mztab_opt_global_aa_scores"`` or
            ``"mztab_opt_ms_run[1]_aa_scores"``.

        Returns
        -------
        str
            The name of the per-amino-acid scores column present in *df*.

        Raises
        ------
        ValueError
            If neither :attr:`aa_scores_column` nor
            :attr:`aa_scores_column_legacy` is found in *df*.
        """
        if Constants.aa_scores_column in df.columns:
            return Constants.aa_scores_column
        if Constants.aa_scores_column_legacy in df.columns:
            return Constants.aa_scores_column_legacy
        raise ValueError(
            "Cannot find per-amino-acid scores column in DataFrame. "
            f"Expected '{Constants.aa_scores_column}' (mzTab spec opt_global_* name, "
            f"current pyteomics) or '{Constants.aa_scores_column_legacy}' "
            "(legacy opt_ms_run[1]_* expansion from older pyteomics). "
            f"Found columns: {df.columns}"
        )

    @staticmethod
    def get_pred_sequence_column(df: pl.DataFrame) -> str:
        """
        Determine the name of the predicted sequence column.

        Checks for ProForma-formatted prediction columns first (preferred,
        because they carry modification annotations), falling back to the
        plain mzTab sequence column if none is found. The fallback logs a
        warning, since ``mztab_sequence`` has no modification annotations.

        Two ProForma column naming conventions are supported:

        - ``"mztab_opt_global_cv_MS:1003169_proforma_peptidoform_sequence"``
          — written by current Casanovo (uses the CV-term name and the
          spec-correct ``opt_global_*`` prefix).
        - ``"mztab_opt_ms_run[1]_proforma"`` — written by older Casanovo
          versions.

        Parameters
        ----------
        df : pl.DataFrame
            A DataFrame expected to contain one of
            ``"mztab_opt_global_cv_MS:1003169_proforma_peptidoform_sequence"``,
            ``"mztab_opt_ms_run[1]_proforma"``, or ``"mztab_sequence"``.

        Returns
        -------
        str
            The name of the predicted sequence column.
        """
        cv_col = "mztab_opt_global_cv_MS:1003169_proforma_peptidoform_sequence"
        if cv_col in df.columns:
            return cv_col
        if "mztab_opt_ms_run[1]_proforma" in df.columns:
            return "mztab_opt_ms_run[1]_proforma"
        logging.warning(
            "No ProForma prediction column found. Using 'mztab_sequence', which "
            "has no modification annotations, so modified peptides are scored "
            "as unmodified."
        )
        return "mztab_sequence"
