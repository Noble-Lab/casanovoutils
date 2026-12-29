# Changelog

## Unreleased

### Changed

- `summarize_mgf fragment-coverage` and `summarize_mgf summarize`: the
  proportion of peak intensity matched now counts only b/y ions and their water
  and ammonia losses, isotope peaks included, the same ions as the proportion of
  b/y ions matched. It previously counted every neutral loss, so its values are
  lower than before.

### Added

- `casanovoutils filter_psms`: copy an annotated MGF file without the PSMs whose
  precursor charge or peptide length lies outside `--min_charge`/`--max_charge`
  or `--min_length`/`--max_length`. With `--ptm_map`, the `SEQ=` lines are first rewritten as
  `select_psms --ptm_map` does.
- `summarize_mgf summarize`: the median of each coverage measure is written to
  `coverage_medians.tsv`. The medians shown in the report are now exact rather
  than estimated from the histogram bins.
- `summarize_mgf fragment-coverage` and `summarize_mgf summarize`: a second
  coverage measure, the proportion of a peptide's theoretical b/y ions that
  are matched by a peak, alongside the existing proportion of peak intensity
  matched. It is written to the TSVs as `n_ions_matched`, `n_ions_total` and
  `proportion_ions_matched`, and plotted as `ion_coverage.png`
  (`--output_ion_plot` for the standalone command). An ion counts as matched
  if its own peak or its water or ammonia loss peak is present, isotope peaks
  included.
- `casanovoutils select_psms`: reduce PSM redundancy by randomly sampling up to
  `--max_psms` PSMs per precursor, spread over runs and, with `--manifest`,
  over experiments.
- `casanovoutils select_psms`: `--ptm_map` takes a table that rewrites
  modifications before the PSMs are grouped into precursors, so that peptides
  differing only in how an indistinguishable modification is written (for
  instance, two isobaric modifications of one residue, or a deamidated
  asparagine and an aspartate) count as one. The selected spectra carry the
  rewritten sequences, and the `--selected_tsv` table gains an
  `original_sequence` column.
- `casanovoutils plot spectrum` / `casanovoutils plot mirror`: plot an
  annotated spectrum, or a mirror plot of a predicted versus ground-truth
  annotation, from a Casanovo mzTab result and its peak file.
- `casanovoutils visualize_errors`: creates mirror plots of the top scoring
  incorrect predictions at the peptide level
- `preccov get_pc_df`: `--aa_restrict` (e.g. `I,L`) restricts
  amino-acid-level curves to ground-truth residues of the given types,
  including their modified forms (`L` keeps `[Acetyl]-L`). It applies after
  any I-to-L conversion and warns about types that match no residue.
- `preccov get_pc_df`: `--penalize_skipped_spectra` (default `true`, the
  previous behavior) keeps spectra with no prediction at score -1;
  `--penalize_skipped_spectra false` drops them instead.
- `casanovoutils mgf pipeline`: chain shuffle, downsample, and purge-redundant
  in a single command with each stage independently optional.
- `casanovoutils mgf purge-redundant`: remove near-duplicate peaks within each
  spectrum based on a configurable m/z epsilon threshold.
- `casanovoutils denovo`: subcommands for loading MGF and mzTab files into
  Polars DataFrames and joining them into a ground-truth table.
- `casanovoutils dump-residues dump`: export the default residue mass table.
- Module-level `COMMANDS` constants in each submodule, assembled into a single
  nested CLI via `casanovoutils.main`.
- `configure_logging` in package `__init__` is a no-op if already called,
  preventing duplicate handler registration when functions are composed.

### Changed

- `casanovoutils graphloss` now adds a learning-rate panel below the loss curve
  when learning-rate values are present in the input.
- `casanovoutils preccov get_pc_df` now decides whether a prediction is correct
  by mass-based alignment (`--cum_mass_threshold`, default 0.5 Da, and
  `--ind_mass_threshold`, default 0.1 Da) instead of exact token equality, so
  mass-equivalent residues such as I/L and N[Deamidated]/D count as matches.
  The matching helpers are ported from Casanovo, which is no longer a
  dependency.
- Boolean CLI flags accept `true` and `false` in any case; other strings are
  rejected instead of being treated as true.
- Renamed `mgf` to `mgfutils`. Existing commands such as
  `casanovoutils mgf shuffle` should now be invoked as
  `casanovoutils mgfutils shuffle`.
- Removed `downsample` subcommand under `mgfutils`
- `preccov get_pc_df --aa_level` now pairs each ground-truth residue with
  at most one predicted residue by prefix/suffix mass matching, with one row
  per ground-truth residue, ranked by the score of the paired predicted
  residue (-1 if none), instead of aligning sequences with gaps. Two
  residues pair when the masses of the residues *before* them (prefix pass)
  or *after* them (suffix pass) differ by less than `--cum_mass_threshold`.
  As in Casanovo, the suffix pass runs only from the first residue the
  prefix pass gets wrong, and a residue is correct if either pass pairs it
  correctly; each predicted residue is paired at most once. Unlike Casanovo, which compares masses including
  the current residue, a substituted residue of a different mass is still
  paired, so it is ranked by its predicted score rather than at -1. The alignment code
  (`casanovoutils.align`, `align_and_explode`, `mutate_row_as_dict`, and the
  `--align_tie_beak_suffix` option) is removed.
- `GraphPrecCov` reports the average precision as the mean precision over
  all coverage levels (new `average_precision`) instead of integrating with
  `np.trapz`; on the evenly spaced coverage grid the two differ by at most
  1/n. New `precision_at_coverage` gives the precision at a coverage level.
- `preccov get_pc_df`: identical tokens always match again, so
  `--ind_mass_threshold 0` evaluates residues by exact token identity (K and
  Q distinct; I and L distinct too when combined with
  `--replace_isoleucine_with_leucine False`, since otherwise I is rewritten
  as L before matching). Previously a match required a mass
  difference strictly below the threshold, so a threshold of 0 matched
  nothing.
- All CLI entry points consolidated into a single `casanovoutils` command with
  nested subcommands (`mgf`, `denovo`, `dump-residues`). The previous separate
  entry points (`graph-prec-cov`, `downsample-ms`, `mgf-utils`,
  `casanovo-utils`) are removed.
- `write_spectra` now converts `PathLike` paths to `str` before passing to
  `pyteomics.mgf.write`, fixing a `PosixPath` compatibility bug.
- `shuffle` no longer writes the output file twice.
