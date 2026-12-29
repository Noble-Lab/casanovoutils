# CLI Reference

casanovoutils installs a single `casanovoutils` command with nested
subcommands. All subcommands are built with
[Python Fire](https://github.com/google/python-fire), which means:

- Boolean flags can be passed as `--flag` (True) or `--noflag` (False).
- Positional arguments can also be passed as keyword arguments.

The top-level key for each group is the bare module name. The full structure is:

```text
casanovoutils
├── mgfutils        — MGF file processing
│   ├── pipeline
│   ├── shuffle
│   ├── spectra-per-peptide
│   ├── downsample-spectra
│   └── purge-redundant
├── mzmlutils       — mzML file sampling (writes MGF)
├── denovoutils     — Load PSM data into DataFrames
│   ├── get_mgf_psms
│   ├── get_mztab
│   └── get_groundtruth
├── preccov         — Precision-coverage evaluation
│   ├── get_pc_df
│   └── graph_prec_cov
├── summarize_mgf   — MGF file statistics and HTML reports
│   ├── summarize
│   ├── charge-distribution
│   ├── fragment-coverage
│   ├── peak-counts
│   └── peptide-lengths
├── datasets        — Create train/val/test splits from MGF files
├── filter_psms     — Remove PSMs outside a range of charges or peptide lengths
├── graphloss       — Plot Casanovo training/validation loss curves
├── residues        — Residue mass table utilities
├── select_psms     — Sample PSMs per precursor across experiments and runs
└── visualize_errors — Mirror plots of top-k incorrectly predicted spectra
```

---

## `casanovoutils mgfutils`

Process MGF spectrum files.

### `pipeline`

Run spectra through an optional chain of processing stages in order:
shuffle → spectra-per-peptide → purge redundant peaks. Each stage is skipped when
its enabling parameter is omitted.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `spectra` | path | required | Input MGF file path |
| `--outfile` | path | `None` | Output MGF file path |
| `--do_shuffle` | bool | `True` | Shuffle spectra |
| `--downsample_k` | int | `None` | Max spectra per peptide (skip if omitted) |
| `--purge_epsilon` | float | `None` | Min m/z gap to keep a peak in Da (skip if omitted) |
| `--random_seed` | int | `42` | Random seed for shuffle and spectra-per-peptide |

**Examples:**

```bash
# Shuffle only (default; no extra flags needed)
casanovoutils mgfutils pipeline input.mgf --outfile out.mgf

# Cap at 2 spectra per peptide, no shuffle
casanovoutils mgfutils pipeline input.mgf --outfile out.mgf --nodo_shuffle --downsample_k 2

# Full pipeline
casanovoutils mgfutils pipeline input.mgf --outfile out.mgf \
  --downsample_k 3 --purge_epsilon 0.001
```

---

### `shuffle`

Read all spectra and return them in a shuffled order.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `spectra` | path | required | Input MGF file path |
| `--outfile` | path | `None` | Output MGF file path |
| `--random_seed` | int | `42` | Random seed for reproducibility |

**Example:**

```bash
casanovoutils mgfutils shuffle input.mgf --outfile shuffled.mgf
```

---

### `spectra-per-peptide`

Reservoir-sample up to `k` spectra per peptide in a single streaming pass.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `spectra` | path | required | Input MGF file path |
| `--k` | int | `1` | Maximum spectra per peptide |
| `--outfile` | path | `None` | Output MGF file path |
| `--precursor` | bool | `False` | Group by peptide sequence *and* charge state (same peptide in different charge states treated as separate groups) |
| `--ignore_mods` | bool | `False` | Strip ProForma bracketed modification annotations before grouping (modified and unmodified forms counted together) |
| `--random_seed` | int | `42` | Random seed for reproducibility |

**Example:**

```bash
casanovoutils mgfutils spectra-per-peptide input.mgf --outfile sampled.mgf --k 3
```

---

### `downsample-spectra`

Downsample an MGF file to a target number or proportion of spectra using an
adaptive two-pass streaming approach that guarantees exactly `k` spectra.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `input_file` | path | required | Input MGF file |
| `output_file` | path | required | Output MGF file (must differ from input) |
| `--downsample_type` | str | `"number"` | `"number"` (exact count) or `"proportion"` |
| `--downsample_rate` | float | `100` | Target count (integer) or proportion in `(0, 1]` |
| `--random_seed` | int | `42` | Random seed for reproducibility |

**Examples:**

```bash
# Keep exactly 1000 spectra
casanovoutils mgfutils downsample-spectra input.mgf out.mgf \
  --downsample_type number --downsample_rate 1000

# Keep 20 % of spectra
casanovoutils mgfutils downsample-spectra input.mgf out.mgf \
  --downsample_type proportion --downsample_rate 0.2
```

---

### `purge-redundant`

Sort peaks by m/z and remove any peak whose m/z differs from the previous
peak by less than `epsilon`.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `spectra` | path | required | Input MGF file path |
| `--epsilon` | float | `~1.19e-7` | Minimum m/z separation in Da to keep a peak |
| `--outfile` | path | `None` | Output MGF file path |

**Example:**

```bash
casanovoutils mgfutils purge-redundant input.mgf --outfile purged.mgf --epsilon 0.005
```

---

## `casanovoutils mzmlutils`

Sample a proportion of spectra from an mzML file and write the result as MGF.

Reads the file in chunks of `buffer_size` spectra and draws `round(k ×
chunk_size)` spectra from each chunk at random, without replacement, in a
single streaming pass.  Precursor m/z, charge state, and retention time are
carried through to the output MGF when present in the source file.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `input_file` | path | required | Input mzML file |
| `k` | float | required | Proportion of spectra to sample; must be in (0, 1) |
| `outfile` | path | required | Output MGF file path (must have `.mgf` extension) |
| `--buffer_size` | int | `1000` | Spectra read per I/O chunk |
| `--random_seed` | int | `42` | Random seed for reproducibility |

> **Note on count accuracy:** the final sample count equals
> `sum(round(k × b) for b in buffers)`, which can differ slightly from
> `round(k × total)` due to per-buffer rounding.  Use a `buffer_size` large
> relative to `1 / k` to minimise this effect.
>
> **mzML output:** not supported directly.  If you need mzML output, convert
> the MGF result with [msConvert](https://proteowizard.sourceforge.io/).

**Examples:**

```bash
# Sample 10 % of spectra
casanovoutils mzmlutils input.mzML 0.1 sampled.mgf

# Sample 25 % with a 5 000-spectrum buffer
casanovoutils mzmlutils input.mzML 0.25 sampled.mgf --buffer_size 5000

# Reproducible run with a fixed seed
casanovoutils mzmlutils input.mzML 0.5 sampled.mgf --random_seed 123
```

---

## `casanovoutils denovoutils`

Load and join PSM data from MGF and mzTab files into Polars DataFrames.

### `get_mgf_psms`

Load spectrum metadata from an MGF file.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `mgf_path` | path | required | Input MGF file |
| `--out_path` | path | `None` | Output file path (`.parquet`, `.csv`, or `.tsv`) |
| `--meta_data_only` | bool | `True` | Exclude m/z and intensity arrays from output |

**Example:**

```bash
casanovoutils denovoutils get_mgf_psms input.mgf --out_path psms.parquet
```

---

### `get_mztab`

Load the spectrum match table from an mzTab file.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `mztab_path` | path | required | Input mzTab file |
| `--out_path` | path | `None` | Output file path (`.parquet`, `.csv`, or `.tsv`) |

**Example:**

```bash
casanovoutils denovoutils get_mztab results.mztab --out_path matches.parquet
```

---

### `get_groundtruth`

Join MGF PSM metadata with mzTab predictions into a single DataFrame.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `mgf_path` | path | required | Input MGF file |
| `mztab_path` | path | required | Input mzTab file |
| `--out_path` | path | `None` | Output file path (`.parquet`, `.csv`, or `.tsv`) |

**Example:**

```bash
casanovoutils denovoutils get_groundtruth input.mgf results.mztab \
  --out_path groundtruth.parquet
```

---

## `casanovoutils preccov`

Compute and plot precision-coverage curves from PSM predictions.

### `get_pc_df`

Build a precision-coverage DataFrame from predicted and ground-truth PSMs.
Accepts a pre-built ground-truth DataFrame or the raw MGF and mzTab paths.

Every residue token in the predicted and ground truth sequences must be in
the residue map, or the command stops with an error naming the tokens; pass
`--residues_path` with a file that includes them.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `--ground_truth_df` | path | `None` | Pre-built ground-truth DataFrame |
| `--mgf_df` | path | `None` | MGF PSM DataFrame (required if `ground_truth_df` is omitted) |
| `--mztab_df` | path | `None` | mzTab DataFrame (required if `ground_truth_df` is omitted) |
| `--residues_path` | path | `None` | Custom residue mass YAML; uses bundled file if omitted |
| `--replace_isoleucine_with_leucine` | bool | `True` | Treat I and L as equivalent |
| `--aa_level` | bool | `False` | Evaluate each ground-truth amino acid rather than each peptide: each is paired with at most one predicted residue whose preceding (or following) residues have a mass within `--cum_mass_threshold` of its own, and is correct if that predicted residue matches it; it is ranked by that residue's score, and an unpaired residue gets score -1 |
| `--out_path` | path | `None` | Output file path for the resulting DataFrame |
| `--cum_mass_threshold` | float | `0.5` | Prefix/suffix mass tolerance (Da) for matching predicted to ground-truth residues |
| `--ind_mass_threshold` | float | `0.1` | Maximum mass difference (Da) for two different residues to match; the default lets I/L and K/Q match, `0` requires an exact token match (use with `--replace_isoleucine_with_leucine False` to evaluate I and L as distinct) |
| `--aa_restrict` | str or list | `None` | With `--aa_level`, keep only ground-truth residues of these types (e.g. `I,L`). A single letter also keeps its modified forms, including N-terminally modified ones (`L` keeps `[Acetyl]-L`). Applied after I is converted to L (if `--replace_isoleucine_with_leucine`); a type matching no residue logs a warning, and a type listed twice is an error |
| `--penalize_skipped_spectra` | bool | `True` | Keep spectra with no prediction (e.g. skipped by Casanovo) with score -1, so they count as incorrect and coverage is relative to all ground-truth spectra; `false` drops them |

**Example:**

```bash
casanovoutils preccov get_pc_df \
  --mgf_df psms.parquet --mztab_df matches.parquet \
  --out_path pc.parquet
```

---

### `graph_prec_cov`

Plot precision-coverage curves from one or more pre-computed DataFrames.
Each file is plotted as a separate series labelled by its file stem.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `*pc_df_paths` | path(s) | required | One or more precision-coverage DataFrames |
| `--out_path` | path | `None` | Save the figure to this path (e.g. `.png`, `.pdf`) |

**Example:**

```bash
casanovoutils preccov graph_prec_cov run1.parquet run2.parquet \
  --out_path comparison.png
```

---

## `casanovoutils summarize_mgf`

Generate per-file statistics and visualisations for MGF files.

### `summarize`

Produce a self-contained HTML report for an MGF file covering charge
distribution, peak counts, peptide lengths, C-terminal amino acid distribution,
and fragment ion coverage.

The report carries two coverage plots, `fragment_coverage.png` (the proportion
of peak intensity matched by b/y ions) and `ion_coverage.png` (the proportion
of theoretical b/y ions matched by a peak); see
[`fragment-coverage`](#fragment-coverage) for how each is computed.

The median of each measure over the scored spectra is also written to
`coverage_medians.tsv` (columns `measure`, `n_spectra`, `median`), so that
other scripts can read it.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `mgf_file` | path | required | Input MGF file |
| `--output_root` | path | `"mgf_summary"` | Output directory; HTML file shares this basename |
| `--tolerance` | float | `0.05` | Fragment mass tolerance |
| `--tolerance_unit` | str | `"Da"` | Tolerance unit: `"ppm"` or `"Da"` |
| `--workers` | int | `1` | Parallel worker processes for coverage annotation |
| `--max_charge` | str | `"1less"` | Max fragment charge: `"max"` or `"1less"` |
| `--neutral_losses` | bool | `True` | Include water and ammonia losses in annotation |

**Example:**

```bash
casanovoutils summarize_mgf summarize input.mgf --output_root my_report \
  --tolerance 10 --tolerance_unit ppm --workers 4
```

---

### `count-cterm-aas`

Count C-terminal amino acid residues across annotated spectra (requires `SEQ=`).
Counts at PSM level (one tally per spectrum, not per unique peptide).  The full
residue token is reported, so a modified residue such as `K[+229.163]` is
counted separately from bare `K`.  Spectra without `SEQ=` are skipped.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `mgf_file` | path | required | Input MGF file (requires `SEQ=` in ProForma notation) |
| `--output_tsv` | path | `"cterm_aas.tsv"` | Output counts TSV (`amino_acid`, `count`, `percentage`) |
| `--output_plot` | path | `"cterm_aas.png"` | Output horizontal bar chart |

**Example:**

```bash
casanovoutils summarize_mgf count-cterm-aas input.mgf \
  --output_tsv cterm.tsv --output_plot cterm.png
```

---

### `charge-distribution`

Count and plot the charge state distribution across all spectra.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `mgf_file` | path | required | Input MGF file |
| `--output_tsv` | path | `"charge_distribution.tsv"` | Output counts TSV |
| `--output_plot` | path | `"charge_distribution.png"` | Output bar chart |

**Example:**

```bash
casanovoutils summarize_mgf charge-distribution input.mgf \
  --output_tsv charges.tsv --output_plot charges.png
```

---

### `fragment-coverage`

Annotate spectra with b/y ions and report two complementary measures of
fragment coverage:

- **Intensity coverage** (`proportion_matched`): the fraction of the
  spectrum's total peak intensity explained by matched b/y ions. This says
  how much of what was measured is accounted for.
- **Ion coverage** (`proportion_ions_matched`): the fraction of the peptide's
  theoretical b/y ions for which a peak was found. This says how much of the
  expected fragment ion series was actually seen.

The two answer different questions: a spectrum dominated by one intense,
correctly matched peak can have high intensity coverage and low ion coverage.

An ion counts as matched if a peak is annotated as the ion itself or as its
water or ammonia loss, isotope peaks included; a y5 seen only as y5-H2O still
counts. Both measures use only these ions: no other neutral loss is annotated,
because the rarer ones match too many peaks by chance. Each (ion, fragment charge) pair counts
once however many peaks carry it. The denominator is `2 * (n_residues - 1) *
k` ions, where *k* is the precursor charge with `--max_charge max`, or the
precursor charge minus one (at least 1) with `--max_charge 1less`. A
single-residue peptide has no fragments, so its `proportion_ions_matched` is
left empty and it is left out of the ion coverage histogram.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `mgf_file` | path | required | Annotated MGF file (requires `SEQ=` in ProForma notation) |
| `--tolerance` | float | `0.05` | Mass tolerance |
| `--tolerance_unit` | str | `"Da"` | Tolerance unit: `"ppm"` or `"Da"` |
| `--output_tsv` | path | `"fragment_coverage.tsv"` | Summary TSV |
| `--output_full_tsv` | path | `"fragment_coverage.full.tsv"` | Per-spectrum TSV |
| `--output_plot` | path | `"fragment_coverage.png"` | Intensity coverage histogram |
| `--output_ion_plot` | path | `"ion_coverage.png"` | Ion coverage histogram |
| `--workers` | int | `1` | Parallel worker processes |
| `--max_charge` | str | `"1less"` | Max fragment charge: `"max"` or `"1less"` |
| `--neutral_losses` | bool | `True` | Include water and ammonia losses |

The summary TSV holds `scan`, `filename`, `sequence`, `charge`, `n_peaks`,
`n_matched`, `proportion_matched`, `n_ions_matched`, `n_ions_total` and
`proportion_ions_matched`.

**Example:**

```bash
casanovoutils summarize_mgf fragment-coverage input.mgf \
  --tolerance 10 --tolerance_unit ppm --workers 4
```

---

### `peak-counts`

Histogram of the number of peaks per spectrum.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `mgf_file` | path | required | Input MGF file |
| `--output_tsv` | path | `"peak_counts.tsv"` | Output counts TSV |
| `--output_plot` | path | `"peak_counts.png"` | Output histogram |

**Example:**

```bash
casanovoutils summarize_mgf peak-counts input.mgf
```

---

### `peptide-lengths`

Histogram of peptide sequence lengths for annotated spectra (requires `SEQ=`).

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `mgf_file` | path | required | Input MGF file |
| `--output_tsv` | path | `"peptide_lengths.tsv"` | Output counts TSV |
| `--output_plot` | path | `"peptide_lengths.png"` | Output histogram |

**Example:**

```bash
casanovoutils summarize_mgf peptide-lengths input.mgf
```

---

## `casanovoutils datasets`

Create peptide-level train/validation/test splits from annotated MGF files.
Peptides are split 80 / 10 / 10 by unique sequence to prevent leakage between
splits.

The following output files are written:

- `<output_root>.{train,val,test}.mgf` — spectra assigned to each split
- `<output_root>.{train,val,test}.peptides.txt` — tab-separated modified and bare sequences
- `<output_root>.log.txt` — single run-level log with spectrum and peptide counts

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `*mgf_files` | path(s) | required | One or more annotated MGF files |
| `--output_root` | str | required | Base path for output files |
| `--spectra_per_precursor` | int | `None` | Cap spectra per (peptide, charge state) precursor from new input files |
| `--random_seed` | int | `42` | Random seed for reproducibility |
| `--overwrite` | bool | `False` | Overwrite existing output files |
| `--existing_splits` | paths | `None` | Tuple of existing (train, val, test) MGF paths to extend |
| `--combine_with_existing` | bool | `False` | Include existing spectra in output alongside new ones |
| `--mskb_format` | bool | `False` | Convert input sequences from MassIVE-KB PTM notation to ProForma before splitting |

**Examples:**

```bash
# Basic split
casanovoutils datasets input.mgf --output_root splits/run1

# Multiple input files, cap at 3 spectra per precursor
casanovoutils datasets a.mgf b.mgf --output_root splits/combined \
  --spectra_per_precursor 3

# Convert MassIVE-KB PTM notation to ProForma before splitting
casanovoutils datasets input.mgf --output_root splits/run1 --mskb_format
```

---

## `casanovoutils graphloss`

Read Casanovo log files and/or `metrics.csv` files and plot training and
validation loss curves.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `root` | str | required | Output file root; plot saved as `<root>.png` |
| `inputs` | path(s) | required | One or more Casanovo log or `metrics.csv` files |
| `--max_y` | float | `None` | Optional y-axis maximum |

**Example:**

```bash
casanovoutils graphloss run1_plot run1.log run2_metrics.csv --max_y 2.0
```

---

## `casanovoutils residues`

Copy the bundled residue mass YAML file to a specified path.  The file can
then be edited to add custom modifications or non-standard residues and passed
back to other tools via `--residues_path`.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `destination_path` | path | required | Destination path for the YAML file |

**Example:**

```bash
casanovoutils residues my_residues.yaml
```

---

## `casanovoutils filter_psms`

Copy an annotated MGF file without the PSMs whose precursor charge or peptide
length lies outside a range. Peptide length is the number of residues in the
`SEQ=` ProForma string; modifications do not add to it. Spectra without a
`SEQ=` field are not PSMs and are copied unchanged. When a charge limit is
given, a PSM whose charge is missing or ambiguous is removed. When a length
limit is given, a PSM whose `SEQ=` cannot be parsed is removed, and counted
separately. A log of the counts is printed.

Global header lines, before the first `BEGIN IONS`, are not copied to the
output. A global `CHARGE=` is therefore not applied: a PSM with no `CHARGE=` of
its own counts as missing its charge.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `mgf_file` | path | required | Annotated MGF file |
| `outfile` | path | required | Output MGF file; must differ from the input |
| `--min_charge`, `--max_charge` | int | `None` | Keep charges in this range, inclusive |
| `--min_length`, `--max_length` | int | `None` | Keep peptides with this many residues, inclusive |
| `--ptm_map` | path | `None` | Modification map, in the format of `select_psms --ptm_map`; sequences are rewritten with it before the length is checked |
| `--overwrite` | bool | `False` | Replace an existing output file |

```bash
casanovoutils filter_psms in.mgf out.mgf --min_charge 2 --max_charge 4 \
  --min_length 6 --max_length 50
```

---

## `casanovoutils select_psms`

Reduce PSM redundancy by sampling a limited number of PSMs per precursor.

A precursor is a peptide sequence, including its modifications, plus a charge
state. For each precursor, up to `max_psms` PSMs are chosen at random:

1. from different experiments, where possible;
2. failing that, from different runs within an experiment;
3. failing that, from different spectra within a run.

Once every experiment has been drawn from, further PSMs go to runs not yet
used, wherever they are, rather than being balanced across experiments: with
four PSMs over three runs of one experiment and one run of another, the result
is 3 and 1, not 2 and 2, because that draws on four runs rather than three.

Precursors with `max_psms` or fewer PSMs are kept whole. PSMs are not ranked or
filtered by score or q-value: filter the input beforehand. Spectra without a
`SEQ=` field or a single `CHARGE=` value are skipped and counted in the log.
Selected spectra are copied in input order, unchanged except for a `SEQ=` field
rewritten by `--ptm_map`; MGF global header lines are not preserved.

Without `--manifest`, every file is its own run and step 1 does not apply: the
PSMs are spread over runs, then over spectra within a run.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `*mgf_files` | path(s) | required | Annotated MGF files; omit when using `--manifest` |
| `--outfile` | path | required | Output MGF file; a log is written next to it, with suffix `.log` |
| `--manifest` | path | `None` | Tab-separated table naming the experiment of each run (see below); cannot be combined with `mgf_files` |
| `--max_psms` | int | `3` | Maximum number of PSMs per precursor |
| `--ignore_mods` | bool | `False` | Treat modified forms of a peptide as the same precursor |
| `--selected_tsv` | path | `None` | Also write a table of the selected PSMs, in output order: sequence, charge, experiment, run, scan, file and number of PSMs available (with `--ptm_map`, also the sequence as it was in the input, `original_sequence`); the experiment column is empty without `--manifest` |
| `--random_seed` | int | `42` | Seed for reproducible sampling |
| `--ptm_map` | path | `None` | Tab-separated table that rewrites modifications before the PSMs are grouped (see below) |

The manifest has a header and one row per MGF file. It is needed only to group
runs into experiments. Listing a file twice, or a run twice in one experiment,
is an error.

| Column | Description |
| --- | --- |
| `file` | Annotated MGF file, with peptides in `SEQ=` fields; relative paths are relative to the manifest |
| `experiment` | Name of the experiment the run belongs to |
| `run` | Optional run name (default: file name without extension) |

With `--ptm_map`, modifications are rewritten before the PSMs are grouped, so
that peptides that differ only in how an indistinguishable modification is
written count as one precursor. The selected spectra carry the rewritten
sequences. The table has a header and one row per rewrite; other columns are
ignored.

| Column | Description |
| --- | --- |
| `site` | A residue (one capital letter), `N-term` or `C-term` |
| `modification` | The modification as written between the brackets of `SEQ=`, e.g. `Ethyl` |
| `becomes_site` | The site after the rewrite; empty leaves it as it is. A residue can become another residue, but a terminus cannot become anything else |
| `becomes_modification` | The modification after the rewrite; empty removes it |

For example, `K`, `Ethyl`, `K`, `Dimethyl` merges two isobaric modifications of
lysine, and `N`, `Deamidated`, `D` with an empty last column writes a
deamidated asparagine as aspartate. Each row is applied once, so give the final
form: a row whose target is itself rewritten is an error. Sequences that are
not plain ProForma (for instance, with modified ranges or labile modifications)
are left as they are, and counted in the log; so are sequences in which one
residue carries two modifications that each turn it into a different residue.
A modification that stays on a residue that has changed is rewritten by the
row for the new residue. Modification names cannot contain brackets or control
characters.

**Examples:**

```bash
# Plain files: spread over runs only
casanovoutils select_psms a.mgf b.mgf --outfile selected.mgf

# Every MGF file in a directory
casanovoutils select_psms data/*.mgf --outfile selected.mgf

# With experiments, and a table of what was selected
casanovoutils select_psms --manifest manifest.tsv --outfile selected.mgf \
  --selected_tsv selected.tsv

# One PSM per precursor
casanovoutils select_psms --manifest manifest.tsv --outfile selected.mgf \
  --max_psms 1

# Merge isobaric modifications first
casanovoutils select_psms --manifest manifest.tsv --outfile selected.mgf \
  --ptm_map ptm_merges.tsv
```

---

## `casanovoutils visualize_errors`

Plot the top-k incorrectly predicted spectra from a Casanovo de novo
sequencing run.

Loads an annotated MGF file (with `SEQ=` fields in ProForma notation) and a
Casanovo mzTab output file, joins them on the spectrum index, and identifies
incorrect predictions using mass-based matching.  The top-k incorrect spectra
by Casanovo score are plotted as **mirror plots**: the predicted ProForma
sequence annotates the top panel and the ground truth ProForma sequence
annotates the mirrored bottom panel.  A text header on each figure shows rank,
score, charge, precursor m/z, Δm/z in Da and ppm, and scan number.

By default, isoleucine (I) and leucine (L) are treated as equivalent when
deciding whether a prediction is correct — they share the same monoisotopic
mass and cannot be distinguished by standard CID/HCD fragmentation.  Use
`--distinct_il` to treat them as distinct amino acids.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `mgf_file` | path | required | Annotated MGF file (`SEQ=` fields must be in ProForma notation) |
| `mztab_file` | path | required | Casanovo mzTab output file |
| `--output_dir` | path | `"visualize_errors"` | Directory for output PNG files and the log file |
| `--k` | int | `10` | Maximum number of spectra to plot |
| `--fragment_tol` | float | `0.05` | Fragment ion mass tolerance for b/y ion annotation |
| `--fragment_tol_mode` | str | `"Da"` | Tolerance unit: `"Da"` or `"ppm"` |
| `--ion_types` | str | `"by"` | Ion series to annotate, e.g. `"by"` or `"abcxyz"` |
| `--neutral_losses` | bool | `False` | Annotate NH₃ and H₂O neutral loss ions |
| `--distinct_il` | bool | `False` | Treat I and L as distinct amino acids when assessing correctness (by default they are considered equivalent) |
| `--overwrite` | bool | `False` | Overwrite output PNGs from a previous run |
| `--residues_path` | path | `None` | Custom residue mass YAML file; if omitted the bundled `residues.yaml` is used |

Each output PNG is named `rank_NNNN_scan_S.png`, where `NNNN` is the rank
(1 = highest-scoring incorrect prediction) and `S` is the scan number.  A
`visualize_errors.log` file is also written to `output_dir`.

**Examples:**

```bash
# Plot top 10 incorrect spectra with default settings
casanovoutils visualize_errors predictions.mgf casanovo.mztab \
  --output_dir error_plots/

# Plot top 5, treating I and L as distinct, with ppm tolerance
casanovoutils visualize_errors predictions.mgf casanovo.mztab \
  --output_dir error_plots/ --k 5 --distinct_il \
  --fragment_tol 20 --fragment_tol_mode ppm

# Include neutral loss annotations
casanovoutils visualize_errors predictions.mgf casanovo.mztab \
  --output_dir error_plots/ --neutral_losses
```
