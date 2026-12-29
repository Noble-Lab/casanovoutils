"""
Reduce PSM redundancy by sampling a limited number of PSMs per precursor.

Provides a single ``select_psms`` command that reads annotated MGF files, given
directly or through a manifest that also names the experiment each run belongs
to, and randomly selects up to ``max_psms`` PSMs per precursor (peptide plus
charge), spread over as many experiments, and then as many runs, as possible.
Modifications can first be merged or rewritten with a table (``ptm_map``), so
that peptides that differ only in how an indistinguishable modification is
written count as one precursor.
"""

import csv
import logging
import pathlib
import random
import re
from collections import Counter, defaultdict
from os import PathLike
from typing import Iterable, NamedTuple, Optional

import fire
import tqdm

from . import configure_logging
from .mgfutils import _group_key, _iter_raw_blocks
from .types import Commands

_CHARGE_RE = re.compile(r"\+?(\d+)\+?")

# A ProForma sequence of residues with bracketed modifications, with optional N- and
# C-terminal modifications. Anything else (ranges, labile or global modifications) is
# not rewritten.
_PLAIN_PROFORMA_RE = re.compile(
    r"(?:(?:\[[^\[\]]*\])+-)?(?:[A-Z](?:\[[^\[\]]*\])*)+(?:-(?:\[[^\[\]]*\])+)?"
)
_NTERM_RE = re.compile(r"^((?:\[[^\[\]]*\])+)-")
_CTERM_RE = re.compile(r"-((?:\[[^\[\]]*\])+)$")
_RESIDUE_RE = re.compile(r"([A-Z])((?:\[[^\[\]]*\])*)")
_MOD_RE = re.compile(r"\[([^\[\]]*)\]")
_SEQ_LINE_RE = re.compile(r"(?im)^([ \t]*SEQ[ \t]*=)[^\r\n]*")
_TERMINI = ("N-term", "C-term")

_SELECTED_COLUMNS = [
    "index",
    "sequence",
    "charge",
    "experiment",
    "run",
    "scan",
    "file",
    "n_available",
]


PtmMap = dict[tuple[str, str], tuple[str, Optional[str]]]


class _Ambiguous(Exception):
    """A residue matches more than one row that changes it into another residue."""


class Run(NamedTuple):
    """One input file: its path, its experiment and its run name.

    ``experiment`` is the empty string when no manifest was given, so that all
    runs belong to one unnamed experiment and the PSMs of a precursor are
    spread over runs alone.
    """

    path: pathlib.Path
    experiment: str
    name: str


class PSM(NamedTuple):
    """Location of a PSM: input file and zero-based position within it."""

    run: int
    spectrum: int


def runs_from_files(mgf_files: Iterable[PathLike]) -> list[Run]:
    """
    Treat each MGF file as its own run, with no experiment.

    Parameters
    ----------
    mgf_files : Iterable[PathLike]
        Annotated MGF files.

    Returns
    -------
    list[Run]
        One entry per file, in the given order, each with an empty experiment
        and the file name, without its extension, as the run name.

    Raises
    ------
    ValueError
        If no files are given or a file is listed twice.
    FileNotFoundError
        If a file does not exist.
    """
    runs: list[Run] = []
    seen: set[pathlib.Path] = set()
    for file in mgf_files:
        path = pathlib.Path(file)
        if not path.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        if path.resolve() in seen:
            raise ValueError(f"{path} is listed twice.")
        seen.add(path.resolve())
        runs.append(Run(path, "", path.stem))
    if not runs:
        raise ValueError("No MGF files given; pass files or --manifest.")
    return runs


def read_manifest(manifest: PathLike) -> list[Run]:
    """
    Read the table of annotated MGF files and their experiments.

    Parameters
    ----------
    manifest : PathLike
        Tab-separated file with a header and the columns ``file``,
        ``experiment`` and, optionally, ``run``. Relative paths are relative to
        the manifest's directory. Runs default to the file name without its
        extension.

    Returns
    -------
    list[Run]
        One entry per row, in file order.

    Raises
    ------
    ValueError
        If a column or value is missing, the manifest has no rows, or a file,
        or a run within an experiment, is listed twice.
    FileNotFoundError
        If a listed MGF file does not exist.
    """
    manifest = pathlib.Path(manifest)
    runs: list[Run] = []
    seen_files: set[pathlib.Path] = set()
    seen_runs: set[tuple[str, str]] = set()
    with open(manifest, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        missing = {"file", "experiment"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{manifest}: missing column(s) {sorted(missing)}.")
        for row in reader:
            where = f"{manifest}, line {reader.line_num}"
            file = (row["file"] or "").strip()
            experiment = (row["experiment"] or "").strip()
            if not file or not experiment:
                raise ValueError(f"{where}: empty file or experiment.")
            path = manifest.parent / file
            if not path.is_file():
                raise FileNotFoundError(f"{where}: no such file: {path}")
            name = (row.get("run") or "").strip() or path.stem
            if path.resolve() in seen_files:
                raise ValueError(f"{where}: {file} is listed twice.")
            if (experiment, name) in seen_runs:
                raise ValueError(
                    f"{where}: run {name!r} is listed twice in experiment "
                    f"{experiment!r}."
                )
            seen_files.add(path.resolve())
            seen_runs.add((experiment, name))
            runs.append(Run(path, experiment, name))
    if not runs:
        raise ValueError(f"{manifest}: no MGF files listed.")
    return runs


def read_ptm_map(ptm_map: PathLike) -> PtmMap:
    """
    Read the table that says how to rewrite modifications.

    Parameters
    ----------
    ptm_map : PathLike
        Tab-separated file with a header and the columns ``site``,
        ``modification``, ``becomes_site`` and ``becomes_modification``; other
        columns are ignored. ``site`` is a residue (one capital letter), or
        ``N-term`` or ``C-term``. ``modification`` is the modification as it is
        written in the SEQ= field, between the brackets, e.g. ``Ethyl``. In
        sequences, that modification on that site is replaced by
        ``becomes_modification`` on ``becomes_site``. An empty
        ``becomes_site`` leaves the site as it is, and an empty
        ``becomes_modification`` removes the modification. A residue can become
        another residue (``N``, ``Deamidated``, ``D``, empty writes an
        asparagine deamidation as aspartate); a terminus cannot become anything
        else. Each row is applied once, so the targets must be the final forms.

    Returns
    -------
    PtmMap
        ``{(site, modification): (new site, new modification or None)}``.

    Raises
    ------
    ValueError
        If a column or value is missing or malformed, a site and modification
        is listed twice, or the target of a row is itself rewritten.
    """
    ptm_map = pathlib.Path(ptm_map)
    result: PtmMap = {}
    with open(ptm_map, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        columns = {"site", "modification", "becomes_site", "becomes_modification"}
        missing = columns - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{ptm_map}: missing column(s) {sorted(missing)}.")
        for row in reader:
            where = f"{ptm_map}, line {reader.line_num}"
            site = (row["site"] or "").strip()
            mod = (row["modification"] or "").strip()
            new_site = (row["becomes_site"] or "").strip() or site
            raw_new_mod = row["becomes_modification"] or ""
            new_mod = raw_new_mod.strip() or None
            for name in (site, new_site):
                if name not in _TERMINI and not re.fullmatch(r"[A-Z]", name):
                    raise ValueError(
                        f"{where}: {name!r} is not a residue, N-term or C-term."
                    )
            if not mod:
                raise ValueError(f"{where}: empty modification.")
            for text in (mod, raw_new_mod):
                if re.search(r"[\[\]\x00-\x1f\x7f]", text):
                    raise ValueError(
                        f"{where}: modification {text!r} has a bracket or a control "
                        "character; give the name as it is written between the "
                        "brackets."
                    )
            if site in _TERMINI and new_site != site:
                raise ValueError(f"{where}: a terminal modification cannot move.")
            if site not in _TERMINI and new_site in _TERMINI:
                raise ValueError(f"{where}: a residue cannot become a terminus.")
            if (site, mod) in result:
                raise ValueError(f"{where}: {mod} on {site} is listed twice.")
            result[site, mod] = (new_site, new_mod)
    for (site, mod), target in result.items():
        if target != (site, mod) and target in result and result[target] != target:
            raise ValueError(
                f"{ptm_map}: {mod} on {site} becomes {target[1]} on {target[0]}, "
                "which is itself rewritten; give the final form."
            )
    return result


def convert_ptms(seq: str, ptm_map: PtmMap) -> Optional[str]:
    """
    Rewrite the modifications of a ProForma sequence with a modification map.

    Parameters
    ----------
    seq : str
        ProForma sequence, with modifications between brackets.
    ptm_map : PtmMap
        As returned by ``read_ptm_map``.

    Returns
    -------
    str or None
        The rewritten sequence, which is ``seq`` itself when nothing changes, or
        ``None`` if ``seq`` cannot be rewritten: it is not a plain ProForma
        sequence (for instance, it has modified ranges or labile modifications),
        or one residue carries two modifications that each turn it into another
        residue, so that the result would be ambiguous.
    """
    if not _PLAIN_PROFORMA_RE.fullmatch(seq):
        return None

    def terminal(site: str, tags: str) -> str:
        mods = []
        for mod in _MOD_RE.findall(tags):
            new = ptm_map.get((site, mod), (site, mod))[1]
            if new:
                mods.append(new)
        return "".join(f"[{mod}]" for mod in mods)

    def residue_token(match: re.Match) -> str:
        residue, tags = match.groups()
        mods = _MOD_RE.findall(tags)
        changing = [
            ptm_map[residue, mod][0]
            for mod in mods
            if (residue, mod) in ptm_map and ptm_map[residue, mod][0] != residue
        ]
        if len(changing) > 1:
            raise _Ambiguous
        new_residue = changing[0] if changing else residue
        kept = []
        for mod in mods:
            # A modification is rewritten once: by its own row on the original
            # residue or, failing that, by the row for the residue it ends up on.
            row = ptm_map.get((residue, mod)) or ptm_map.get((new_residue, mod))
            if row and row[0] != new_residue:
                # The row would also move the modification to another residue,
                # which cannot be done on top of the change already made.
                raise _Ambiguous
            new_mod = row[1] if row else mod
            if new_mod:
                kept.append(new_mod)
        return new_residue + "".join(f"[{mod}]" for mod in kept)

    body = seq
    nterm = cterm = ""
    if match := _NTERM_RE.match(body):
        nterm = terminal("N-term", match.group(1))
        nterm = f"{nterm}-" if nterm else ""
        body = body[match.end() :]
    if match := _CTERM_RE.search(body):
        cterm = terminal("C-term", match.group(1))
        cterm = f"-{cterm}" if cterm else ""
        body = body[: match.start()]
    try:
        return nterm + _RESIDUE_RE.sub(residue_token, body) + cterm
    except _Ambiguous:
        return None


def _header(block: str) -> dict[str, str]:
    """Return the ``KEY=value`` lines of a raw MGF block, with upper-case keys."""
    header = {}
    for line in block.splitlines()[1:]:
        if line[:1].isdigit():
            break
        key, sep, value = line.partition("=")
        if sep:
            header.setdefault(key.strip().upper(), value.strip())
    return header


def _parse_charge(charge: Optional[str]) -> Optional[int]:
    """Return a single positive charge, or ``None`` if missing or ambiguous."""
    match = _CHARGE_RE.fullmatch(charge or "")
    return (int(match.group(1)) or None) if match else None


def sample_psms(
    psms: Iterable[PSM], runs: list[Run], max_psms: int, rng: random.Random
) -> list[PSM]:
    """
    Sample up to ``max_psms`` PSMs of one precursor.

    PSMs are drawn one at a time. Each draw prefers a run used least so far
    and, among those, an experiment used least so far, so that new experiments
    come first, then new runs, then further spectra of a used run. Ties are
    broken at random: first the experiment, then the run, then the spectrum.

    Comparing the run before the experiment never costs an experiment, since a
    run of an unused experiment is itself unused and so wins on both counts. It
    does mean that, once every experiment has been used, a run not yet used is
    preferred to balancing the experiments: with four PSMs over three runs of
    one experiment and one run of another, the result is 3 and 1, not 2 and 2,
    because that draws on four runs rather than three.

    Parameters
    ----------
    psms : Iterable[PSM]
        All PSMs of the precursor.
    runs : list[Run]
        Manifest rows that the PSMs refer to.
    max_psms : int
        Maximum number of PSMs to select.
    rng : random.Random
        Random number generator.

    Returns
    -------
    list[PSM]
        The selected PSMs.
    """
    psms = list(psms)
    if len(psms) <= max_psms:
        return psms

    available: dict[int, list[PSM]] = defaultdict(list)
    for psm in psms:
        available[psm.run].append(psm)
    used_runs: Counter = Counter()
    used_experiments: Counter = Counter()
    selected = []
    for _ in range(max_psms):
        usage = {
            run: (used_runs[run], used_experiments[runs[run].experiment])
            for run in available
        }
        least = min(usage.values())
        by_experiment = defaultdict(list)
        for run, use in usage.items():
            if use == least:
                by_experiment[runs[run].experiment].append(run)
        experiment = rng.choice(list(by_experiment))
        run = rng.choice(by_experiment[experiment])
        candidates = available[run]
        selected.append(candidates.pop(rng.randrange(len(candidates))))
        if not candidates:
            del available[run]
        used_runs[run] += 1
        used_experiments[experiment] += 1
    return selected


def check_distinct(outputs: list[pathlib.Path], inputs: list[pathlib.Path]) -> None:
    """
    Check that no output names an input, or another output.

    Opening an output truncates it, so this must run before any is opened.
    Paths that exist are compared by file identity, since two names can be
    hard links to one file and then resolve differently; paths that do not
    exist yet are compared by their resolved names, ignoring case, since some
    filesystems (the macOS default among them) would make them one file.

    Parameters
    ----------
    outputs : list[pathlib.Path]
        Files that will be written.
    inputs : list[pathlib.Path]
        Files that will be read.

    Raises
    ------
    ValueError
        If two of the paths name the same file.
    """

    def key(path: pathlib.Path):
        try:
            info = path.stat()
            return (info.st_dev, info.st_ino)
        except OSError:
            return str(path.resolve()).casefold()

    seen: dict = {}
    for path in outputs + inputs:
        other = seen.get(key(path))
        if other is not None:
            named = f"the same file is used twice ({path})"
            if other != path:
                named = f"{path} and {other} are the same file"
            raise ValueError(
                f"{named}: the output, log and table files must "
                "differ from each other and from the input files."
            )
        seen[key(path)] = path


def select_psms(
    *mgf_files: PathLike,
    outfile: PathLike,
    manifest: Optional[PathLike] = None,
    max_psms: int = 3,
    ignore_mods: bool = False,
    selected_tsv: Optional[PathLike] = None,
    random_seed: int = 42,
    ptm_map: Optional[PathLike] = None,
) -> None:
    """
    Reduce PSM redundancy by sampling a limited number of PSMs per precursor.

    A precursor is a peptide sequence, including its modifications, plus a
    charge state. For each precursor, up to max_psms PSMs are chosen at random:
    from different experiments, where possible; failing that, from different
    runs within an experiment; failing that, from different spectra within a
    run. Precursors with max_psms or fewer PSMs are kept whole.

    Once every experiment has been drawn from, further PSMs go to runs not yet
    used, wherever they are, rather than being balanced across experiments. Two
    PSMs from one experiment but different runs are preferred to two from one
    run, because runs rank above spectra.

    Without a manifest, every file is its own run and there are no experiments:
    the PSMs are spread over runs, then over spectra within a run.

    With ptm_map, modifications are rewritten before the PSMs are grouped, so that
    peptides that differ only in how an indistinguishable modification is
    written, such as two isobaric modifications of one residue, count as one
    precursor. The selected spectra carry the rewritten sequences.

    PSMs are not ranked or filtered by score or q-value: filter the input
    beforehand. Spectra without a SEQ= field or a single CHARGE= value are
    skipped and counted in the log. Selected spectra are copied in input order,
    unchanged except for a SEQ= field rewritten by ptm_map; MGF global header
    lines are not preserved.

    Parameters
    ----------
    *mgf_files : PathLike
        Annotated MGF files, with peptides in SEQ= fields. Omit these when
        using manifest.
    outfile : PathLike
        Output MGF file. A log is written next to it, with suffix .log.
    manifest : PathLike, optional
        Tab-separated file with a header and one row per spectrum file, naming
        the experiment each run belongs to. Columns: file (annotated MGF file;
        relative paths are relative to the manifest), experiment (name of the
        experiment the run belongs to) and, optionally, run (default: file name
        without extension). Listing a file twice, or a run twice in one
        experiment, is an error. Cannot be combined with mgf_files.
    max_psms : int, default=3
        Maximum number of PSMs per precursor.
    ignore_mods : bool, default=False
        Treat modified forms of a peptide as the same precursor.
    selected_tsv : PathLike, optional
        Also write a table of the selected PSMs, in output order: sequence,
        charge, experiment, run, scan, file and number of PSMs available, and
        with ptm_map the sequence as it was in the input (original_sequence).
        Without a manifest, the experiment column is empty.
    random_seed : int, default=42
        Seed for reproducible sampling.
    ptm_map : PathLike, optional
        Tab-separated file that says how to rewrite modifications before the
        PSMs are grouped. Columns: site (a residue, N-term or C-term),
        modification (as written in SEQ=), becomes_site and
        becomes_modification (both may be empty: the site is then unchanged, or
        the modification is removed). For instance, a row with site K,
        modification Ethyl and becomes_modification Dimethyl merges the two
        isobaric modifications; N, Deamidated, D and an empty last column writes
        deamidated asparagine as aspartate. Each row is applied once, so give
        the final form. Sequences that are not plain ProForma (for instance,
        with modified ranges) are left as they are, and counted in the log.
    """
    if isinstance(max_psms, bool) or not isinstance(max_psms, int) or max_psms < 1:
        raise ValueError(f"--max_psms must be a positive integer, got {max_psms!r}.")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise ValueError(f"--random_seed must be an integer, got {random_seed!r}.")
    if mgf_files and manifest is not None:
        raise ValueError("Pass either MGF files or --manifest, not both.")
    runs = (
        read_manifest(manifest) if manifest is not None else runs_from_files(mgf_files)
    )
    conversions = read_ptm_map(ptm_map) if ptm_map is not None else None

    outfile = pathlib.Path(outfile)
    log_file = outfile.with_suffix(".log")
    outputs = [outfile, log_file]
    if selected_tsv is not None:
        selected_tsv = pathlib.Path(selected_tsv)
        # It is written last, so a bad path would otherwise waste the whole run.
        if not selected_tsv.parent.is_dir():
            raise FileNotFoundError(f"no such directory: {selected_tsv.parent}")
        outputs.append(selected_tsv)
    inputs = [run.path for run in runs]
    if manifest is not None:
        inputs.append(pathlib.Path(manifest))
    if ptm_map is not None:
        inputs.append(pathlib.Path(ptm_map))
    check_distinct(outputs, inputs)

    file_handler = configure_logging(log_file)
    try:
        experiments = {run.experiment for run in runs} - {""}
        logging.info(
            "Selecting up to %d PSMs per precursor from %d runs%s "
            "(ignore_mods=%s, random_seed=%d)",
            max_psms,
            len(runs),
            f" in {len(experiments)} experiments" if experiments else "",
            ignore_mods,
            random_seed,
        )

        # First pass: record where each precursor's PSMs are.
        precursors: dict[tuple[str, str], list[PSM]] = defaultdict(list)
        n_psms = n_skipped = n_converted = n_unconvertible = 0
        for i, run in enumerate(tqdm.tqdm(runs, desc="Reading PSMs", unit="run")):
            for j, block in enumerate(_iter_raw_blocks([run.path])):
                header = _header(block)
                charge = _parse_charge(header.get("CHARGE"))
                if not header.get("SEQ") or charge is None:
                    n_skipped += 1
                    continue
                seq = header["SEQ"]
                if conversions is not None:
                    new_seq = convert_ptms(seq, conversions)
                    if new_seq is None:
                        n_unconvertible += 1
                    else:
                        n_converted += new_seq != seq
                        seq = new_seq
                key = _group_key(
                    {"params": {"seq": seq, "charge": charge}},
                    precursor=True,
                    ignore_mods=ignore_mods,
                )
                precursors[key].append(PSM(i, j))
                n_psms += 1
        if n_skipped:
            logging.warning(
                "Skipped %d spectra without a SEQ= field or a single CHARGE= value",
                n_skipped,
            )

        if conversions is not None:
            logging.info(
                "Rewrote the modifications of %d of %d PSMs with %s",
                n_converted,
                n_psms,
                ptm_map,
            )
            if n_unconvertible:
                logging.warning(
                    "Left %d sequences as they are: not plain ProForma, or "
                    "ambiguous to rewrite, so their modifications were not rewritten",
                    n_unconvertible,
                )

        rng = random.Random(random_seed)
        selected: dict[int, dict[int, int]] = defaultdict(dict)
        for psms in precursors.values():
            for psm in sample_psms(psms, runs, max_psms, rng):
                selected[psm.run][psm.spectrum] = len(psms)

        # Second pass: copy the selected spectra.
        rows = []
        with open(outfile, "w") as out:
            for i in tqdm.tqdm(sorted(selected), desc="Writing PSMs", unit="run"):
                run = runs[i]
                for j, block in enumerate(_iter_raw_blocks([run.path])):
                    if j not in selected[i]:
                        continue
                    header = _header(block)
                    seq = header["SEQ"]
                    if conversions is not None:
                        seq = convert_ptms(seq, conversions) or seq
                        if seq != header["SEQ"]:
                            block = _SEQ_LINE_RE.sub(
                                lambda m: m.group(1) + seq, block, count=1
                            )
                    out.write(block if block.endswith("\n") else block + "\n")
                    if selected_tsv is not None:
                        rows.append(
                            [
                                len(rows),
                                seq,
                                _parse_charge(header["CHARGE"]),
                                run.experiment,
                                run.name,
                                header.get("SCANS", ""),
                                run.path,
                                selected[i][j],
                            ]
                            + ([header["SEQ"]] if conversions is not None else [])
                        )
        if selected_tsv is not None:
            with open(selected_tsv, "w", newline="") as f:
                writer = csv.writer(f, delimiter="\t", lineterminator="\n")
                writer.writerow(
                    _SELECTED_COLUMNS
                    + (["original_sequence"] if conversions is not None else [])
                )
                writer.writerows(rows)

        logging.info(
            "Selected %d of %d PSMs from %d precursors",
            sum(len(spectra) for spectra in selected.values()),
            n_psms,
            len(precursors),
        )
    finally:
        if file_handler is not None:
            logging.root.removeHandler(file_handler)
            file_handler.close()


COMMANDS: Commands = select_psms


def main() -> None:
    fire.Fire(COMMANDS)


if __name__ == "__main__":
    main()
