"""
Remove annotated spectra by precursor charge or peptide length.

Reads an annotated MGF file and writes a copy without the PSMs whose precursor
charge or peptide length lies outside the given range. With a modification map, the
``SEQ=`` lines are also rewritten first, as ``select_psms --ptm_map`` does, so that
isobaric modifications are written one way. Peptide length is the
number of residues of the ``SEQ=`` ProForma string; modifications do not add
to it. Spectra with no ``SEQ=`` line are not PSMs and are copied unchanged.
A PSM whose charge is missing or ambiguous is removed whenever a charge limit
applies, since it cannot be checked, and so is a PSM whose ``SEQ=`` cannot be
parsed whenever a length limit applies.

Global header lines, before the first ``BEGIN IONS``, are not copied, and a
global ``CHARGE=`` is not applied to the spectra.
"""

import logging
import os
import pathlib
import re
from os import PathLike
from typing import Optional

import fire
import tqdm
from pyteomics import proforma

from . import configure_logging
from .mgfutils import _iter_raw_blocks
from .select_psms import _SEQ_LINE_RE, convert_ptms, read_ptm_map

logger = logging.getLogger(__name__)

_CHARGE_RE = re.compile(r"\s*\+?(\d+)\+?\s*")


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


def _charge(value: Optional[str]) -> Optional[int]:
    """Return a single positive charge, or ``None`` if missing or ambiguous."""
    match = _CHARGE_RE.fullmatch(value or "")
    return (int(match.group(1)) or None) if match else None


def _length(seq: str) -> Optional[int]:
    """Return the number of residues of a ProForma sequence, or ``None``."""
    try:
        return len(proforma.parse(seq)[0])
    except Exception:
        return None


def filter_psms(
    mgf_file: PathLike,
    outfile: PathLike,
    min_charge: Optional[int] = None,
    max_charge: Optional[int] = None,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    ptm_map: Optional[PathLike] = None,
    overwrite: bool = False,
) -> None:
    """
    Remove PSMs outside a range of precursor charges or peptide lengths.

    Parameters
    ----------
    mgf_file : PathLike
        Input annotated MGF file.
    outfile : PathLike
        Output MGF file.
    min_charge, max_charge : int, optional
        Keep only PSMs whose precursor charge lies in this range, inclusive.
    min_length, max_length : int, optional
        Keep only PSMs whose peptide has this many residues, inclusive.
    ptm_map : PathLike, optional
        Table that says how to rewrite modifications, in the format of
        ``select_psms --ptm_map``. The sequences are rewritten before the length
        is checked, and the rewritten sequence is written. A sequence the map
        cannot be applied to unambiguously is left as it is and counted.
    overwrite : bool, optional
        If False (default), refuse to replace an existing output file.
    """
    mgf_file, outfile = pathlib.Path(mgf_file), pathlib.Path(outfile)
    # samefile also catches hard links, whose resolved paths differ.
    if outfile.resolve() == mgf_file.resolve() or (
        outfile.exists() and mgf_file.exists() and outfile.samefile(mgf_file)
    ):
        raise ValueError("The output file must differ from the input file.")
    if outfile.exists() and not overwrite:
        raise FileExistsError(f"{outfile} exists. Use --overwrite to replace it.")
    outfile.parent.mkdir(parents=True, exist_ok=True)
    configure_logging()
    conversions = read_ptm_map(ptm_map) if ptm_map is not None else None

    def _out_of_range(value, low, high) -> bool:
        if low is None and high is None:
            return False
        return value is None or (
            (low is not None and value < low) or (high is not None and value > high)
        )

    n_total = n_unannotated = n_charge = n_length = n_unparsed = n_kept = 0
    n_converted = n_unconvertible = 0

    # Write to a temporary sibling, so that a failed or interrupted run leaves
    # any existing output as it was. Resolving keeps a symlinked outfile a link.
    target = outfile.resolve()
    partial = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    claimed = False

    def _filter(out) -> None:
        nonlocal n_total, n_unannotated, n_charge, n_length, n_unparsed, n_kept
        nonlocal n_converted, n_unconvertible
        for block in tqdm.tqdm(
            _iter_raw_blocks([mgf_file]), desc=f"Filtering {mgf_file}", unit="psm"
        ):
            n_total += 1
            header = _header(block)
            seq = header.get("SEQ")
            if seq and conversions is not None:
                new_seq = convert_ptms(seq, conversions)
                if new_seq is None:
                    n_unconvertible += 1
                elif new_seq != seq:
                    n_converted += 1
                    block = _SEQ_LINE_RE.sub(
                        lambda m: m.group(1) + new_seq, block, count=1
                    )
                    seq = new_seq
            if not seq:
                n_unannotated += 1
            elif _out_of_range(_charge(header.get("CHARGE")), min_charge, max_charge):
                n_charge += 1
                continue
            else:
                length = _length(seq)
                if _out_of_range(length, min_length, max_length):
                    if length is None:
                        n_unparsed += 1
                    else:
                        n_length += 1
                    continue
                n_kept += 1
            out.write(block if block.endswith("\n") else block + "\n")

    try:
        if not overwrite:
            # Exclusive create: of two concurrent runs, only one gets the name.
            open(target, "x").close()
            claimed = True
        with open(partial, "w") as out:
            _filter(out)
        os.replace(partial, target)
    except BaseException:
        partial.unlink(missing_ok=True)
        if claimed:
            target.unlink(missing_ok=True)
        raise

    logger.info("Spectra read                : %d", n_total)
    logger.info("Without SEQ= (copied)       : %d", n_unannotated)
    logger.info("PSMs removed: charge        : %d", n_charge)
    logger.info("PSMs removed: length        : %d", n_length)
    logger.info("PSMs removed: unparseable   : %d", n_unparsed)
    logger.info("PSMs kept                   : %d", n_kept)
    if conversions is not None:
        logger.info("Sequences rewritten by map  : %d", n_converted)
        logger.info("Sequences map not applied   : %d", n_unconvertible)


COMMANDS = filter_psms


def main() -> None:
    fire.Fire(COMMANDS)


if __name__ == "__main__":
    main()
