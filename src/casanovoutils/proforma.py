"""Patterns for parsing ProForma peptide notation."""

# A bracketed ProForma modification label, such as "[Oxidation]" or
# "[+15.995]". A Unimod name may itself contain brackets, as the metal cation
# adducts do ("[Cation:Ca[II]]"), so one level of nesting is allowed. A plain
# "\[[^\]]*\]" stops at the first "]" and leaves a stray bracket behind.
# Labels nested more deeply are not matched; no Unimod title needs them.
BRACKET = r"\[(?:[^\[\]]|\[[^\[\]]*\])*\]"
