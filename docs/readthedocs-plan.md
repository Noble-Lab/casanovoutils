# ReadTheDocs Plan for casanovoutils

## Proposed Documentation Structure

Modeled after the [casanovo docs](https://casanovo.readthedocs.io/en/latest/), using Sphinx with MyST parser (Markdown) and sphinx_book_theme.

```
docs/
├── conf.py              # Sphinx config (MyST parser, sphinx_book_theme)
├── Makefile / make.bat  # Build scripts
├── index.md             # Landing page / overview
├── getting_started.md   # Installation + quickstart examples
├── cli_reference.md     # All CLI commands, options, and examples
├── file_formats.md      # MGF and mzTab format descriptions
├── datasets.md          # (already exists) Dataset split commands
├── faq.md               # FAQ
└── CHANGELOG.md         # Changelog stub
```

### Technology stack

- **Sphinx** with **MyST parser** (Markdown support)
- **sphinx_book_theme** (same as casanovo)
- Optionally: **sphinx-autoapi** for auto-generated API reference from docstrings

### Planned page content

**index.md** — Overview of what casanovoutils is, what problems it solves,
links to all sections. Analogous to casanovo's landing page.

**getting_started.md** — Installation (pip / uv), Python version requirements,
and a minimal end-to-end example for each major tool.

**cli_reference.md** — Detailed documentation of all CLI entrypoints and their
options:
- `graph-prec-cov` — precision–coverage plotting
- `downsample-ms` — MGF downsampling by peptide
- `mgf-utils` — shuffle, downsample, write operations on MGF files
- `casanovo-utils dump-residues` — export residue mass table

**file_formats.md** — Description of MGF and mzTab formats as used by
casanovoutils (what fields are required, how spectra_ref is parsed, etc.).

**datasets.md** — Already exists; documents the `casanovo-datasets` CLI for
constructing train/val/test splits from MassIVE-KB.

**faq.md** — Common questions (e.g., I/L equivalence, residue customization,
working with large MGF files).

**CHANGELOG.md** — Version history stub.

---

## Clarifying Questions

1. **ReadTheDocs hosting**: Do you want to actually deploy this to
   readthedocs.io (which needs an account and a `.readthedocs.yaml` config
   file), or just create a local Sphinx setup that *could* be deployed later?

2. **Project title / branding**: How should the docs title the project?
   Options: `casanovoutils`, `Casanovo Utils`, `Casanovo Utilities`, or
   something else?

3. **Author / team name**: The `pyproject.toml` only has an email address.
   What name should appear as author in the docs (e.g., "The Noble Lab", a
   person's name)?

4. **API reference**: Should the docs include auto-generated API docs built
   from the Python docstrings (there are good NumPy-style docstrings
   throughout), or just the CLI reference?

5. **`datasets.py` is all `NotImplementedError`**: Should those commands be
   documented as planned/upcoming features, skipped entirely, or documented
   as-is with a note that they are not yet implemented?

6. **CLI interface discrepancy**: The README documents `casanovoutils
   graph-prec-cov` (as a sub-command of a single entrypoint), but
   `pyproject.toml` registers *separate* top-level entrypoints (`graph-prec-cov`,
   `downsample-ms`, `mgf-utils`, `casanovo-utils`). Which interface should the
   docs focus on — the separate entrypoints as registered in `pyproject.toml`?

7. **Contributing / Code of Conduct pages**: Do you want these pages (casanovo
   includes them)? Or keep the scope minimal for now?

8. **`casanovo-datasets` entrypoint**: `docs/datasets.md` references
   `casanovo-datasets` as the CLI command, but it is not registered in
   `pyproject.toml`. Is that entrypoint missing and needs to be added, or
   should the docs reflect only what is currently registered?
