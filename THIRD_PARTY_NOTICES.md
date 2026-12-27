# Third-Party Notices

## Bundled morphology reference

`src/latinitas_cards/references/bennett-1918.html` is the original, unmodified
GITenberg HTML of Charles E. Bennett's *New Latin Grammar* (1918), Project
Gutenberg eBook 15665, released April 20, 2005. The underlying 1918 US publication
is public domain in the US. The complete original Gutenberg license, attribution
and outside-US jurisdiction caveat remain attached to the file. Redistribution
here is without charge under those terms; this notice does not claim worldwide
public-domain status. See [the acquisition/rights ledger](docs/t234-reference-acquisition.json)
for exact URL, digest, scope, failed requests and retained unsuitable ASCII edition.
The files in `src/latinitas_cards/delegated_policies/references/` are single sections of
this text for the reviewers in delegated agent review; the same terms apply to them.

## Bundled Wiktionary production references

The retained Wiktionary Latin-entry HTML and extracted UTF-8 passages under
`src/latinitas_cards/references/` are by Wiktionary contributors, licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The distributed
`production-source-manifest.json` identifies the exact permanent revisions and
HTML/excerpt hashes. The distributed `REFERENCE-NOTICE.txt` preserves contributor
attribution, revision/history links, license terms and extraction modifications.
The original HTML is unchanged; excerpts select Latin sections or quantity
guidelines and convert markup with `source_html_to_text`. No image assets are
redistributed. The conflicting magnus entry remains research-only, not adopted.
Source material retains its own license; this notice does not relicense it under
GPL-3.0-or-later or claim legal compatibility clearance or learning approval.

## Bundled Lewis and Short verb table

`src/latinitas_cards/references/lewis-short-verbs.tsv` is an extract from *A Latin
Dictionary* by Charlton T. Lewis and Charles Short (Oxford: Clarendon Press, 1879), in
the digital text of the [Perseus Digital Library](http://www.perseus.tufts.edu/),
Gregory Crane, principal; Trustees of Tufts University. The source is
[`lat.ls.perseus-eng2.xml`](https://github.com/PerseusDL/lexica/blob/1c34cdf756c63cf37db61bd366d733431dbd7aa0/CTS_XML_TEI/perseus/pdllex/lat/ls/lat.ls.perseus-eng2.xml)
in the repository PerseusDL/lexica, licensed by its publisher under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The table lists the
entry number, headword and part of speech of 1,185 verbs. Its header repeats the full
credit, the terms that the publisher adds, the source digest and the changes made.
`scripts/build-verb-table.py` builds it. The table stays a separate file under its own
license; this notice does not relicense it under GPL-3.0-or-later or claim legal
compatibility clearance.

## Package dependency inventory

Latinitas Cards (`latinitas-cards`) is licensed under GPL-3.0-or-later. This notice is
scoped to the supported `uv.lock` maintained on 2026-10-17: 92 `[[package]]` records, including
the project itself, or 91 third-party package records (90 normalized names because CPU and
PyPI CUDA builds are separate `torch` records). The complete version-by-version inventory
and evidence are in [the dependency-license audit](docs/license-compatibility-audit.md).
The [historical audit](docs/license-compatibility-audit-2026-09-25.md) preserves the
original candidate evidence; maintenance does not retroactively change release acceptance.

## Stable runtime dependencies

The default runtime resolves these direct packages from `uv.lock`:

- `pydantic` 2.14.1 — MIT
- `pandas` 3.0.6 — BSD-3-Clause
- `rich` 15.0.0 — MIT
- `click` 8.5.0 — BSD-3-Clause
- `typer` 0.27.3 — MIT
- `zstandard` 0.25.0 — BSD-3-Clause
- `pydantic-ai-slim[openai]` 2.77.0 — MIT; it adds 21 transitive packages (MIT, BSD-3-Clause,
  Apache-2.0, Apache-2.0 AND CNRI-Python `regex`, ISC and MPL-2.0 `certifi`), listed in
  [the migration inventory](docs/v0.5.0-pydantic-ai-migration-inventory.md). The version-by-version
  audit above predates them and is refreshed at release.

Their transitive runtime packages and the development group are recorded individually in
the audit. Development-only packages are notices for source distributions and development
environments, not additional stable runtime promises.

## Optional experimental annotation dependencies

The `annotate` extra is CPU-only on non-macOS platforms and resolves `cltk` 2.5.1 with its
`stanza` extra, `stanza` 1.14.0, and PyTorch `2.14.1+cpu` from the PyTorch CPU index. The
macOS marker uses PyPI PyTorch `2.14.1`. The `annotate-gpu` extra resolves PyPI PyTorch
`2.14.1` and the following CUDA-related records; it conflicts with the CPU extra:

- `cuda-bindings` 13.4.1
- `cuda-pathfinder` 1.8.1
- `cuda-toolkit` 13.0.3.0
- `nvidia-cublas` 13.1.1.3
- `nvidia-cuda-cupti` 13.0.85
- `nvidia-cuda-nvrtc` 13.0.88
- `nvidia-cuda-runtime` 13.0.96
- `nvidia-cudnn-cu13` 9.24.0.43
- `nvidia-cufft` 12.0.0.61
- `nvidia-cufile` 1.15.1.6
- `nvidia-curand` 10.4.0.35
- `nvidia-cusolver` 12.0.4.66
- `nvidia-cusparse` 12.6.3.3
- `nvidia-cusparselt-cu13` 0.8.1
- `nvidia-nccl-cu13` 2.30.7
- `nvidia-nvjitlink` 13.4.52
- `nvidia-nvshmem-cu13` 3.4.5
- `nvidia-nvtx` 13.0.85
- `triton` 3.8.0

CLTK's upstream project identifies its license as MIT; Stanza is Apache-2.0; PyTorch
artifacts declare a composite Apache-2.0/BSD/BSL/MIT expression; and the NVIDIA runtime
artifacts declare NVIDIA proprietary license references in their wheel metadata, except
`nvidia-nvtx`, which declares Apache 2.0. `cuda-toolkit` does not declare a license in its
artifact core metadata and is recorded as unresolved in the audit rather than guessed.
Do not treat the GPU extra as GPL-compatible by default or as a stable v0.1.0 workflow
requirement.

## Distribution obligations and boundaries

Dependencies are resolved as separate packages and are not vendored into this repository.
If a future wheel, application bundle, container, or other artifact redistributes any of
these dependencies or their native libraries, include the corresponding license files and
notices, preserve copyright and attribution terms, and review the NVIDIA CUDA EULA and
proprietary package terms before distribution. In particular, do not replace
`LicenseRef-NVIDIA-Proprietary` with MIT/BSD language.

The optional CLTK/Stanza/PyTorch stack can download language models at runtime; those model
artifacts are outside this Python-package inventory and require their own license review.
The project does not bundle those models. See the audit for source links, exact lock
markers, package-manager distribution scope, and unresolved obligations.
