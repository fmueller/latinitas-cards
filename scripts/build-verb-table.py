#!/usr/bin/env python3
"""Build the table of regular transitive verbs from Lewis & Short, as docs/v0.5.1-calibration-plan.md defines it.

The source is large and stays outside the repository. raw.githubusercontent.com may not serve it, but this does:

    gh api repos/PerseusDL/lexica/git/blobs/622431c21e5d4f9296156f644998c21894ea9fc9 \
      -H 'Accept: application/vnd.github.raw' > /tmp/lat.ls.perseus-eng2.xml
    uv run python scripts/build-verb-table.py /tmp/lat.ls.perseus-eng2.xml --check

``--check`` compares the result with the bundled table and its digest; without it, both are written.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

from latinitas_cards import cited_morphology
from latinitas_cards.cited_morphology import INFLECTION, VERB_COLUMNS, VERB_TABLE, VERB_TABLE_SHA256, basic_spelling

COMMIT = "1c34cdf756c63cf37db61bd366d733431dbd7aa0"
SHA256 = "933ba8fde0ef06823f69a130c95ba6f345ece3cb1603514b17972d1edd421d32"
SOURCE = "CTS_XML_TEI/perseus/pdllex/lat/ls/lat.ls.perseus-eng2.xml"
HEADER = f"""\
# Regular transitive verbs of the first conjugation: an extract from Lewis and Short, A Latin Dictionary
#
# Source: https://github.com/PerseusDL/lexica/blob/{COMMIT}/{SOURCE}
# Source SHA-256: {SHA256}
# Work: A Latin Dictionary. Founded on Andrews' edition of Freund's Latin dictionary. Revised, enlarged, and in
#   great part rewritten by Charlton T. Lewis, Ph.D. and Charles Short, LL.D. Oxford: Clarendon Press, 1879.
# Digital text: Perseus Digital Library, http://www.perseus.tufts.edu/. Machine readable text, published by the
#   Trustees of Tufts University, Medford, MA; authority: Perseus Project; 1997-10-28. Sponsor: Perseus Project,
#   Tufts University. Principal: Gregory Crane. Prepared under the supervision of Lisa Cerrato, William Merrill
#   and David Smith. Funder: The National Endowment for the Humanities. Later changes by Lisa Cerrato, Nitin
#   Prasad and others are listed in the source file.
# License: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0),
#   https://creativecommons.org/licenses/by-sa/4.0/. This file keeps that license; it is not under the license of
#   the program.
# Terms stated by the source: Available under a Creative Commons Attribution-ShareAlike (CC BY-SA) license
#   (https://creativecommons.org/licenses/by-sa/4.0/). Reuse must credit the Perseus Digital Library in a standard
#   bibliographic format, including a link to http://www.perseus.tufts.edu/. Each text reused should be
#   individually identified and linked to its source GitHub repository whenever possible, either in its citation or
#   in an accompanying source list. All corrections must be offered to the Perseus Digital Library.
# Notices: the source file contains no separate copyright or warranty notice.
# Extract: this is not the dictionary. It lists the entry number, headword and part of speech of each entry whose
#   first inflection is exactly "{INFLECTION}", whose first part of speech starts with "v" and contains "a.", and
#   whose spelling no other such entry shares. A verb that is not listed can still be regular or transitive.
# Changes: "^" and "_" after a letter are written as a breve and a macron on it, and one Cyrillic letter as y.
#   Nothing else in the listed text was changed or corrected.
# Built by: scripts/build-verb-table.py
"""


def _first(entry: ElementTree.Element, tag: str) -> str:
    found = entry.find(f".//{tag}")
    return "" if found is None else "".join(found.itertext())


def _headword(text: str) -> str:
    """The headword with its length marks as Unicode; the source writes a second mark after the letter."""
    marked = text.replace("^", "\N{COMBINING BREVE}").replace("_", "\N{COMBINING MACRON}")
    letters = unicodedata.normalize("NFD", marked).replace("\N{CYRILLIC SMALL LETTER U}", "y")
    return unicodedata.normalize("NFC", letters)


def select_verbs(source: Path) -> list[tuple[str, str, str]]:
    """The entries that the strict rule admits, in the order of the dictionary."""
    admitted: list[tuple[str, str, str]] = []
    for _, element in ElementTree.iterparse(source):
        if element.tag != "entryFree":
            continue
        part_of_speech = _first(element, "pos")
        if _first(element, "itype") == INFLECTION and part_of_speech.startswith("v") and "a." in part_of_speech.split():
            admitted.append((element.attrib["id"], _headword(_first(element, "orth")), part_of_speech))
        element.clear()
    spellings = Counter(basic_spelling(headword) for _, headword, _ in admitted)
    return [verb for verb in admitted if spellings[basic_spelling(verb[1])] == 1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the bundled verb table from the pinned Lewis & Short file.")
    parser.add_argument("source", type=Path, help="lat.ls.perseus-eng2.xml at the pinned commit")
    parser.add_argument("--check", action="store_true", help="compare with the bundled table and write nothing")
    options = parser.parse_args()
    with options.source.open("rb") as stream:
        found = hashlib.file_digest(stream, "sha256").hexdigest()
    if found != SHA256:
        sys.exit(f"error: the source has SHA-256 {found} instead of {SHA256}")
    verbs = select_verbs(options.source)
    lines = ("\t".join(row) for row in (VERB_COLUMNS, *verbs))
    table = (HEADER + "\n".join(lines) + "\n").encode()
    digest = hashlib.sha256(table).hexdigest()
    module = Path(cited_morphology.__file__)
    if options.check:
        if VERB_TABLE.read_bytes() != table:
            sys.exit(f"error: {VERB_TABLE} differs from the table built from this source")
        if digest != VERB_TABLE_SHA256:
            sys.exit(f"error: VERB_TABLE_SHA256 in {module} is not the digest of the table, {digest}")
        print(f"{VERB_TABLE.name} is up to date: {len(verbs)} verbs")
    else:
        VERB_TABLE.write_bytes(table)
        module.write_text(module.read_text(encoding="utf-8").replace(VERB_TABLE_SHA256, digest), encoding="utf-8")
        print(f"wrote {len(verbs)} verbs to {VERB_TABLE}, and the digest to {module}")


if __name__ == "__main__":
    main()
