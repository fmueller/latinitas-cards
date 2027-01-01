# v0.5.1 release record

This version has no release date yet. The version number in the package does not mean that it is on PyPI or
that a release is authorized. Check [PyPI](https://pypi.org/project/latinitas-cards/) for the latest
published version. The [v0.5.0 record](release-v0.5.0.md) covers the release before this one.

## What to read first

- [Upgrading to v0.5.1 and going back](upgrade-v0.5.1.md): copies to make first, and what v0.5.0 can still read.
- [Changelog](../CHANGELOG.md): additions, changes to existing cards, fixes and limits.

## Compatibility

- Profiles, decisions, checkpoints and pipeline runs of v0.5.0 can be read. An unchanged profile exports the
  same notes and cards except in the cases that the changelog lists under "Changed".
- Human reviews of pipeline cards must be made again after the upgrade.
- Saved profiles that name an automatic approval from v0.5.0 need the new one; see [the guide](upgrade-v0.5.1.md).
- Note IDs, card keys and the order of the card templates for verbs do not change. Noun and adjective cards use a
  note type of their own.
- Python 3.13 and 3.14 on Linux and macOS.

## Limits

- The program never accepts a suggested split or explanation by itself. No qualified judge has tested the
  suggestions on independent examples.
- Automatic acceptance of pipeline cards covers only the exact cards that an installed policy records. All other
  cards need a human or a delegated review.
- A delegated review is made by agents within a scope that you name. It is not general linguistic validation.
- The program does not write to Anki. You install note types, replace card backs and import CSV files yourself.
- Imports, managed updates and the keys on the card backs were tried in Anki Desktop 26.09.3 on Linux with synthetic
  decks. AnkiMobile, AnkiDroid, sync, Windows, macOS and other Anki versions were not tried with this version.
- While *Warum diese Antwort?* on a pipeline card has the focus, Anki ignores `1` to `4`. Press Escape first.
- Synthetic decks cannot show how many cards your own collection yields.
