# Latinitas Cards

[![CI](https://github.com/fmueller/latinitas-cards/actions/workflows/build.yml/badge.svg)](https://github.com/fmueller/latinitas-cards/actions/workflows/build.yml)
[![Python 3.13 | 3.14](https://img.shields.io/badge/python-3.13%20%7C%203.14-blue)](https://www.python.org/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-green)](https://github.com/fmueller/latinitas-cards/blob/main/LICENSE)

Latinitas Cards is a command-line tool that turns your Latin vocabulary into Anki cards. From an entry
such as `laudāre, laudō, laudāvī, laudātum` it makes cards that ask you to produce or recognize each
form. It works offline and never changes your source deck or your Anki collection: it writes a CSV file,
and you import it.

> **This version:** 0.5.1. See the
> [publication status and limits](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-v0.5.1.md).
> If you come from v0.5.0, read [what to copy before you upgrade](https://github.com/fmueller/latinitas-cards/blob/main/docs/upgrade-v0.5.1.md) first.

## What you can do

| Goal | Start here |
| --- | --- |
| Make verb cards from an existing deck or CSV file | [Quick start](#quick-start) |
| Add cards for nouns and adjectives | [Noun and adjective cards](https://github.com/fmueller/latinitas-cards/blob/main/docs/nominal-cards.md) |
| Practise short phrases built from your vocabulary | [Phrase exercises](https://github.com/fmueller/latinitas-cards/blob/main/docs/reviewed-phrase-inputs.md) |
| Practise forms in context (experimental) | [Form parsing](https://github.com/fmueller/latinitas-cards/blob/main/docs/contextual-form-parsing.md) |
| Make cards from Latin texts | [Corpus-first walkthrough](https://github.com/fmueller/latinitas-cards/blob/main/docs/corpus-first-cards.md) |
| Turn your own study notes into cards | [Authored notes](https://github.com/fmueller/latinitas-cards/blob/main/docs/authored-note-import.md) |
| Make grammar cards with checked evidence | [Pipeline and curated workflows](https://github.com/fmueller/latinitas-cards/blob/main/docs/v0.5.0-workflows.md) |

Card content is in German by default, or in English. The program's own messages are in English.

## Installation

**Prerequisites:** Python 3.13 or 3.14. Linux and macOS are supported; Windows is not supported.
The default install needs no CLTK, Stanza or PyTorch.

### PyPI installation

Choose one way to install from [PyPI](https://pypi.org/project/latinitas-cards/).
These commands install the latest published version; `latinitas-cards --version` shows which one you have.

```bash
uv tool install latinitas-cards
# Or, with pipx:
pipx install latinitas-cards
# Or, with pip inside an activated virtual environment:
python -m venv .venv
source .venv/bin/activate
pip install latinitas-cards
```

Upgrade with the same tool (activate the virtual environment first for pip):

```bash
uv tool upgrade latinitas-cards
pipx upgrade latinitas-cards
pip install --upgrade latinitas-cards
```

The bundled Vulgate is not in the wheel or sdist. To work with texts, supply
your own USFX path and optionally `--descriptor FILE` for information about the edition.

### Git development checkout

To use a development checkout, install [uv](https://docs.astral.sh/uv/) first. The command below checks out the
v0.5.1 release tag once available. Leave out `--branch v0.5.1` for the latest development version.

```bash
git clone --branch v0.5.1 --depth 1 https://github.com/fmueller/latinitas-cards.git
cd latinitas-cards
uv sync --locked
uv run latinitas-cards --help
```

### Experimental annotation extras

You need these only for the `annotate` command and for analysis with CLTK.
Both `annotate` and `annotate-gpu` are experimental; the two extras must not be combined.
`annotate` downloads Stanza models on first run, which needs a network connection and disk space.

| Setup | Command |
| --- | --- |
| Checkout, CPU | `uv sync --locked --extra annotate` |
| pip on Linux, CPU | `pip install 'latinitas-cards[annotate]' --extra-index-url https://download.pytorch.org/whl/cpu` |
| pip on macOS, CPU | `pip install 'latinitas-cards[annotate]'` |
| Checkout, NVIDIA on Linux | `uv sync --locked --extra annotate-gpu` |
| pip, NVIDIA on Linux | `pip install 'latinitas-cards[annotate-gpu]'` in a virtual environment of its own |

uv's CPU torch index and extra conflict do not transfer to pip, so pip does not stop you from installing both
extras. The GPU extra needs a matching NVIDIA driver and is not tested in CI.

> [!WARNING]
> `annotate --use-llm` sends forms from your deck to the Ollama endpoint that you configure. Check its
> privacy rules before you use a remote endpoint with private data.

## Quick start

You need a Latin deck exported from Anki (`.apkg` or `.colpkg`) or a CSV file whose entries list the
principal parts of each verb.

```bash
source="/path/to/your/latin-deck.apkg"

# 1. Answer a few questions about your deck. Your answers are saved as a profile.
latinitas-cards setup --input "$source" --profile latin.json \
  --recipe principal_part_completion --recipe principal_part_recognition

# 2. Look at some cards before you write anything.
latinitas-cards preview --input "$source" --profile latin.json --limit 2

# 3. Write the CSV file. Only the first export needs --approve-fresh-import.
latinitas-cards generate --input "$source" --profile latin.json \
  --output latin-cards.csv --approve-fresh-import

# 4. Print the note type that you create in Anki once, by hand.
latinitas-cards reference-setup --out note-type.md
```

For a CSV source, replace `--approve-fresh-import` with `--approve-scope` in the first export. If its rows have no
ID column, see [CSV files without IDs](https://github.com/fmueller/latinitas-cards/blob/main/docs/deterministic-csv-export.md#id-less-csv-manifests).

Then, in Anki:

1. Back up your collection.
2. Create the note type as `note-type.md` describes.
3. Import `latin-cards.csv`. Turn on **Allow HTML in fields** and match on the first field, `LatinitasID`.

**Next time, repeat steps 2 and 3 without the approval option** and import again with **Update existing notes**.
Your notes keep their schedule, and no duplicates appear. An import can replace tags that you added in Anki by
hand; the [import checklist](https://github.com/fmueller/latinitas-cards/blob/main/docs/reference-note-type.md#first-and-repeat-import-checklist)
explains this and the other dialog settings.

### If notes make no cards

Cards are made only from forms that the program can read with certainty. Ask what became of every note:

```bash
latinitas-cards preview --input "$source" --profile latin.json --report-table
```

These settings help with common cases:

| Your entries contain | Option for `setup --reconfigure` |
| --- | --- |
| Usage text, such as `+ Dat.` | `--usage-notes` |
| A bar inside a word, such as `ab\|sūmere` | `--compound-pipes` |
| Three-part deponents, such as `loquī, loquor, locūtus sum` | `--deponent-layouts` |
| Nouns and adjectives too | `--noun-tag`, `--adjective-tag` and `--verb-tag` |

[Deck settings](https://github.com/fmueller/latinitas-cards/blob/main/docs/deck-settings.md) describes every setting.

### Review what the program is unsure about

Some cards wait for you, such as those for the perfect passive participle. You can decide in a spreadsheet:

```bash
latinitas-cards claims export-review "$source" --profile latin.json --out review.csv
# Write accept or reject and your name into the rows you checked. Leave the others empty.
latinitas-cards claims import-review "$source" --profile latin.json --sheet review.csv
```

**Back up the decision file `<source>.claims.json`.** Without it, cards that you rejected come back.
The [claim guide](https://github.com/fmueller/latinitas-cards/blob/main/docs/reviewed-claim-cli.md) has the details.

### Change how cards look

`setup --reconfigure` can hide the meaning on fronts (`--meaning-front hide`), put it behind a control on backs
(`--meaning-back disclosure`), shorten answers that wait for review (`--withheld-analysis hide`) or show
German or English grammatical terms (`--terminology user`). See
[how cards look](https://github.com/fmueller/latinitas-cards/blob/main/docs/deck-settings.md#explanations-and-themes).

## Keep your cards up to date

- **You export the same collection under a new file name:** tell the program with
  [`streams confirm`](https://github.com/fmueller/latinitas-cards/blob/main/docs/source-streams.md), so that your
  decisions stay with it.
- **You want to check each change before it reaches Anki, or add missing cards to notes you already study:** use
  [managed updates](https://github.com/fmueller/latinitas-cards/blob/main/docs/managed-capture-and-adoption.md).
  They work from a backup of your collection, and you still import the file yourself.

## Who accepts a card

| Way | Who decides | What it covers |
| --- | --- | --- |
| `claims`, `pipeline review` | You | The claim or the card that you checked |
| [Delegated review](https://github.com/fmueller/latinitas-cards/blob/main/docs/delegated-review.md) | Agents that you ask, within a scope that you name | Pipeline and authored cards, marked `agent-delegated` |
| Automatic policy | The program | Only the exact pipeline cards that an installed policy records |

None of these proves that a card is correct Latin in general. Everything else stays withheld until someone decides.

## Limits

- You create note types, replace card templates and import files in Anki yourself.
- Imports were tested in Anki Desktop on Linux. AnkiMobile, AnkiDroid, sync, Windows and macOS were not tested with
  this version.
- `split --output-format apkg`, `cloze`, `annotate` and `preview` or `generate` with `--usfx` are experimental.
- Previews, reports, profiles and CSV files contain text from your deck. Remove private text before you share them.

## Documentation

The [documentation index](https://github.com/fmueller/latinitas-cards/blob/main/docs/README.md) lists everything. The
most useful pages are:

- [Deck settings](https://github.com/fmueller/latinitas-cards/blob/main/docs/deck-settings.md)
- [Which entries the parser reads](https://github.com/fmueller/latinitas-cards/blob/main/docs/principal-part-parsing.md)
- [Reference note type and safe import](https://github.com/fmueller/latinitas-cards/blob/main/docs/reference-note-type.md)
- [CSV export, checkpoints and repeat imports](https://github.com/fmueller/latinitas-cards/blob/main/docs/deterministic-csv-export.md)
- [Upgrading to v0.5.1 and going back](https://github.com/fmueller/latinitas-cards/blob/main/docs/upgrade-v0.5.1.md)
- [Changelog](https://github.com/fmueller/latinitas-cards/blob/main/CHANGELOG.md)
- [Command reference for agents and scripts](https://github.com/fmueller/latinitas-cards/blob/main/docs/agent-cli-contract.md)
- Release records: [v0.5.1](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-v0.5.1.md),
  [v0.5.0](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-v0.5.0.md),
  [v0.4.0](https://github.com/fmueller/latinitas-cards/blob/main/docs/release-v0.4.0.md);
  [release runbook](https://github.com/fmueller/latinitas-cards/blob/main/docs/releasing.md)

## Development

[mise](https://mise.jdx.dev) installs the tools and local hooks:

```bash
mise run setup
mise run check
```

[AGENTS.md](https://github.com/fmueller/latinitas-cards/blob/main/AGENTS.md) describes the project structure, conventions and
commit rules.

## Support

Report problems in the [issue tracker](https://github.com/fmueller/latinitas-cards/issues) with the command and its
error message. Do not upload private decks or credentials. There is no guaranteed response time and no help
with live Anki collections.

## License

[GPL-3.0-or-later](https://github.com/fmueller/latinitas-cards/blob/main/LICENSE)
