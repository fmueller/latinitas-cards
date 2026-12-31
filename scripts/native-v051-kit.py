"""Prepare and check the native Anki scenarios of docs/native-v051-acceptance.md.

    python scripts/native-v051-kit.py prepare KIT --candidate REVISION
    python scripts/native-v051-kit.py plan|after|refuse|layout|drive|render KIT CASE ...

Everything is synthetic and rebuilt from the candidate; KIT must not exist before `prepare`.
Only `prepare` uses Anki's import API, to set up the starting collections. The steps under
test happen in Anki Desktop. Expected results come from specs/v0.5.1.md and its contract and
are written down here by hand; the program's output is never their source.
"""

import argparse
import csv
import hashlib
import html
import json
import platform
import re
import runpy
import shutil
import sqlite3
import subprocess
import sys
import time
import unicodedata
from collections.abc import Callable, Iterable
from contextlib import closing
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, NoReturn

import latinitas_cards
from latinitas_cards.generation import SINGLE_LEXEME_OBJECT_KEY
from latinitas_cards.nominal_cards import NOMINAL_OBJECT_KEY

type Json = dict[str, Any]
type Tables = dict[str, list[dict[str, Any]]]
type Test = Callable[[str, str], bool]  # of a field value before and after a step

ROOT = Path(__file__).resolve().parents[1]
VERBS, NOMINALS = "Latinitas Principal Parts", "Latinitas Nominal Forms"
AUTHORED, GRAMMAR = "Latinitas Authored Vocabulary", "Synthetic grammar-v1"
DECK = "Latein::Kit"
DELEGATED = "latinitas::acceptance::agent-delegated"
WITHDRAWN = "Zurückgezogen: bitte neu prüfen"
CUSTOM_CSS = "\n.card { text-align: left; }\n"
CUSTOM_BACK = "\n<hr>{{Meaning}}"

# Lexical field, principal-parts field, meaning, tag. The first eight rows are those of FR-4.
SOURCE = (
    ("ab|sūmere", "ab|sūmere, ab|sūmō, ab|sūmpsī, ab|sūmptum", "verbrauchen", "Verb"),
    ("re|ferre", "re|ferre, re|ferō, rettulī, relātum", "berichten", "Verb"),
    ("ad|esse", "ad|esse, ad|sum, af|fuī, -", "da sein", "Verb"),
    ("esse (est - sunt)", "esse, sum, fuī, -", "sein", "Verb"),
    ("timēre", "timēre, timeō, timuī, -<br>timeō, nē + Konj. = ich fürchte, dass", "fürchten", "Verb"),
    (
        "placēre",
        "placēre, placeō, placuī / placitus sum, placitum<br>placet + Dat. = es gefällt jemandem",
        "gefallen",
        "Verb",
    ),
    ("dīcere", "dīcere, dīcō, dīxī, dictum<br>+ Dat.", "sagen", "Verb"),
    ("iubēre", "iubēre<br>+ AcI, iubeō, iussī, iussum", "befehlen", "Verb"),
    ("loquī", "loquī, loquor, locūtus sum", "sprechen", "Verb"),
    ("audēre", "audēre, audeō, ausus sum", "wagen", "Verb"),
    ("gaudēre", "gaudēre, gaudeō, gāvīsus sum (+ Abl.)", "", "Verb"),  # no meaning: no empty control
    ("dūcere", "dūcere, dūcō, dūxī, ductum", "führen", "Verb"),
    ("laudāre", "laudāre, laudō, laudāvī, laudātum", "loben", "Verb"),
    ("īnsula", "īnsula, īnsulae f.", "Insel", "Substantiv"),
    ("castra", "castra, castrōrum n. (Pl.)", "Lager", "Substantiv"),
    ("pars", "pars, partis f. (Gen. Pl. partium)", "Teil", "Substantiv"),
    ("aliēnus", "aliēnus, aliēna, aliēnum", "fremd", "Adjektiv"),
    ("ācer", "ācer, ācris, ācre", "scharf", "Adjektiv"),
    ("fortis", "fortis, forte", "tapfer", "Adjektiv"),
    ("fēlīx", "fēlīx, fēlīcis", "glücklich", "Adjektiv"),
    ("rosa", "rosa, rosae f.", "Rose", ""),  # no evidence for its class: no cards
    ("amīca", "amīca, amīcae f.", "Freundin", "Verb Substantiv"),  # conflicting evidence: no cards
)
# A renamed later export of the same collection with two changed meanings.
RENAMED = {"dīcere": "sagen, sprechen", "īnsula": "die Insel"}
ENGLISH = {
    "": "",
    "verbrauchen": "use up",
    "berichten": "report",
    "da sein": "be present",
    "sein": "exist",
    "fürchten": "fear",
    "gefallen": "please",
    "sagen": "say",
    "befehlen": "command",
    "sprechen": "speak",
    "wagen": "dare",
    "führen": "lead",
    "loben": "praise",
    "Insel": "island",
    "Lager": "camp",
    "Teil": "share",
    "fremd": "foreign",
    "scharf": "sharp",
    "tapfer": "brave",
    "glücklich": "happy",
    "Rose": "rose",
    "Freundin": "friend",
}

# Decisions of the review sheet: (first form, form, kind) -> verdict. All other claims stay open,
# so dūcere has no PPP cards at first and the analysis of most forms is withheld.
DECISIONS = {
    ("ab|sūmere", "ab|sūmptum", "label"): "accept",
    ("re|ferre", "relātum", "label"): "accept",
    ("placēre", "placitum", "label"): "accept",
    ("dīcere", "dictum", "label"): "accept",
    ("iubēre", "iussum", "label"): "accept",
    ("loquī", None, "verb_class"): "accept",
    ("audēre", None, "verb_class"): "accept",
    ("gaudēre", None, "verb_class"): "accept",
    ("laudāre", "laudātum", "label"): "accept",
    ("laudāre", "laudāre", "segmentation"): "accept",
    ("laudāre", "laudāre", "explanation"): "accept",
    ("ācer", "ācris", "label"): "reject",
}
PPP_LATER = {("dūcere", "ductum", "label"): "accept"}

# Template ordinals of each note. Verbs: completion 0 present, 1 infinitive, 2 perfect, 3 PPP;
# recognition 5-8 in the same order. Nominals: completion 0 nominative sg., 1 genitive sg., 2 gender,
# 3 nominative pl., 4 genitive pl., 5-7 m./f./n., 8 m./f., 9 all genders; recognition 10-18
# in the same order without gender.
THREE, FOUR = [0, 1, 2, 5, 6, 7], [0, 1, 2, 3, 5, 6, 7, 8]
VERB_CARDS = {
    "ab|sūmere": FOUR,
    "re|ferre": FOUR,
    "ad|esse": THREE,
    "esse": THREE,
    "timēre": THREE,
    "placēre": FOUR,
    "dīcere": FOUR,
    "iubēre": FOUR,
    "loquī": THREE,
    "audēre": THREE,
    "gaudēre": THREE,
    "dūcere": THREE,
    "laudāre": FOUR,
}
NOMINAL_CARDS = {
    "īnsula": [0, 1, 2, 10, 11],
    "castra": [2, 3, 4, 12, 13],
    "pars": [0, 1, 2, 4, 10, 11, 13],
    "aliēnus": [5, 6, 7, 14, 15, 16],
    "ācer": [5, 7, 14, 16],
    "fortis": [7, 8, 16, 17],
    "fēlīx": [1, 9, 11, 18],
}
# The Latin of each card, by completion ordinal: verbs as present, infinitive, perfect, PPP.
VERB_FORMS = {
    "ab|sūmere": ("ab|sūmō", "ab|sūmere", "ab|sūmpsī", "ab|sūmptum"),
    "re|ferre": ("re|ferō", "re|ferre", "rettulī", "relātum"),
    "ad|esse": ("ad|sum", "ad|esse", "af|fuī"),
    "esse": ("sum", "esse", "fuī"),
    "timēre": ("timeō", "timēre", "timuī"),
    "placēre": ("placeō", "placēre", "placuī / placitus sum", "placitum"),
    "dīcere": ("dīcō", "dīcere", "dīxī", "dictum"),
    "iubēre": ("iubeō", "iubēre", "iussī", "iussum"),
    "loquī": ("loquor", "loquī", "locūtus sum"),
    "audēre": ("audeō", "audēre", "ausus sum"),
    "gaudēre": ("gaudeō", "gaudēre", "gāvīsus sum"),
    "dūcere": ("dūcō", "dūcere", "dūxī", "ductum"),
    "laudāre": ("laudō", "laudāre", "laudāvī", "laudātum"),
}
NOMINAL_FORMS = {
    "īnsula": {0: "īnsula", 1: "īnsulae", 2: "f."},
    "castra": {2: "n.", 3: "castra", 4: "castrōrum"},
    "pars": {0: "pars", 1: "partis", 2: "f.", 4: "partium"},
    "aliēnus": {5: "aliēnus", 6: "aliēna", 7: "aliēnum"},
    "ācer": {5: "ācer", 6: "ācris", 7: "ācre"},
    "fortis": {7: "forte", 8: "fortis"},
    "fēlīx": {1: "fēlīcis", 9: "fēlīx"},
}
# Section 5 of the contract: Dictionary Form lists the forms with the gender and the (Pl.) or (Gen. Pl. …) note.
DICTIONARY = {
    "īnsula": "īnsula, īnsulae f.",
    "castra": "castra, castrōrum n. (Pl.)",
    "pars": "pars, partis f. (Gen. Pl. partium)",
    "aliēnus": "aliēnus, aliēna, aliēnum",
    "ācer": "ācer, ācris, ācre",
    "fortis": "fortis, forte",
    "fēlīx": "fēlīx, fēlīcis",
}
# The class that the source tag of each nominal note confirms, as in the contract's nominal-layout.json.
WORD_CLASS = {
    "īnsula": "noun",
    "castra": "noun",
    "pars": "noun",
    "aliēnus": "adjective",
    "ācer": "adjective",
    "fortis": "adjective",
    "fēlīx": "adjective",
}
# Front and back of the two cards of delegated review. The Latin follows from their synthetic inputs; the
# wording around it is that of v0.5.0. Neither card may say that a human reviewed it.
DELEGATED_CARDS = {
    "authored": (["īnsula", "īnsula, īnsulae f."], ["īnsula", "īnsula, īnsulae f.", "Insel", "S. 3"]),
    "pipeline": (
        ["Bilde die lateinische Form: puella", "Kasus: Akkusativ; Numerus: Singular; Genus: Femininum"],
        ["puellam", "Stamm/Basis: puellā"],
    ),
}
FORMS = {VERBS: {lemma: dict(enumerate(forms)) for lemma, forms in VERB_FORMS.items()}, NOMINALS: NOMINAL_FORMS}
BLOCKED = {"dūcere": 3, "ācer": 6}  # the role without its needed acceptance
OMITTED = ("ad|esse", "esse", "timēre")  # the source writes `-` for the PPP
GENDERS = {"de": {"f.": "Femininum", "n.": "Neutrum"}, "en": {"f.": "Feminine", "n.": "Neuter"}}
VERB_SLOTS = ("Present", "Infinitive", "Perfect", "PPP", "Supine")
VERB_PREFIXES = tuple(f"{recipe}{role}" for recipe in ("Completion", "Recognition") for role in VERB_SLOTS)
NOMINAL_ROLES = ("NomSg", "GenSg", "Gender", "NomPl", "GenPl", "Masc", "Fem", "Neut", "MascFem", "AllGenders")
NOMINAL_PREFIXES = (
    *(f"NominalCompletion{role}" for role in NOMINAL_ROLES),
    *(f"NominalRecognition{role}" for role in NOMINAL_ROLES if role != "Gender"),
)
PREFIXES = {VERBS: VERB_PREFIXES, NOMINALS: NOMINAL_PREFIXES}
INVENTORY = {VERBS: VERB_CARDS, NOMINALS: NOMINAL_CARDS}
LAYOUTS = {"verb": VERBS, "nominal": NOMINALS}
LAYOUT_NAMES = {kind: name for name, kind in LAYOUTS.items()}
FRESH = ("--approve-fresh-import", "--approve-fresh-nominal-import")
CAPTURE = ("--selection", "selection.json", "--closed-backup", "--interval-confirmed")
BINDING = ("destination", "profile", "schema", "managed_set")

# case -> (language, withheld analysis, meaning on the front, meaning on the back)
DISPLAY = {
    "show-1": ("de", "placeholders", "show", "inline"),
    "show-2": ("de", "neutral", "hide", "disclosure"),
    "show-3": ("de", "hide", "show", "disclosure"),
    "show-4": ("en", "placeholders", "hide", "inline"),
    "show-5": ("en", "neutral", "show", "disclosure"),
    "show-6": ("en", "hide", "hide", "disclosure"),
}
PRODUCTION = "Bilde die lateinische Form: "
PLURAL = "Kasus: Akkusativ; Numerus: Plural; Genus: Femininum"
# form -> (recipe, cue, features). The cues and features of the cohort are public in v0.5.0-reference-coverage-plan.md.
NINE = {
    "īnsulās": ("noun_declension", "īnsula", PLURAL),
    "dominās": ("noun_declension", "domina", PLURAL),
    "amīcās": ("noun_declension", "amīca", PLURAL),
    "viās": ("noun_declension", "via", PLURAL),
    "silvās": ("noun_declension", "silva", PLURAL),
    "puellās": ("noun_declension", "puella", PLURAL),
    "amās": (
        "verb_production",
        "amāre",
        "Numerus: Singular; Person: 2. Person; Tempus: Präsens; Modus: Indikativ; Genus verbi: Aktiv",
    ),
    "laudant": (
        "verb_production",
        "laudāre",
        "Numerus: Plural; Person: 3. Person; Tempus: Präsens; Modus: Indikativ; Genus verbi: Aktiv",
    ),
    "bonam": ("adjective_declension", "bonus", "Kasus: Akkusativ; Numerus: Singular; Genus: Femininum"),
}


def native() -> dict[str, Any]:
    """The table reader and the import settings of the existing backend check."""
    return runpy.run_path(str(ROOT / "scripts/check-managed-anki.py"))


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cli(folder: Path, *args: str | Path, refused: bool = False) -> str:
    """Run one public command of the candidate, keep it in commands.jsonl and return its output."""
    command = [str(arg) for arg in args]
    result = subprocess.run(
        [sys.executable, "-m", "latinitas_cards", *command], cwd=folder, capture_output=True, text=True
    )
    entry = {"command": command, "exit": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    with (folder / "commands.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if (result.returncode != 0) != refused:
        raise SystemExit(f"unexpected exit {result.returncode}: {' '.join(command)}\n{result.stdout}{result.stderr}")
    return result.stderr if refused else result.stdout


def rows(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    columns = next(line for line in lines if line.startswith("#columns:")).removeprefix("#columns:").strip()
    return list(csv.DictReader((line for line in lines if not line.startswith("#")), fieldnames=columns.split(",")))


def header(path: Path, name: str) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    return next(line for line in lines if line.startswith(f"#{name}:")).split(":", 1)[1]


def conclude(title: str, problems: list[str]) -> NoReturn:
    print(f"{'FAIL' if problems else 'PASS'}: {title}", *problems, sep="\n  ")
    raise SystemExit(1 if problems else 0)


# --- Fixtures -----------------------------------------------------------------


def source_packages(folder: Path, *names: str, english: bool = False, special_guid: bool = False) -> None:
    """Export one collection, and once more under the second name after its meanings changed."""
    from anki.collection import Collection

    path = folder / "source.anki2"
    collection = Collection(str(path))
    try:
        model = collection.models.new("Vokabel")
        for field in ("Latein", "Konstruktion_Hinweise", "Deutsch"):
            collection.models.add_field(model, collection.models.new_field(field))
        template = collection.models.new_template("Karte")
        template.update(qfmt="{{Latein}}", afmt="{{Deutsch}}")
        collection.models.add_template(model, template)
        collection.models.add(model)
        for index, (lexical, parts, meaning, tags) in enumerate(SOURCE):
            note = collection.new_note(collection.models.by_name("Vokabel"))
            note.fields = [lexical, parts, ENGLISH[meaning] if english else meaning]
            note.tags = tags.split()
            # Anki's own GUIDs can contain & < and >, which the export escapes. The quote is one more escaped character.
            note.guid = 'kit&<>"' if special_guid and lexical == "dūcere" else f"kit-{index:02}"
            collection.add_note(note, collection.decks.id("Vokabeln"))
        for name in names:
            if name != names[0]:
                for nid in collection.find_notes(""):
                    note = collection.get_note(nid)
                    note["Deutsch"] = RENAMED.get(note["Latein"], note["Deutsch"])
                    collection.update_note(note)
            collection.export_collection_package(str(folder / name), include_media=False, legacy=False)
            collection.reopen()
    finally:
        collection.close()


def setup(folder: Path, source: str, *options: str, language: str = "de") -> None:
    roles = ("present_infinitive", "present_1s", "perfect_1s", "perfect_passive_participle")
    cli(
        folder,
        *("setup", "--input", source, "--profile", "profile.json", "--non-interactive", "--confirm"),
        *("--note-type", "Vokabel", "--lexical-field", "Latein", "--principal-parts-field", "Konstruktion_Hinweise"),
        *("--meaning-field", "Deutsch", "--separator", ",", *(a for role in roles for a in ("--role", role))),
        *("--recipe", "principal_part_completion", "--recipe", "principal_part_recognition"),
        *("--usage-notes", "--compound-pipes", "--deponent-layouts", "--include-source-tag", "Verb"),
        *("--terminology", "user", "--language-tag", language, "--target-deck", DECK, *options),
    )


NOMINAL_OPTIONS = ("--noun-tag", "Substantiv", "--adjective-tag", "Adjektiv", "--verb-tag", "Verb")


def reconfigure(folder: Path, source: str, *options: str) -> None:
    cli(
        folder,
        *("setup", "--input", source, "--profile", "profile.json", "--reconfigure", "--non-interactive"),
        *("--confirm", *options),
    )


def follow_night_mode(folder: Path) -> None:
    """`morphology.appearance` is a documented manual edit; `auto` follows the theme of the client."""
    profile = read(folder / "profile.json")
    profile["morphology"]["appearance"] = "auto"
    write(folder / "profile.json", profile)


def decide(folder: Path, source: str, decisions: dict[tuple[str, str | None, str], str], name: str) -> None:
    """Fill the named rows of a review sheet and import it; each other row stays open."""
    cli(folder, "claims", "export-review", source, "--profile", "profile.json", "--out", f"{name}.csv")
    sheet = folder / f"{name}.csv"
    with sheet.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns, claims = list(reader.fieldnames or ()), list(reader)
    left = dict(decisions)
    for claim in claims:
        role_kind = "verb_class" if claim["role"] == "verb_class" else claim["kind"]
        form = None if role_kind == "verb_class" else claim["form"]
        if verdict := left.pop((claim["lemma"], form, role_kind), None):
            claim.update(decision=verdict, reviewer="Synthetic kit reviewer")
    if left:
        raise SystemExit(f"the review sheet lacks these claims: {sorted(map(str, left))}")
    with (folder / f"{name}-decided.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(claims)
    cli(folder, "claims", "import-review", source, "--profile", "profile.json", "--sheet", f"{name}-decided.csv")


def generate(folder: Path, source: str, output: str, *options: str) -> None:
    cli(folder, "generate", "--input", source, "--profile", "profile.json", "--output", output, *options)


def exports(folder: Path, special_guid: bool) -> None:
    """The exports of all update cases: one collection, its settings and its renamed later copy."""
    folder.mkdir()
    first, later = "collection-A.colpkg", "collection-B.colpkg"
    source_packages(folder, first, later, special_guid=special_guid)
    checksums = {name: digest(folder / name) for name in (first, later)}
    # Nominal cards come later, as for a learner who already studies the verbs.
    setup(folder, first)
    verb_only = {key: verdict for key, verdict in DECISIONS.items() if key[0] != "ācer"}
    decide(folder, first, verb_only, "sheet-verbs")
    generate(folder, first, "verbs-only.csv", "--approve-fresh-import")
    reconfigure(folder, first, *NOMINAL_OPTIONS)
    decide(folder, first, {("ācer", "ācris", "label"): "reject"}, "sheet-nominal")
    generate(folder, first, "A.csv", "--approve-fresh-nominal-import")
    confirm = ("--profile", "profile.json", "--confirm")
    cli(
        folder,
        *("streams", "confirm", "--input", first, "--new", "Kit", "--confirmed-by", "Synthetic person"),
        *("--adopt-state", *confirm),
    )
    cli(folder, "streams", "confirm", "--input", later, "--continue", "Kit", *confirm)
    generate(folder, later, "B.csv")  # no approval option: the earlier export is found
    for name, options in (
        ("front-hide", ("--meaning-front", "hide")),
        ("neutral", ("--withheld-analysis", "neutral")),
        ("hide", ("--withheld-analysis", "hide")),
    ):
        copied = folder.with_name(f"exports-{name}")
        copied.mkdir()
        for kept in (first, "profile.json", f"{first}.claims.json"):
            shutil.copyfile(folder / kept, copied / kept)
        reconfigure(copied, first, *options)
        generate(copied, first, "out.csv", *FRESH)
        shutil.copyfile(copied / "out.csv", folder / f"{name}.csv")
        shutil.copyfile(copied / "out.nominal.csv", folder / f"{name}.nominal.csv")
        shutil.copyfile(copied / "profile.json", folder / f"{name}-profile.json")
    decide(folder, later, PPP_LATER, "sheet-ppp")
    generate(folder, later, "ppp.csv")
    if checksums != {name: digest(folder / name) for name in checksums}:
        raise SystemExit("a command changed a source package")


def reference(folder: Path, layout: str, back: str = "inline", language: str = "de") -> Json:
    options = ("--layout", layout, "--meaning-back", back, "--language", language)
    return dict(json.loads(cli(folder, "reference-setup", "--format", "json", *options)))


def install(collection: Any, name: str, fields: Iterable[str], templates: Iterable[Json], css: str) -> None:
    model = collection.models.new(name)
    for field in fields:
        collection.models.add_field(model, collection.models.new_field(field))
    for entry in templates:
        template = collection.models.new_template(entry["name"])
        template.update(qfmt=entry["front"], afmt=entry["back"])
        collection.models.add_template(model, template)
    model["css"] = css
    collection.models.add(model)


def new_profile(case: Path) -> Path:
    """An isolated Anki base with one empty profile `Kit`, without sync and update checks."""
    from anki.collection import Collection
    from aqt.profiles import ProfileManager

    base = case / "base"
    base.mkdir(parents=True)
    manager = ProfileManager(str(base))
    manager.setupMeta()
    manager.create("Kit")
    manager.load("Kit")
    manager.meta.update(defaultLang="en_US", check_for_updates=False, check_for_addon_updates=False)
    manager.profile["autoSync"] = False
    manager.save()
    manager.db.close()
    path = base / "Kit" / "collection.anki2"
    path.parent.mkdir(exist_ok=True)
    Collection(str(path)).close()
    return path


def seed(path: Path) -> None:
    """Give a closed collection unequal schedules, reviews, a suspended card, notes and a tag."""
    with closing(sqlite3.connect(path)) as db, db:
        for index, (nid, fields) in enumerate(db.execute("select id,flds from notes order by id").fetchall()):
            values = fields.split("\x1f")
            values[-1] = f"Eigene Notiz {index} ä"
            db.execute("update notes set flds=?, tags=tags||'privat ' where id=?", ("\x1f".join(values), nid))
        for index, (cid,) in enumerate(db.execute("select id from cards order by nid,ord").fetchall()):
            queue, reps = -1 if index % 7 == 1 else 2, 3 + index
            db.execute(
                "update cards set type=2,queue=?,due=?,ivl=?,factor=?,reps=?,lapses=?,flags=? where id=?",
                (queue, 4000 + 3 * index, 9 + index, 2200 + 10 * index, reps, index % 3, index % 4, cid),
            )
            for review in range(1 + index % 3):
                stamp = 1700000000000 + 100 * index + review
                db.execute("insert into revlog values (?,?,-1,3,?,4,2300,1500,1)", (stamp, cid, 9 + index))


def start(
    kit: Path,
    case: str,
    files: Iterable[Path],
    back: str = "inline",
    language: str = "de",
    css: str | None = None,
    extra_back: str = "",
    seeded: bool = True,
) -> None:
    """A case whose collection holds the named exports, set up from the printed reference."""
    from anki.collection import Collection

    folder = kit / case
    path = new_profile(folder)
    collection = Collection(str(path))
    try:
        collection.decks.id(DECK)
        for layout, name in LAYOUTS.items():
            entry = reference(folder, layout, back, language)
            templates = [{**t, "back": t["back"] + extra_back} for t in entry["templates"]]
            install(collection, name, entry["fields"], templates, entry["css"] if css is None else css)
    finally:
        collection.close()
    for file in files:
        native()["native_import"](path, file)
    if seeded:
        seed(path)
    snapshot(folder, "start")


def prepare(kit: Path, candidate: str, special_guid: bool) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    revision = git("rev-parse", f"{candidate}^{{commit}}")
    if git("status", "--porcelain", "--", "src") or git("diff", "--name-only", revision, "--", "src"):
        raise SystemExit(
            f"src/ of this checkout is not that of {revision}; check out a commit with the kit and the same src/"
        )
    if Path(latinitas_cards.__file__).resolve().parent != ROOT / "src/latinitas_cards":
        raise SystemExit(f"this Python uses {latinitas_cards.__file__}; install this checkout with pip install -e")
    from latinitas_cards.acceptance_policy import implementation_digest

    kit.mkdir(parents=True)
    out = kit / "exports"
    exports(out, special_guid)
    setups = kit / "setup"
    setups.mkdir()
    for layout in LAYOUTS:
        for back in ("inline", "disclosure"):
            options = ("--layout", layout, "--meaning-back", back, "--out", f"{layout}-{back}.md")
            cli(setups, "reference-setup", *options)
            write(setups / f"{layout}-{back}.json", reference(setups, layout, back))

    new_profile(kit / "journey")
    snapshot(kit / "journey", "start")
    first = (out / "A.csv", out / "A.nominal.csv")
    start(kit, "meaning", first)
    start(kit, "withheld", first)
    styles = ROOT / "tests/fixtures/reference-css"
    for css in ("v2", "v3"):
        start(kit, f"css-{css}", first, css=(styles / f"{css}.css").read_text(encoding="utf-8"))
    custom = read(setups / "verb-inline.json")["css"] + CUSTOM_CSS
    start(kit, "css-custom", first, css=custom)
    start(kit, "slots", first, css=custom, extra_back=CUSTOM_BACK)
    for case, (language, withheld, front, back) in DISPLAY.items():
        folder = kit / f"{case}-export"
        folder.mkdir()
        source_packages(folder, "collection.colpkg", english=language == "en")
        options = ("--withheld-analysis", withheld, "--meaning-front", front, "--meaning-back", back)
        setup(folder, "collection.colpkg", *NOMINAL_OPTIONS, *options, language=language)
        follow_night_mode(folder)
        decide(folder, "collection.colpkg", DECISIONS, "sheet")
        generate(folder, "collection.colpkg", "out.csv", *FRESH)
        files = (folder / "out.csv", folder / "out.nominal.csv")
        start(kit, case, files, back=back, language=language, seeded=False)
    authored_review(kit)
    pipeline_review(kit)
    nine_cards(kit)

    packages = ("anki", "aqt", "PyQt6", "PyQt6-Qt6", "PyQt6-WebEngine", "PyQt6-WebEngine-Qt6")
    write(
        kit / "kit.json",
        {
            "candidate": revision,
            "special_guid": special_guid,
            "implementation_digest": implementation_digest(),
            "kit_script_sha256": digest(Path(__file__)),
            "checkout": git("rev-parse", "HEAD"),
            "python": sys.version,
            "os": platform.platform(),
            "packages": {name: installed(name) for name in packages},
            "prepared_at": datetime.now(UTC).isoformat(),
        },
    )
    print(f"Prepared {kit} for {revision}. This is no native acceptance; follow docs/native-v051-acceptance.md.")


def installed(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


# --- Delegated review and the nine automatic cards ----------------------------


def judged(shown: Json, session: str, quotes: dict[str, Json]) -> Json:
    """One synthetic agent that passes every assertion with a quote from the packet."""
    return {
        "agent": {
            "name": f"Synthetic {session}",
            "model": "synthetic/1",
            "configuration_sha256": hashlib.sha256(b"synthetic native kit agent").hexdigest(),
            "session_id": session,
        },
        "judgments": [
            {"assertion_id": a["id"], "verdict": "pass", "reason": "Quoted.", "evidence": [quotes[a["id"]]]}
            for a in shown["packet"]["projection"]["assertions"]
        ],
        "completed_at": "2026-01-02T03:04:05Z",
    }


def submission(folder: Path, shown: Json, quotes: dict[str, Json], excerpts: list[Json]) -> None:
    review = {"stage": "blind", "input_sha256": shown["input_sha256"], **judged(shown, "reviewer-1", quotes)}
    entry = {
        "projection": shown["packet"]["projection"],
        "excerpts": excerpts,
        "author": judged(shown, "author-1", quotes),
        "reviews": [review],
        "resolutions": [],
        "observations": [],
    }
    write(folder / "submission.json", [entry])


def mandate(folder: Path, scope: Json, *where: str) -> str:
    write(folder / "scope.json", [{**scope, "source_name": "Synthetic kit"}])
    made = cli(
        folder,
        *("delegation", "create", "--project", "Synthetic kit", "--commissioned-by", "Synthetic person"),
        *("--reference", "synthetic message", "--scope", "scope.json", *where, "--confirm-statement", "--json"),
    )
    identity = str(json.loads(made)["mandate"]["mandate_id"])
    (folder / "mandate.txt").write_text(identity + "\n", encoding="utf-8")
    return identity


def quote(source: str, reference_: str, version_: str, text: str) -> Json:
    return {"source": source, "reference": reference_, "version": version_, "text": text}


def authored_review(kit: Path) -> None:
    """One authored card accepted by synthetic agents, and its note type, not yet imported."""
    from anki.collection import Collection

    from latinitas_cards.authored_notes import AUTHORED_NOTE_TYPES

    folder = kit / "authored"
    path = new_profile(folder)
    item = {
        "schema_version": 1,
        "kind": "vocab",
        "key": "insula",
        "status": "include",
        "language_tag": "de",
        "provenance": {"document": "Synthetic course", "section": "1", "reference": "S. 3"},
        "lemma": "īnsula",
        "dictionary_form": "īnsula, īnsulae f.",
        "meaning": "Insel",
    }
    (folder / "notes.jsonl").write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")
    text = "īnsula, īnsulae f. = Insel"
    material = [{"name": "Synthetic course, S. 3", "text": text}]
    write(folder / "material.json", material)
    inventory = {"kind": "authored-file", "namespace": "kit", "path": "../../notes.jsonl"}
    scope = {"input_kind": "authored", "inventory": inventory, "recipes": ["authored/vocab"]}
    identity = mandate(folder, scope, "--input", "notes.jsonl")
    target = ("notes.jsonl", "--namespace", "kit")
    (card,) = json.loads(cli(folder, "authored", "preview", *target, "--delegated", "--json"))["cards"]
    ref = ("--note-id", card["note_id"], "--card-key", card["card_key"], "--material", "material.json")
    shown = json.loads(cli(folder, "authored", "review-request", *target, *ref, "--json"))
    source = quote("Synthetic course, S. 3", "S. 3", "1", text)
    submission(folder, shown, dict.fromkeys(("lemma", "dictionary_form", "meaning"), source), material)
    recorded = ("--mandate", identity, "--submission", "submission.json", "--json")
    cli(folder, "authored", "record-delegated", *target, *recorded)
    (folder / "csv").mkdir()
    cli(folder, "authored", "export", *target, "--delegated", "--output-dir", "csv", "--deck", DECK, "--json")
    schema = AUTHORED_NOTE_TYPES["vocab"]
    collection = Collection(str(path))
    try:
        collection.decks.id(DECK)
        template = {"name": "Recognition", "front": schema.front_template, "back": schema.back_template}
        install(collection, schema.name, schema.field_names, [template], "")
    finally:
        collection.close()
    snapshot(folder, "start")


def pipeline_review(kit: Path) -> None:
    """One pipeline card (accusative singular of puella) accepted by synthetic agents."""
    from anki.collection import Collection

    folder = kit / "pipeline"
    path = new_profile(folder)
    sys.path.insert(0, str(ROOT / "tests/integration"))
    import grammar_pipeline_test as grammar  # the synthetic deck of the candidate's own tests

    profile, objectives, _ = grammar.fixture(folder / "input")
    wanted = read(objectives)
    wanted["forms"] = [
        form
        for form in wanted["forms"]
        if form["recipe"] == "noun_declension" and form["target"]["number"] == "singular"
    ]
    write(objectives, wanted)
    options = ("--profile", str(profile), "--objectives", str(objectives), "--output", "run")
    cli(folder, "pipeline", "adapt", "--kind", "phrase-inputs", *options, "--json")
    inventory = {"kind": "csv-scope", "source_scope": "synthetic-scope"}
    scope = {"input_kind": "pipeline", "inventory": inventory, "recipes": ["noun_declension"]}
    identity = mandate(folder, scope, "--profile", str(profile))
    (card,) = json.loads(cli(folder, "pipeline", "preview", "--run", "run", "--json"))["cards"]
    ref = ("--run", "run", "--note-id", card["note_id"], "--card-key", card["card_key"], "--json")
    shown = json.loads(cli(folder, "pipeline", "review-request", *ref))
    bennett = "Bennett, New Latin Grammar (1918), section 20"
    quotes = {
        "source": quote("n/Parts", "note n", "1", "puella — puellae"),
        "target": quote("n/Parts", "note n", "1", "puellam"),
        "stem": quote(bennett, "Porta", "1918", "stem, portā-"),
        "rendered": quote(bennett, "Porta", "1918", "portam"),
    }
    submission(folder, shown, quotes, [])
    recorded = ("--mandate", identity, "--submission", "submission.json", "--json")
    cli(folder, "pipeline", "record-delegated", "--run", "run", *recorded)
    exported = cli(folder, "pipeline", "export", "--run", "run", "--output", "cards.csv", "--json")
    write(folder / "export.json", json.loads(exported))
    plan = json.loads(cli(folder, "pipeline", "migration-plan", "--json"))
    write(folder / "note-type.json", plan)
    collection = Collection(str(path))
    try:
        collection.decks.id(header(folder / "cards.csv", "deck"))
        install(collection, GRAMMAR, *grammar_type(plan))
    finally:
        collection.close()
    snapshot(folder, "start")


def grammar_type(plan: Json) -> tuple[list[str], list[Json], str]:
    return list(plan["fields"]), list(plan["templates"]), str(plan["css"])


def nine_cards(kit: Path) -> None:
    """The printed note type and a stand-in file; the real files come from the run of T-298."""
    folder = kit / "nine"
    folder.mkdir()
    options = ("--acceptance", "--family", "grammar", "--json")
    plan = json.loads(cli(folder, "pipeline", "migration-plan", *options))
    write(folder / "note-type.json", plan)
    fields, templates, _ = grammar_type(plan)
    ordinals = {entry["name"]: index for index, entry in enumerate(templates)}
    columns = [name for name in fields if name != "Personal Notes"] + ["Tags"]
    with (folder / "stand-in.csv").open("w", encoding="utf-8", newline="") as stream:
        stream.write(f"#separator:Comma\n#html:true\n#notetype:{GRAMMAR}\n#deck:{DECK}\n#tags column:{len(columns)}\n")
        writer = csv.DictWriter(stream, columns, restval="", lineterminator="\n")
        stream.write("#columns:")
        writer.writeheader()
        for form, (recipe, cue, features) in NINE.items():
            slot = f"Grammar{ordinals[recipe]}"
            key = f"{recipe}:standalone"
            why = "<details><summary>Warum diese Antwort?</summary><p>STAND-IN, keine echte Karte</p></details>"
            panel = f'<section class="acceptance-panel"><small>Automatisch geprüft</small>{why}</section>'
            row = {
                "LatinitasID": f"stand-in-{form}",
                "CardKey": key,
                f"{slot}Enabled": "1",
                f"{slot}Prompt": f"<div>{PRODUCTION}{cue}<br>{features}</div>",
                f"{slot}Answer": f"<div>{form}{panel}</div>",
                "Acceptance Data": json.dumps({"cards": [{"acceptance": "automatic", "card_key": key}], "version": 1}),
                "Tags": "latinitas::acceptance::automatic",
            }
            writer.writerow(row)


def nine_start(kit: Path, files: list[Path]) -> None:
    """An empty collection with the acceptance note type under the name and deck that the files give."""
    from anki.collection import Collection

    folder = kit / "nine"
    ((name, deck),) = {(header(file, "notetype"), header(file, "deck")) for file in files}
    collection = Collection(str(new_profile(folder)))
    try:
        collection.decks.id(deck)
        install(collection, name, *grammar_type(read(folder / "note-type.json")))
    finally:
        collection.close()
    snapshot(folder, "start")
    print(f"Empty collection with note type {name!r} and deck {deck!r}. Import {len(files)} file(s) in Anki.")


# --- Closed collections and their comparison ----------------------------------


def snapshot(case: Path, name: str) -> Path:
    """Copy the closed collection of a case; refuse while Anki has it open."""
    path = case / "base/Kit/collection.anki2"
    for suffix in ("-wal", "-journal"):
        side = path.with_name(path.name + suffix)
        if side.exists():  # also an empty one: Anki removes it when it closes
            raise SystemExit(f"{side} exists: close Anki first")
    target = case / f"{name}.anki2"
    if target.exists():
        raise SystemExit(f"{target} exists: every step runs once")
    shutil.copyfile(path, target)
    return target


def note_types(path: Path) -> dict[str, Json]:
    """Names, fields, templates, styling and other settings of each note type of a closed copy."""
    from anki.notetypes_pb2 import Notetype

    tables = native()["tables"](path)
    result: dict[str, Json] = {}
    for kind in tables["notetypes"]:
        config = Notetype.Config.FromString(bytes.fromhex(kind["config"]))
        templates = []
        for row in sorted((r for r in tables["templates"] if r["ntid"] == kind["id"]), key=lambda r: r["ord"]):
            texts = Notetype.Template.Config.FromString(bytes.fromhex(row["config"]))
            entry = {"name": row["name"], "front": texts.q_format, "back": texts.a_format}
            texts.ClearField("q_format")
            texts.ClearField("a_format")
            templates.append(entry | {"settings": texts.SerializeToString(deterministic=True).hex()})
        fields = sorted((r for r in tables["fields"] if r["ntid"] == kind["id"]), key=lambda r: r["ord"])
        names = [field["name"] for field in fields]
        css = config.css
        config.ClearField("css")
        config.ClearField("reqs")  # Anki derives these from the fronts
        settings = [config.SerializeToString(deterministic=True).hex(), *(field["config"] for field in fields)]
        result[kind["name"]] = {
            "id": kind["id"],
            "fields": names,
            "templates": templates,
            "css": css,
            "settings": settings,
        }
    return result


class Change:
    """What one step may change. Whatever is not named here must stay identical."""

    def __init__(
        self,
        fields: dict[str, dict[str, Test]] | None = None,
        cards: dict[str, list[int]] | None = None,
        new_notes: dict[str, dict[str, list[int]]] | None = None,
        tags: dict[str, tuple[set[str], set[str]]] | None = None,
        layout: dict[str, Json] | None = None,
        added_types: Iterable[str] = (),
        deck: str = DECK,
        added_decks: Iterable[str] = (),
        study: bool = False,
        suspended: int = 0,
    ) -> None:
        self.fields = fields or {}  # lemma -> field -> test of (before, after)
        self.cards = cards or {}  # lemma -> ordinals of new cards
        self.new_notes = new_notes or {}  # note type -> lemma -> ordinals
        self.tags = tags or {}  # lemma -> (removed, added)
        self.layout = layout or {}  # note type -> expected css or backs
        self.added_types = set(added_types)
        self.deck = deck  # of each new card
        self.added_decks = set(added_decks)
        self.study = study  # new reviews, and new schedules on the reviewed cards only
        self.suspended = suspended  # cards that the learner suspends without a review


def named(tables: Tables, types: dict[str, Json]) -> dict[int, Json]:
    """Each note by its native ID, with its field values by name."""
    kinds = {entry["id"]: (name, entry["fields"]) for name, entry in types.items()}
    result = {}
    for note in tables["notes"]:
        kind, fields = kinds[note["mid"]]
        values = dict(zip(fields, note["flds"].split("\x1f"), strict=True))
        label = values.get("Lemma") or values.get("LatinitasID") or str(note["id"])
        result[note["id"]] = {"type": kind, "label": label, "values": values, "row": note}
    return result


def deck_names(tables: Tables) -> dict[int, str]:
    return {deck["id"]: deck["name"].replace("\x1f", "::") for deck in tables["decks"]}


# What grading changes on a card, and the daily counts that Anki keeps on its deck.
SCHEDULE = {"type", "queue", "due", "ivl", "factor", "reps", "lapses", "left", "mod", "usn", "data"}
DECK_COUNTS = {"common", "mtime_secs", "usn"}
NEW_CARD = ("type", "queue", "ivl", "factor", "reps", "lapses", "left", "odue", "odid", "flags")


def same_text(before: str, after: str) -> bool:
    """Anki's editor writes &quot; as a plain mark and `hidden` as `hidden=""` in each note that it opens."""

    def plain(markup: str) -> str:
        return markup.replace('<span hidden=""', "<span hidden").replace("&quot;", '"')

    return plain(before) == plain(after)


def compare(before: Tables, after: Tables, old_types: Json, new_types: Json, change: Change) -> list[str]:
    """Every difference between two closed collections that the step does not allow."""
    problems: list[str] = []
    old, new = named(before, old_types), named(after, new_types)
    for gone in old.keys() - new.keys():
        problems.append(f"note {old[gone]['label']} is gone")
    for nid, entry in old.items():
        if nid not in new:
            continue
        label, current = entry["label"], new[nid]
        allowed = change.fields.get(label, {})
        opened = change.study and entry["row"]["flds"] != current["row"]["flds"]
        for field, value in entry["values"].items():
            later = current["values"].get(field)
            if field in allowed:
                if later is None or not allowed[field](value, later):
                    problems.append(f"{label}: {field} is not as expected: {short(later)}")
            elif value != later and not (opened and later is not None and same_text(value, later)):
                problems.append(f"{label}: {field} changed from {short(value)} to {short(later)}")
        removed, added = change.tags.get(label, (set(), set()))
        tags = set(entry["row"]["tags"].split())
        if set(current["row"]["tags"].split()) != tags - removed | added:
            problems.append(f"{label}: tags are {current['row']['tags']!r}, before {entry['row']['tags']!r}")
        touched = opened or label in change.fields or label in change.tags or label in change.cards
        for column, value in entry["row"].items():
            if column in ("flds", "tags") or (touched and column in ("mod", "usn")):
                continue
            if current["row"][column] != value:
                problems.append(f"{label}: note column {column} changed")

    reviews = [row for row in after["revlog"] if row not in before["revlog"]]
    if any(row not in after["revlog"] for row in before["revlog"]) or (reviews and not change.study):
        problems.append("the review history changed")
    reviewed = {row["cid"] for row in reviews}
    suspended = 0
    old_cards = {card["id"]: card for card in before["cards"]}
    new_cards = {card["id"]: card for card in after["cards"]}
    for cid, card in old_cards.items():
        later = new_cards.get(cid, {})
        differs = {column for column in card if later.get(column) != card[column]}
        if differs and differs <= {"queue", "mod", "usn"} and later["queue"] == -1 and cid not in reviewed:
            suspended += 1
        elif differs and not (cid in reviewed and differs <= SCHEDULE):
            problems.append(f"{old[card['nid']]['label']}: card {card['ord']} changed or is gone: {sorted(differs)}")
    if suspended != change.suspended:
        problems.append(f"{suspended} cards were suspended, expected {change.suspended}")
    created: dict[tuple[str, str], list[int]] = {}
    for cid in new_cards.keys() - old_cards.keys():
        card, owner = new_cards[cid], new[new_cards[cid]["nid"]]
        created.setdefault((owner["type"], owner["label"]), []).append(card["ord"])
        if any(card[column] for column in NEW_CARD):
            problems.append(f"{owner['label']}: new card {card['ord']} is not new: {card}")
        if deck_names(after).get(card["did"]) != change.deck:
            problems.append(f"{owner['label']}: new card {card['ord']} is not in the deck {change.deck}")
    expected = {(kind, label): ords for kind, notes in change.new_notes.items() for label, ords in notes.items()}
    kinds = {entry["label"]: entry["type"] for entry in old.values()}
    expected |= {(kinds[label], label): ords for label, ords in change.cards.items()}
    actual = {key: sorted(ords) for key, ords in created.items()}
    if actual != expected:
        problems.append(f"new cards are {actual}, expected {expected}")
    fresh = sorted((new[nid]["type"], new[nid]["label"]) for nid in new.keys() - old.keys())
    wanted = sorted((kind, label) for kind, notes in change.new_notes.items() for label in notes)
    if fresh != wanted:
        problems.append(f"new notes are {fresh}, expected {wanted}")

    if new_types.keys() - old_types.keys() != change.added_types or old_types.keys() - new_types.keys():
        problems.append(f"note types are {sorted(new_types)}, before {sorted(old_types)}")
    for name, entry in old_types.items():
        want = change.layout.get(name, {})
        current = new_types.get(name, {})
        styles = [entry["css"]]
        if "css" in want:  # text that is pasted into Anki may lose its last line break
            styles = [want["css"], want["css"].removesuffix("\n")]
        if current.get("css") not in styles:
            problems.append(f"{name}: unexpected styling")
        backs = want.get("backs", [t["back"] for t in entry["templates"]])
        texts = [{**t, "back": back} for t, back in zip(entry["templates"], backs, strict=True)]
        if any(current.get(key) != entry[key] for key in ("id", "fields", "settings")):
            problems.append(f"{name}: ID, fields or other settings changed")
        if current.get("templates") != texts:
            problems.append(f"{name}: a card type, front or back is not as expected")
    decks = {deck["id"]: deck for deck in after["decks"]}
    for deck in before["decks"]:
        later = decks.pop(deck["id"], {})
        differs = {column for column in deck if later.get(column) != deck[column]}
        if differs - (DECK_COUNTS if change.study else set()):
            problems.append(f"deck {deck['name']} changed: {sorted(differs)}")
    if {deck_names(after)[added] for added in decks} != change.added_decks:
        problems.append(f"new decks are {[deck['name'] for deck in decks.values()]}")
    if before["deck_config"] != after["deck_config"]:
        problems.append("the deck options changed")
    return problems


# --- Expected results of each step --------------------------------------------


def altered(before: str, after: str) -> bool:
    return before != after


def equals(text: str) -> Test:
    return lambda _, after: after == text


def withdrawn(_: str, after: str) -> bool:
    """The rich text editor may keep the markup around the text."""
    return html.unescape(re.sub(r"<[^>]+>", "", after)).strip() == WITHDRAWN


def replaced(old: str, new: str) -> Test:
    return lambda before, after: after == before.replace(old, new) != before


def short(value: str | None) -> str:
    return "nothing" if value is None else repr(visible(value)[:160])


def claimed(pattern: str, markup: str) -> str:
    """The first match of the pattern with the text around it; markup inside a word does not hide it."""
    for text in (re.sub(r"<[^>]+>", "", markup), markup):
        text = html.unescape(text)
        if match := re.search(pattern, text, re.IGNORECASE):
            return repr(text[max(0, match.start() - 60) : match.end() + 60])
    return ""


def asked(kind: str, ordinal: int) -> tuple[bool, int]:
    """Whether a card asks for the form, and the ordinal of its role among the completion cards."""
    if kind == VERBS:
        return ordinal < 5, ordinal % 5
    return ordinal < 10, ordinal if ordinal < 10 else ordinal - 10 + (ordinal >= 12)


def answer_problem(
    language: str, kind: str, label: str, ordinal: int, markup: str, shown: Iterable[int], mode: str = "placeholders"
) -> str:
    """The answer starts with the asked form or role; its analysis and comparison have exactly the expected texts."""
    completion, role = asked(kind, ordinal)
    forms = FORMS[kind][label]
    start = forms[role] if completion else role_label(language, kind, label, ordinal)
    name = GENDERS[language].get(start, "") if completion else ""
    if not re.match(rf"{re.escape(start)}\W*{name}\W*Lemma: ", visible(markup).strip()):
        return f"the answer does not start with {start} {name}".strip()
    words: Any = ROLE_LABELS[language]
    lines = [f"Lemma: {label}"]
    # Only the infinitive of laudāre has an accepted analysis: its own cards show it, the others as a related stem.
    if own := (label, role) == ("laudāre", 1):
        lines.append(words["analysis"])
    if label == "laudāre" and not own:
        lines.append(words["related"])
    elif mode == "placeholders":
        lines.append(words["placeholder"])
    if mode == "neutral" or (mode == "placeholders" and not own):
        lines.append(words["neutral"])
    table = []
    for other, form in forms.items():
        head = role_label(language, kind, label, other)
        if other in shown:
            parts = [form, GENDERS[language].get(form, "")]
            if (label, other) == ("laudāre", 1):
                parts.append(words["analysis"])
            elif mode == "placeholders":
                parts.append(words["source"])
            table.append(f"{head}: {' · '.join(filter(None, parts))}")
        elif mode == "placeholders":
            table.append(f"{head}: {words['withheld']}")
    if kind == VERBS and len(forms) == 3:
        table.append(f"{words['ppp']}: {words['absent']}")
    above, found, rest = panel(markup)
    if sorted(above) != sorted(lines):  # the contract gives no order for the panel
        return f"the analysis says {above}, want {lines}"
    if sorted(found) != sorted(table) or rest != words["heading"][kind]:
        return f"the comparison has {found} {rest}, want {table}"
    return ""


PANEL_END = "</section></section>"


def panel(markup: str) -> tuple[list[str], list[str], str]:
    """The lines above the comparison, its rows, and all other text, which must be the heading."""
    whole = markup[markup.find("<section") :].partition(PANEL_END)[0]
    above, _, table = whole.partition('<section class="morphology-static">')
    block = r"<div[^>]*>(.*?)</div>"
    rest = visible(re.sub(block, "", whole)).strip()
    return (
        [visible(line) for line in re.findall(block, above)],
        [visible(row) for row in re.findall(block, table)],
        rest,
    )


def source_order(kind: str, label: str) -> list[int]:
    """The roles of a note in the order of its source: the infinitive first, or as in the dictionary form."""
    forms = FORMS[kind][label]
    if kind == VERBS:
        return [role for role in (1, 0, 2, 3) if role in forms]
    return sorted(forms, key=lambda role: DICTIONARY[label].index(forms[role]))


def listed(language: str, kind: str, label: str, shown: Iterable[int], mode: str = "placeholders") -> str:
    """The list of forms below the comparison; a blocked form has its marker or, without placeholders, is left out."""
    words: Any = ROLE_LABELS[language]
    forms = FORMS[kind][label]
    blocked = {forms[role] for role in set(forms) - set(shown)}
    if kind == NOMINALS:
        parts = [(form, form) for form in DICTIONARY[label].split(", ")]
    else:
        parts = [(forms[r], f"{role_label(language, kind, label, r)}: {forms[r]}") for r in source_order(kind, label)]
        parts += [("", f"{words['ppp']}: —")] * (label in OMITTED)
    texts = [f"{text} ({words['marker']})" if form in blocked else text for form, text in parts]
    if mode != "placeholders":
        texts = [text for form, text in parts if form not in blocked]
    return (", " if kind == NOMINALS else " ").join(texts)


def spaced(text: str) -> str:
    return " ".join(text.split())


def front_problem(
    language: str, kind: str, label: str, ordinal: int, markup: str, shown: Iterable[int], meaning: str
) -> str:
    """A front has exactly the expected lines and no other markup, so nothing can hide in it."""
    completion, role = asked(kind, ordinal)
    words: Any = ROLE_LABELS[language]
    if completion:
        texts = {r: form if r in shown else words["review"] for r, form in FORMS[kind][label].items()} | {role: "____"}
        want = [f"{role_label(language, kind, label, r)}: {texts[r]}" for r in source_order(kind, label)]
        want += [f"{words['ppp']}: —"] * (label in OMITTED)
    else:
        want = [FORMS[kind][label][role], label]
    want += [meaning] * bool(meaning)
    lines = [line.strip() for line in visible_lines(markup) if line.strip()]
    if lines != want:
        return f"the front shows {lines}, want {want}"
    extra = re.findall(r"<(?!/?strong>|br>)[^>]*>", markup)
    return f"the front has the markup {extra}" if extra else ""


def unblocked(kind: str, label: str) -> list[int]:
    return [role for role in FORMS[kind][label] if role != BLOCKED.get(label)]


def field_problem(
    language: str, kind: str, label: str, ordinal: int, markup: str, shown: Iterable[int], mode: str = "placeholders"
) -> str:
    """The stored answer ends with the comparison and has exactly the expected texts."""
    if rest := markup.partition(PANEL_END)[2]:
        return f"text after the comparison: {short(rest)}"
    return answer_problem(language, kind, label, ordinal, markup, shown, mode)


def answers(label: str, ordinals: Iterable[int], shown: Iterable[int], mode: str = "placeholders") -> dict[str, Test]:
    """Tests of the German answers of a verb, by field."""

    def test(ordinal: int) -> Test:
        return lambda before, after: (
            before != after and not field_problem("de", VERBS, label, ordinal, after, shown, mode)
        )

    return {VERB_PREFIXES[ordinal] + "Answer": test(ordinal) for ordinal in ordinals}


def fronts(label: str, ordinals: Iterable[int], shown: Iterable[int]) -> dict[str, Test]:
    """Tests of the German fronts of a verb, by field."""

    def test(ordinal: int) -> Test:
        return lambda before, after: (
            before != after and not front_problem("de", VERBS, label, ordinal, after, shown, meaning_of(label))
        )

    return {VERB_PREFIXES[ordinal] + "Prompt": test(ordinal) for ordinal in ordinals}


def slot_fields(kind: str, label: str, suffix: str) -> list[str]:
    return [PREFIXES[kind][ordinal] + suffix for ordinal in INVENTORY[kind][label]]


def meaning_of(label: str) -> str:
    return next(row[2] for row in SOURCE if row[0].split(" (")[0] == label)


def renamed(kind: str) -> Change:
    """Only the changed meaning and the fronts that show it."""
    label = "dīcere" if kind == VERBS else "īnsula"
    old, new = meaning_of(label), RENAMED[label]
    # If the learner opened the note in the editor, the update may write the exported markup back.
    fields: dict[str, Test] = {"Principal Parts" if kind == VERBS else "Dictionary Form": same_text}
    prompts = {field: replaced(f"<br>{old}", f"<br>{new}") for field in slot_fields(kind, label, "Prompt")}
    return Change({label: {"Meaning": equals(new)} | fields | prompts})


def front_hidden(kind: str) -> Change:
    """Each front loses its meaning; a note without a meaning keeps its fronts."""
    fields: dict[str, dict[str, Test]] = {}
    for label in INVENTORY[kind]:
        fields[label] = {"Profile": altered}
        if meaning := meaning_of(label):
            tests = {field: replaced(f"<br>{meaning}", "") for field in slot_fields(kind, label, "Prompt")}
            fields[label] |= tests
    return Change(fields)


def withheld(mode: str) -> Change:
    """Answers and the form list lose their placeholders; fronts, slots and meanings stay."""
    fields: dict[str, dict[str, Test]] = {}

    def parts(label: str) -> Test:
        return lambda before, after: (
            before != after
            and "benötigt gesonderte Prüfung" not in after
            and spaced(" ".join(visible_lines(after))) == listed("de", VERBS, label, unblocked(VERBS, label), mode)
            and decisions(before) == decisions(after) != []
        )

    for label, ordinals in VERB_CARDS.items():
        fields[label] = {"Profile": altered} | answers(label, ordinals, unblocked(VERBS, label), mode)
        if mode == "neutral":  # the list is the same in both modes, and this case applies `hide` second
            fields[label]["Principal Parts"] = parts(label)
    return Change(fields)


def visible(markup: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"<span hidden.*?</span>", "", markup)))


def visible_lines(markup: str) -> list[str]:
    return visible(markup.replace("<br>", "\n")).split("\n")


def decisions(markup: str) -> list[Json]:
    """What every mode must keep of the hidden data: the status, the claims and the accepted analysis."""
    data = re.search(r'class="principal-part-review">(.*?)</span>', markup)
    entries = json.loads(html.unescape(data[1]))["roles"] if data else []
    return [
        {key: entry[key] for key in ("role", "status", "claims", "segmentation", "explanation")} for entry in entries
    ]


def front_returned() -> Change:
    """The fronts of dīcere show their meaning again."""
    added = f"<br>{meaning_of('dīcere')}"
    prompts = dict.fromkeys(
        slot_fields(VERBS, "dīcere", "Prompt"),
        lambda before, after: after == before + added,
    )
    return Change({"dīcere": {"Profile": altered} | prompts})


def ppp_added() -> Change:
    guards = dict.fromkeys(("CompletionPPPEnabled", "RecognitionPPPEnabled"), equals("1"))
    texts = answers("dūcere", [3, 8], range(4)) | fronts("dūcere", [3, 8], range(4))
    return Change({"dūcere": guards | texts}, cards={"dūcere": [3, 8]})


def content_only() -> Change:
    """Every offered text change of dūcere without its two new cards: `ductum` is now an accepted PPP."""
    texts = answers("dūcere", VERB_CARDS["dūcere"], range(4)) | fronts("dūcere", [0, 1, 2], range(4))
    want = listed("de", VERBS, "dūcere", range(4))

    def parts(_: str, after: str) -> bool:
        claims = [claim["status"] for entry in decisions(after) for claim in entry["claims"]]
        return spaced(" ".join(visible_lines(after))) == want and claims == ["accepted"]

    return Change({"dūcere": {"Principal Parts": parts} | texts})


def layout(kit: Path, kind: str, back: str) -> dict[str, Json]:
    entry = read(kit / "setup" / f"{LAYOUT_NAMES[kind]}-{back}.json")
    return {kind: {"backs": [template["back"] for template in entry["templates"]]}}


def style_v4(kit: Path) -> dict[str, Json]:
    css = read(kit / "setup/verb-inline.json")["css"]
    return {VERBS: {"css": css}, NOMINALS: {"css": css}}


CASES_WITH_STYLE = ("css-v2", "css-v3", "css-custom")


def expected(kit: Path, case: str, step: str) -> Change:
    """The allowed change of each step in the document, compared with the step before it."""
    steps: dict[tuple[str, str], Callable[[], Change]] = {
        ("journey", "verb-type"): lambda: Change(added_types={VERBS}),
        # The file names the deck, so the first import creates it.
        ("journey", "import-verbs"): lambda: Change(new_notes={VERBS: VERB_CARDS}, added_decks={"Latein", DECK}),
        ("journey", "nominal-type"): lambda: Change(added_types={NOMINALS}),
        ("journey", "import-nominal"): lambda: Change(new_notes={NOMINALS: NOMINAL_CARDS}),
        ("journey", "studied"): lambda: Change(
            {"dīcere": {"Personal Notes": lambda before, after: before == "" != after}},
            tags={"dīcere": (set(), {"privat"})},
            study=True,
            suspended=1,
        ),
        ("journey", "renamed-verbs"): lambda: renamed(VERBS),
        ("journey", "renamed-nominal"): lambda: renamed(NOMINALS),
        ("meaning", "front-verbs"): lambda: front_hidden(VERBS),
        ("meaning", "front-nominal"): lambda: front_hidden(NOMINALS),
        ("meaning", "backs-verbs"): lambda: Change(layout=layout(kit, VERBS, "disclosure")),
        ("meaning", "backs-nominal"): lambda: Change(layout=layout(kit, NOMINALS, "disclosure")),
        ("meaning", "backs-return"): lambda: Change(layout=layout(kit, VERBS, "inline")),
        ("meaning", "front-return"): front_returned,
        ("meaning", "restored"): Change,
        ("withheld", "neutral"): lambda: withheld("neutral"),
        ("withheld", "hide"): lambda: withheld("hide"),
        ("slots", "content"): content_only,
        ("slots", "restored"): Change,
        ("slots", "added"): ppp_added,
        ("authored", "import"): lambda: Change(new_notes={AUTHORED: {"īnsula": [0]}}),
        ("authored", "handoff"): lambda: Change(
            {"īnsula": {"Meaning": withdrawn}}, tags={"īnsula": ({DELEGATED}, set())}
        ),
        ("pipeline", "import"): lambda: Change(
            new_notes={GRAMMAR: {note_label(kit): [17]}}, deck=header(kit / "pipeline/cards.csv", "deck")
        ),
        ("pipeline", "omitted"): Change,
        ("pipeline", "handoff"): lambda: Change(
            {note_label(kit): {"Grammar17Answer": withdrawn}}, tags={note_label(kit): ({DELEGATED}, set())}
        ),
    }
    if case in CASES_WITH_STYLE:
        steps[case, "import"] = lambda: renamed(VERBS)
        steps[case, "styled"] = lambda: Change(layout=style_v4(kit))
    if case in GRADED and case != "journey":
        steps[case, "studied"] = lambda: Change(study=True)
    if (case, step) not in steps:
        known = sorted(name for key, name in steps if key == case)
        raise SystemExit(f"unknown step; {case} has {', '.join(known) or 'no steps'}")
    return steps[case, step]()


# Reviews in step `studied`: the display cases grade one card after the keyboard and one after the pointer.
GRADED = {"journey": 3, "authored": 1, "pipeline": 1, **dict.fromkeys(DISPLAY, 2)}


def note_label(kit: Path) -> str:
    (row,) = rows(kit / "pipeline/cards.csv")
    return row.get("Lemma") or row["LatinitasID"]


# Steps whose comparison starts from another snapshot than the previous one.
BASELINE = {("meaning", "restored"): "start", ("slots", "restored"): "start"}


def after(kit: Path, case: str, step: str) -> None:
    """Compare the closed collection with the previous step, then observe a pending update."""
    folder = kit / case
    log = folder / "steps.json"
    done: list[str] = read(log) if log.exists() else ["start"]
    change = expected(kit, case, step)
    if (case, step) in PLANS and not (folder / f"{step}-plan/bound.json").exists():
        raise SystemExit(f"run `plan {case} {step}` and import its file first")
    current = snapshot(folder, step)
    previous = folder / f"{BASELINE.get((case, step), done[-1])}.anki2"
    tables = native()["tables"]
    before, now = tables(previous), tables(current)
    problems = compare(before, now, note_types(previous), note_types(current), change)
    if step in ("verb-type", "nominal-type"):
        problems += type_problems(kit, current, step.removesuffix("-type"))
    if step in ("import-verbs", "import-nominal", "import") and change.new_notes:
        types = note_types(current)
        notes = named(now, types)
        problems += value_problems(imported_file(kit, case, step), notes) + content_problems(now, notes)
        if case in DELEGATED_CARDS:
            problems += delegated_problems(case, types, notes, now["cards"])
    if case in ("authored", "pipeline") and step == "import":
        origins = {tag for note in now["notes"] for tag in note["tags"].split()}
        if origins != {DELEGATED}:
            problems.append(f"the origin tags are {sorted(origins)}, not only {DELEGATED}")
    if step == "studied":
        old = {row["id"] for row in before["revlog"]}
        graded = [row["cid"] for row in now["revlog"] if row["id"] not in old]
        if len(graded) != GRADED[case] or len(set(graded)) != GRADED[case]:
            problems.append(
                f"{len(graded)} new reviews of {len(set(graded))} cards, expected {GRADED[case]}, one per card"
            )

    def report(result: str) -> None:
        entry = {
            "case": case,
            "step": step,
            "against": previous.name,
            "problems": problems,
            "result": result,
            "counts": {k: len(v) for k, v in now.items()},
            "sha256": {p.name: digest(p) for p in (previous, current)},
        }
        write(folder / f"{step}-report.json", entry)

    if (case, step) in PLANS:
        report("INCOMPLETE")  # the comparison is kept, whatever the commands of the program do
        try:
            problems += observe(folder, step, current)
        except SystemExit as stopped:
            problems.append(str(stopped))
    report("FAIL" if problems else "PASS")
    write(log, [*done, step])
    conclude(f"{case} {step}", problems)


def imported_file(kit: Path, case: str, step: str) -> Path:
    files = {
        "import-verbs": "exports/verbs-only.csv",
        "import-nominal": "exports/A.nominal.csv",
        "authored": "authored/csv/vocab.csv",
        "pipeline": "pipeline/cards.csv",
    }
    return kit / files.get(step, files.get(case, ""))


def type_problems(kit: Path, path: Path, name: str) -> list[str]:
    """Compare a note type built by hand with the printed setup, character by character."""
    want, actual = read(kit / "setup" / f"{name}-inline.json"), note_types(path)[LAYOUTS[name]]
    problems = []
    if actual["fields"] != want["fields"]:
        problems.append("field names or order differ")
    if actual["css"].strip() != want["css"].strip():
        problems.append("the styling differs")
    texts = [{key: entry[key] for key in ("name", "front", "back")} for entry in want["templates"]]
    for index, (left, right) in enumerate(zip(actual["templates"], texts, strict=False)):
        problems += [f"card type {index}: {key} differs" for key in right if left[key] != right[key]]
    if len(actual["templates"]) != len(texts):
        problems.append(f"{len(actual['templates'])} card types, expected {len(texts)}")
    return problems


def value_problems(file: Path, notes: dict[int, Json]) -> list[str]:
    """After a first import every column must be on its note, and Personal Notes must be empty."""
    by_id = {entry["values"].get("LatinitasID"): entry for entry in notes.values()}
    problems = []
    for row in rows(file):
        entry = by_id.get(row["LatinitasID"])
        if entry is None:
            problems.append(f"{row['LatinitasID']} is missing")
            continue
        wrong = [key for key, value in row.items() if key != "Tags" and entry["values"].get(key) != value]
        if set(entry["row"]["tags"].split()) != set(row["Tags"].split()) or entry["values"]["Personal Notes"]:
            wrong.append("tags or Personal Notes")
        problems += [f"{entry['label']}: {name} differs from the file" for name in wrong]
    return problems


def content_problems(tables: Tables, notes: dict[int, Json]) -> list[str]:
    """The German deck notes and cards against the handwritten tables."""
    problems = []
    for entry in notes.values():
        if (kind := entry["type"]) in PREFIXES:
            label, values = entry["label"], entry["values"]
            if label not in FORMS[kind]:
                problems.append(f"{label}: {kind} must not have this note")
                continue
            if kind == NOMINALS and values["Word Class"] != WORD_CLASS[label]:
                problems.append(f"{label}: Word Class is {values['Word Class']!r}, want {WORD_CLASS[label]!r}")
            field = "Principal Parts" if kind == VERBS else "Dictionary Form"
            text, want = (
                spaced(" ".join(visible_lines(values[field]))),
                listed("de", kind, label, unblocked(kind, label)),
            )
            if text != want:
                problems.append(f"{label}: {field} says {text!r}, want {want!r}")
            if values["Meaning"] != meaning_of(label):
                problems.append(f"{label}: Meaning is {values['Meaning']!r}, want {meaning_of(label)!r}")
    for card in tables["cards"]:
        entry, ordinal = notes[card["nid"]], card["ord"]
        if (kind := entry["type"]) in PREFIXES and (label := entry["label"]) in FORMS[kind]:
            if ordinal not in INVENTORY[kind][label]:
                problems.append(f"{label} {ordinal}: the note must not have this card")
                continue
            shown = unblocked(kind, label)
            front, answer = (entry["values"][PREFIXES[kind][ordinal] + part] for part in ("Prompt", "Answer"))
            found = [
                front_problem("de", kind, label, ordinal, front, shown, meaning_of(label)),
                field_problem("de", kind, label, ordinal, answer, shown),
            ]
            problems += [f"{label} {ordinal}: {problem}" for problem in found if problem]
    return problems


def filled(template: str, values: dict[str, str], front: str = "") -> str:
    """A card side as Anki fills it, for the plain field and condition marks that these note types use."""
    text = template.replace("{{FrontSide}}", front)
    text = re.sub(r"{{#([^}]+)}}(.*?){{/\1}}", lambda m: m[2] if values.get(m[1]) else "", text, flags=re.DOTALL)
    return re.sub(r"{{([^}]+)}}", lambda m: values.get(m[1], m[0]), text)


def delegated_problems(case: str, types: dict[str, Json], notes: dict[int, Json], cards: list[Json]) -> list[str]:
    """The card of a synthetic agent: its exact texts, and no claim of human review in any field or template."""
    problems = []
    for card in cards:
        entry = notes[card["nid"]]
        template = types[entry["type"]]["templates"][card["ord"]]
        front = filled(template["front"], entry["values"])
        back = filled(template["back"], entry["values"], front)
        for side, markup, want in zip(("front", "back"), (front, back), DELEGATED_CARDS[case], strict=True):
            plain = html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</div>|<br>", "\n", markup)))
            lines = [line.strip() for line in plain.split("\n") if line.strip()]
            if lines != want:
                problems.append(f"the {side} shows {lines}, want {want}")
        if (answer := {"authored": "Insel", "pipeline": "puellam"}[case]) in html.unescape(front):
            problems.append(f"the front contains the answer {answer}")
        texts = {**entry["values"], "front template": template["front"], "back template": template["back"]}
        problems += [
            f"{name} claims a review: {claim}"
            for name, text in texts.items()
            if (claim := claimed("mensch|human|geprüft|reviewed", text))
        ]
    return problems


# --- Managed updates through the public commands ------------------------------

# (case, step) -> note type, proposed file, selected notes (None: all), selected kind of operation
PLANS: dict[tuple[str, str], tuple[str, str, str | None, str]] = {
    ("journey", "renamed-verbs"): (VERBS, "B", "dīcere", "field"),
    ("journey", "renamed-nominal"): (NOMINALS, "B", "īnsula", "field"),
    ("meaning", "front-verbs"): (VERBS, "front-hide", None, "field"),
    ("meaning", "front-nominal"): (NOMINALS, "front-hide", None, "field"),
    ("meaning", "old-plan"): (VERBS, "A", "dīcere", "field"),
    ("meaning", "front-return"): (VERBS, "A", "dīcere", "field"),
    ("withheld", "neutral"): (VERBS, "neutral", None, "field"),
    ("withheld", "hide"): (VERBS, "hide", None, "field"),
    ("slots", "content"): (VERBS, "ppp", "dūcere", "field"),
    ("slots", "added"): (VERBS, "ppp", "dūcere", "add"),
    ("slots", "stale"): (VERBS, "ppp", "dūcere", "add"),
    **{(case, "import"): (VERBS, "B", "dīcere", "field") for case in CASES_WITH_STYLE},
}
PENDING = ("old-plan", "stale")  # approved, but emitted only to see the refusal


def binding(work: Path, kind: str, file: Path, collection: Path) -> None:
    """The operator's statement about the destination and the whole set of its notes."""
    key = SINGLE_LEXEME_OBJECT_KEY if kind == VERBS else NOMINAL_OBJECT_KEY
    members = [[row["LatinitasID"], "", html.unescape(row["Source ID"]), key] for row in rows(file)]
    selection = {
        "destination": "disposable-kit",
        "profile": "kit",
        "note_type_id": str(note_types(collection)[kind]["id"]),
        "managed_set": {"scope": "", "members": members},
    }
    write(work / "selection.json", selection)


def capture(work: Path, collection: Path, name: str) -> Json:
    taken = json.loads(cli(work, "managed", "capture", collection, *CAPTURE))
    write(work / name, taken)
    return dict(taken)


def source_tags(row_tags: Iterable[str]) -> list[str]:
    return sorted(set(row_tags) & {"Verb", "Substantiv", "Adjektiv"})


def journal(folder: Path, kind: str, snap: Json) -> Path:
    """One journal per note type and set of backs, adopted at its first use."""
    backs = hashlib.sha256(json.dumps(snap["schema"], sort_keys=True).encode()).hexdigest()[:8]
    path = folder / f"journal-{'verbs' if kind == VERBS else 'nominals'}-{backs}.json"
    if path.exists():
        return path
    owners = {}
    for note in snap["notes"]:
        keep = sorted(set(note["tags"]) - set(source_tags(note["tags"])) - {"latinitas"})
        owners[note["identity"]] = {
            "source_tags": source_tags(note["tags"]),
            "configured_tags": ["latinitas"],
            "keep_tags": keep,
            "keep_fields": [],
        }
    write(folder / "ownership.json", owners)
    write(folder / "adopted-snapshot.json", snap)
    review = ("--review", "synthetic review of every listed note", "--state", path)
    cli(folder, "managed", "adopt", "adopted-snapshot.json", "--ownership", "ownership.json", *review)
    return path


def plan(kit: Path, case: str, step: str) -> None:
    """Capture, adopt if needed, plan and approve; then write the file for the import dialog."""
    if (case, step) not in PLANS:
        raise SystemExit(f"no managed update; known: {sorted(PLANS)}")
    kind, name, label, operation = PLANS[case, step]
    folder, out = kit / case, kit / "exports"
    file = out / (f"{name}.csv" if kind == VERBS else f"{name}.nominal.csv")
    settings = out / f"{name}-profile.json"
    work = folder / f"{step}-plan"
    work.mkdir()
    collection = snapshot(work.parent, f"{step}-before")
    binding(work, kind, file, collection)
    snap = capture(work, collection, "snapshot.json")
    state = journal(folder, kind, snap)
    values = {row["LatinitasID"]: row for row in rows(file)}
    proposals = []
    for note in snap["notes"]:
        row = values[note["identity"]]
        contributions = {"source_tags": source_tags(row["Tags"].split()), "configured_tags": ["latinitas"]}
        fields = {field: row[field] for field in note["fields"]}
        proposals.append({"identity": note["identity"], "fields": fields, "contributions": contributions})
    bound = {key: snap[key] for key in BINDING}
    profile = read(settings if settings.exists() else out / "profile.json")
    request = {"binding": bound, "snapshot": snap, "baseline": read(state), "effective_profile": profile}
    write(work / "request.json", request | {"proposals": proposals})
    made = json.loads(cli(work, "managed", "plan", "request.json"))
    write(work / "plan.json", made)
    labels = {row["LatinitasID"]: visible(row["Lemma"]) for row in values.values()}
    chosen = [
        op["id"]
        for note in made["notes"]
        for op in note["operations"]
        if op["kind"] == operation and label in (None, labels[note["identity"]])
    ]
    options = [part for op in chosen for part in ("--operation", op)]
    review = ("--review", f"synthetic approval of {step}")
    write(work / "approval.json", json.loads(cli(work, "managed", "approve", "plan.json", *options, *review)))
    handoff = {
        "binding": bound,
        "snapshot": snap,
        "plan": made,
        "approval": read(work / "approval.json"),
        "backup": str(collection),
        "recovery": "close Anki and copy the backup over collection.anki2",
        "note_type": kind,
        "deck": DECK,
    }
    write(work / "handoff.json", handoff)
    write(work / "bound.json", {"binding": bound, "journal": str(state), "operations": chosen})
    if step not in PENDING:
        cli(work, "managed", "emit", "handoff.json", "--state", state, "--output", "updates.csv")
        print(f"{len(chosen)} approved operations. Import {work / 'updates.csv'} in Anki.")
    else:
        print(f"{len(chosen)} approved operations, not emitted. Continue with the document.")


def observe(folder: Path, step: str, collection: Path) -> list[str]:
    work = folder / f"{step}-plan"
    bound = read(work / "bound.json")
    request = {
        "binding": bound["binding"],
        "snapshot": capture(work, collection, "after.json"),
        "plan_id": read(work / "plan.json")["plan_id"],
        "report": f"Anki Desktop import dialog: {step}",
    }
    write(work / "observation.json", request)
    options = ("--state", bound["journal"], "--interval-confirmed")
    seen = json.loads(cli(work, "managed", "observe", "observation.json", *options))
    write(work / "observed.json", seen)
    if sorted(seen["observed"]) == sorted(bound["operations"]) and not seen["unresolved"]:
        return []
    return [f"managed observe confirms {len(seen['observed'])} of {len(bound['operations'])}: {seen['unresolved']}"]


# (case, step) -> the plan that must stop, and what each message must name
REFUSALS = {
    ("meaning", "front-changed"): ("front-verbs", ("Managed error", "template")),
    ("meaning", "old-plan"): ("old-plan", ("Managed error", "inline-1", "disclosure-de-1")),
    ("slots", "stale"): ("stale", ("Managed error", "stale")),
}


def refuse(kit: Path, case: str, step: str) -> None:
    """Show that a changed collection stops an earlier plan, or an incompatible one any capture."""
    folder = kit / case
    if (case, step) not in REFUSALS:
        raise SystemExit(f"known refusals: {', '.join(' '.join(key) for key in REFUSALS)}")
    name, parts = REFUSALS[case, step]
    work = folder / f"{name}-plan"
    if not (work / "bound.json").exists():
        raise SystemExit(f"run `plan {case} {name}` first")
    current = snapshot(folder, f"{step}-changed")
    messages = {}
    if step == "front-changed":
        messages["capture"] = cli(work, "managed", "capture", current, *CAPTURE, refused=True)
    else:
        snap = capture(work, current, "changed.json")
        state = Path(read(work / "bound.json")["journal"])
        held = state.read_bytes()
        bound = {key: snap[key] for key in BINDING}
        write(work / "changed-handoff.json", read(work / "handoff.json") | {"snapshot": snap, "binding": bound})
        emit = ("managed", "emit", "changed-handoff.json", "--state", state, "--output", "refused.csv")
        messages["emit"] = cli(work, *emit, refused=True)
        if step == "old-plan":
            request = read(work / "request.json") | {"snapshot": snap, "binding": bound}
            write(work / "changed-request.json", request)
            messages["plan"] = cli(work, "managed", "plan", "changed-request.json", refused=True)
        if (work / "refused.csv").exists() or state.read_bytes() != held:
            raise SystemExit("FAIL: a refused command wrote a file or changed the journal")
    write(folder / f"{step}-refusal.json", messages)
    for command, message in messages.items():
        if missing := [part for part in parts if part not in message]:
            raise SystemExit(f"FAIL: `managed {command}` stopped for another reason, without {missing}:\n{message}")
    print("PASS: refused, nothing written. Judge whether each message names the next step:")
    print(json.dumps(messages, indent=2, ensure_ascii=False))


# --- Delegated review: revocation -----------------------------------------------


def revoke(kit: Path, case: str) -> None:
    """End the mandate and show the manual action; Anki is not involved."""
    folder = kit / case
    identity = (folder / "mandate.txt").read_text(encoding="utf-8").strip()
    who = ("--revoked-by", "Synthetic person", "--reason", "Synthetic revocation", "--json")
    where = ("--input", "notes.jsonl") if case == "authored" else ("--profile", "input/pipeline.json")
    cli(folder, "delegation", "revoke", identity, *who, *where)
    if case == "authored":
        target = ("notes.jsonl", "--namespace", "kit", "--delegated")
        (folder / "csv-after").mkdir()
        shown = json.loads(cli(folder, "authored", "preview", *target, "--json"))
        cards, actions = shown["cards"], shown["manual_actions"]
        cli(folder, "authored", "export", *target, "--output-dir", "csv-after", "--deck", DECK, "--json")
        written = [p for p in (folder / "csv-after").glob("*.csv") if rows(p)]
    else:
        cards = json.loads(cli(folder, "pipeline", "preview", "--run", "run", "--json"))["cards"]
        actions = json.loads(cli(folder, "pipeline", "handoff", "--run", "run", "--json"))["ineligible"]
        receipt = read(folder / "export.json")["receipt_id"]
        options = ("--output", "after.csv", "--reconcile-receipt", receipt, "--json")
        cli(folder, "pipeline", "export", "--run", "run", *options)
        written = [p for p in (folder / "after.csv",) if p.exists() and rows(p)]
    write(folder / "revocation.json", {"cards": cards, "manual_actions": actions})
    problems = []
    states = [(card["state"], card["reason"]) for card in cards]
    if states != [("withheld", "mandate_revoked")]:
        problems.append(f"card states are {states}")
    if any(card["origin"] not in (None, "agent-delegated") for card in cards):
        problems.append(f"an origin was invented: {[card['origin'] for card in cards]}")
    named_cards = [(action["note_id"], action["card_key"], action["reason"]) for action in actions]
    if named_cards != [(card["note_id"], card["card_key"], "mandate_revoked") for card in cards]:
        problems.append(f"the manual actions name {named_cards}")
    if any("No action has been applied" not in action["required_action"] for action in actions):
        problems.append("a manual action does not say that nothing was applied")
    if written:
        problems.append(f"the card was exported again: {written}")
    conclude(f"{case} revoked", problems)


# --- The nine automatic cards of T-298 ------------------------------------------


# `ungeprüft` and `unreviewed` claim nothing.
HUMAN_CLAIM = r"mensch|human|von\s*hand|(?<!un)geprüft|(?<!un)reviewed"


def leaked(form: str, front: str) -> bool:
    """Whether a front contains the form, also in capitals, in an attribute, or split by markup, hyphens or spaces."""
    text = unicodedata.normalize("NFC", html.unescape(f"{front} {re.sub(r'<[^>]+>', ' ', front)}"))
    split = r"[\W_]*".join(map(re.escape, form))
    return re.search(rf"\b{split}\b", text, re.IGNORECASE) is not None


def learning_lines(markup: str) -> list[str]:
    """The lines of a card side without its acceptance panel, but with any text after the panel."""
    text = re.sub(r'<section class="acceptance-panel".*?</section>', "", markup, flags=re.DOTALL)
    return [line.strip() for line in visible_lines(text) if line.strip()]


def origins_in_data(text: str) -> object:
    """Card key and origin of each card in Acceptance Data, or the text itself if it has another shape."""
    try:
        return [(card["card_key"], card["acceptance"]) for card in json.loads(text)["cards"]]
    except (ValueError, KeyError, TypeError):
        return text


def nine(kit: Path, files: list[Path]) -> None:
    """Check the collection after the import of the nine cards against the imported files."""
    current = snapshot(kit / "nine", f"imported-{datetime.now(UTC):%H%M%S}")
    types, tables = note_types(current), native()["tables"](current)
    notes = named(tables, types)
    kind, automatic = header(files[0], "notetype"), "latinitas::acceptance::automatic"
    imported = [row for file in files for row in rows(file)]
    problems = [problem for file in files for problem in value_problems(file, notes)]
    if len(imported) != 9 or len(notes) != 9 or len(tables["cards"]) != 9 or tables["revlog"]:
        problems.append(f"{len(imported)} rows, {len(notes)} notes, {len(tables['cards'])} cards; expected 9 each")
    if types != note_types(kit / "nine/start.anki2"):
        problems.append("a note type differs from the start: fields, card types, styling or settings")
    for entry in notes.values():
        origins = [tag for tag in entry["row"]["tags"].split() if tag.casefold().startswith("latinitas::acceptance::")]
        if origins != [automatic]:
            problems.append(f"{entry['label']}: the origin tags are {origins}, not only {automatic}")
        problems += [
            f"{entry['label']}: {name} claims a human review: {claim}"
            for name, text in entry["values"].items()
            if (claim := claimed(HUMAN_CLAIM, text.replace("Automatisch geprüft", "")))
        ]
    found = {}
    deck = header(files[0], "deck")
    for card in tables["cards"]:
        entry = notes[card["nid"]]
        if entry["type"] != kind:
            problems.append(f"{entry['label']}: the card belongs to the note type {entry['type']}")
            continue
        template = types[kind]["templates"][card["ord"]]
        front = filled(template["front"], entry["values"])
        answer = filled(template["back"], entry["values"], front)
        asks = learning_lines(front)
        lines = learning_lines(answer)
        form = lines[0] if lines else ""
        found[form] = template["name"]
        if form in NINE:
            recipe, cue, features = NINE[form]
            if asks != (want := [PRODUCTION + cue, features]):
                problems.append(f"{form}: the front says {asks}, want {want}")
            if lines != [form]:
                problems.append(f"{form}: the answer says {lines}, want only the form")
            origin = origins_in_data(entry["values"]["Acceptance Data"])
            if origin != [(f"{recipe}:standalone", "automatic")]:
                problems.append(f"{form}: Acceptance Data names {origin!r}, not one automatic card of {recipe}")
        if leaked(form, front):
            problems.append(f"{entry['label']}: the front contains the answer {form}")
        if "acceptance-panel" in front or "Automatisch geprüft" in front:
            problems.append(f"{entry['label']}: the front contains the acceptance panel")
        if (status := re.findall(r"<small[^>]*>(.*?)</small>", answer)) != ["Automatisch geprüft"]:
            problems.append(f"{entry['label']}: the panel says {status}, not only Automatisch geprüft")
        if any(card[column] for column in NEW_CARD):
            problems.append(f"{entry['label']}: the card is not new")
        if deck_names(tables).get(card["did"]) != deck:
            problems.append(f"{entry['label']}: the card is not in the deck {deck}")
    recipes = {form: recipe for form, (recipe, _, _) in NINE.items()}
    if found != recipes:
        problems.append(f"answers and recipes are {found}, expected {recipes}")
    report = {"files": {str(f): digest(f) for f in files}, "problems": problems, "collection": digest(current)}
    write(kit / "nine/report.json", report)
    conclude("nine automatic cards", problems)


# --- Anki Desktop: import dialog and rendered cards -----------------------------


def drive(kit: Path, case: str, file: Path, port: int) -> None:
    """Choose Update and Note type in the open import dialog, check every mapping, and import."""
    folder = kit / case

    def browser(*args: str) -> Any:
        command = ["agent-browser", "--session", "native-kit", "--cdp", str(port), "--json", *args]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode or not json.loads(result.stdout)["success"]:
            raise SystemExit(f"{' '.join(args)}: {result.stdout}{result.stderr}")
        return json.loads(result.stdout)["data"]

    def boxes() -> list[str]:
        script = "[...document.querySelectorAll('[role=combobox]')].map(e => e.innerText.trim())"
        return list(browser("eval", script)["result"])

    tab = next(t for t in browser("tab", "list")["tabs"] if t["title"] == "csv import")
    browser("tab", tab["tabId"])
    kind, columns = header(file, "notetype"), header(file, "columns").split(",")
    fields = note_types(folder / "start.anki2").get(kind, {}).get("fields")
    if fields is None:  # built by hand in this case
        fields = read(kit / "setup" / f"{LAYOUT_NAMES[kind]}-inline.json")["fields"]
    for index, value in ((3, "Update"), (4, "Note Type")):
        script = f"document.querySelectorAll('[role=combobox]')[{index}].scrollIntoView({{block:'center'}})"
        browser("eval", script)
        browser("find", "nth", str(index), "[role=combobox]", "click")
        browser("find", "role", "option", "click", "--name", value, "--exact")
    want = ["Comma", kind, header(file, "deck"), "Update", "Note Type"]
    want += [f"{columns.index(f) + 1}: {f}" if f in columns else "(Nothing)" for f in fields]
    want += [f"{columns.index('Tags') + 1}: Tags"]
    actual = boxes()
    stamp = file.stem if file.stem != "updates" else file.parent.name
    write(folder / f"{stamp}-dialog.json", {"expected": want, "actual": actual})
    if actual != want:
        wrong = [pair for pair in zip(want, actual, strict=False) if pair[0] != pair[1]]
        raise SystemExit(f"FAIL: the dialog differs, nothing imported: {wrong or (len(want), len(actual))}")
    browser("screenshot", str(folder / f"{stamp}-dialog.png"))
    browser("find", "role", "button", "click", "--name", "Import", "--exact")
    browser("wait", "--text", "Overview")
    write(folder / f"{stamp}-result.json", browser("eval", "document.body.innerText")["result"])
    time.sleep(0.5)
    browser("screenshot", str(folder / f"{stamp}-result.png"))
    print(f"Imported {file}. Close Anki, then run the check of this step.")


# (case, step) -> note type, printed setup, texts to replace; None builds the whole note type.
LAYOUT_STEPS: dict[tuple[str, str], tuple[tuple[str, str, tuple[str, ...] | None], ...]] = {
    ("journey", "verb-type"): ((VERBS, "verb-inline", None),),
    ("journey", "nominal-type"): ((NOMINALS, "nominal-inline", None),),
    ("meaning", "backs-verbs"): ((VERBS, "verb-disclosure", ("back",)),),
    ("meaning", "backs-nominal"): ((NOMINALS, "nominal-disclosure", ("back",)),),
    ("meaning", "backs-return"): ((VERBS, "verb-inline", ("back",)),),
    **{
        (case, "styled"): ((VERBS, "verb-inline", ("css",)), (NOMINALS, "nominal-inline", ("css",)))
        for case in CASES_WITH_STYLE
    },
}


def layout_dialogs(kit: Path, case: str, step: str) -> None:
    """Enter the printed setup in Anki's Manage Note Types, Fields and Cards dialogs, and save it.

    It presses the buttons and fills the input fields of those dialogs, as a person would. A front
    that a learner changed stands in for step `front-changed`.
    """
    import aqt
    from aqt.clayout import CardLayout
    from aqt.fields import FieldDialog
    from aqt.models import AddModel, Models
    from aqt.qt import QApplication, QDialog, QMessageBox, QPushButton, QTimer, sip
    from aqt.utils import GetTextDialog

    own_front = (case, step) == ("meaning", "front-changed")
    if (case, step) not in LAYOUT_STEPS and not own_front:
        raise SystemExit(f"no layout step; known: {sorted(LAYOUT_STEPS)} and meaning front-changed")
    failure: list[str] = []

    def press(widget: Any, label: str) -> None:
        button = next(b for b in widget.findChildren(QPushButton) if b.text().replace("&", "").strip(". …") == label)
        QTimer.singleShot(0, button.click)  # the click may open a dialog that blocks until it is closed

    def opened(kind: type) -> Any:
        """Wait for a dialog; confirm the question whether a full sync may be needed."""
        for _ in range(200):
            for widget in QApplication.topLevelWidgets():
                if isinstance(widget, QMessageBox) and widget.isVisible():
                    widget.button(QMessageBox.StandardButton.Yes).click()
                elif isinstance(widget, kind) and widget.isVisible():
                    yield 30
                    return widget
            yield 50
        raise RuntimeError(f"{kind.__name__} did not open")

    def closed(widget: QDialog) -> Any:
        for _ in range(200):
            if sip.isdeleted(widget) or not widget.isVisible():
                yield 30
                return
            yield 50
        raise RuntimeError(f"{type(widget).__name__} did not close")

    def enter(text: str) -> Any:
        prompt = yield from opened(GetTextDialog)
        prompt.l.setText(text)
        press(prompt, "OK")
        yield from closed(prompt)

    def fields(models: Any, names: list[str]) -> Any:
        press(models, "Fields")
        dialog = yield from opened(FieldDialog)
        for index, name in enumerate(names):
            if index < 2:  # Front and Back of the new basic note type
                dialog.form.fieldList.setCurrentRow(index)
            QTimer.singleShot(0, (dialog.form.fieldRename if index < 2 else dialog.form.fieldAdd).click)
            yield from enter(name)
        dialog.grab().save(str(kit / case / f"{step}-fields.png"))
        press(dialog, "Save")
        yield from closed(dialog)

    def cards(models: Any, texts: Json, parts: tuple[str, ...] | None) -> Any:
        press(models, "Cards")
        dialog = yield from opened(CardLayout)
        entries = texts["templates"]
        for index, entry in enumerate(entries if parts is None else ()):
            if index:
                QTimer.singleShot(0, dialog.onAddCard)  # Options > Add Card Type
                yield 150
            QTimer.singleShot(0, dialog.onRename)  # Options > Rename Card Type
            yield from enter(entry["name"])
        editor, buttons = dialog.tform.edit_area, dialog.tform
        for index, entry in enumerate(entries):
            dialog.topAreaForm.templatesBox.setCurrentIndex(index)
            for part, button in (("front", buttons.front_button), ("back", buttons.back_button)):
                if parts is None or part in parts:
                    button.click()
                    editor.selectAll()
                    editor.insertPlainText(entry[part])
                    yield 30
        if parts is None or "css" in parts:
            buttons.style_button.click()
            editor.selectAll()
            editor.insertPlainText(texts["css"])
        yield 600
        dialog.grab().save(str(kit / case / f"{step}-cards.png"))
        press(dialog, "Save")
        yield from closed(dialog)

    def script() -> Any:
        aqt.mw.onNoteTypes()
        models = yield from opened(Models)
        yield 500
        jobs = LAYOUT_STEPS.get((case, step), ((VERBS, "verb-inline", ("front",)),))
        for kind, name, parts in jobs:
            texts = read(kit / "setup" / f"{name}.json")
            if own_front:
                entry = texts["templates"][0]
                texts["templates"] = [{**entry, "front": entry["front"] + "<p>Eigener Zusatz</p>"}]
            if parts is None:
                press(models, "Add")
                adding = yield from opened(AddModel)  # its first entry is Add: Basic
                press(adding, "OK")
                yield from enter(kind)
                yield 500
            row = next(i for i, entry in enumerate(models.models) if entry.name == kind)
            models.form.modelsList.setCurrentRow(row)
            if parts is None:
                yield from fields(models, texts["fields"])
            yield from cards(models, texts, parts)
        models.close()
        yield 300

    def run(steps: Any) -> None:
        try:
            delay = next(steps)
        except StopIteration:
            aqt.mw.unloadProfileAndExit()
        except Exception as error:
            failure.append(f"{type(error).__name__}: {error}")
            aqt.mw.app.exit(1)
        else:
            QTimer.singleShot(delay, lambda: run(steps))

    aqt.gui_hooks.profile_did_open.append(lambda: QTimer.singleShot(1000, lambda: run(script())))
    sys.argv = ["anki", "-b", str(kit / case / "base"), "-p", "Kit", "-l", "en_US"]
    aqt.run()
    if failure:
        raise SystemExit(f"FAIL: {failure[0]}. The note type may be incomplete.")
    print(f"Saved in the dialogs of Anki: {case} {step}. Run the check of this step.")


def render(kit: Path, case: str, dark: bool) -> None:
    """Show each card of a display case in Anki's reviewer, keep pictures and check the text.

    Nothing is graded: the cards are shown directly, not taken from the study queue.
    """
    import aqt
    from aqt.qt import QTimer
    from aqt.theme import Theme

    folder, theme = kit / case, "dark" if dark else "light"
    target = folder / theme
    for attempt in range(2, 100):
        if not target.exists():
            break
        target = folder / f"{theme}-{attempt}"
    target.mkdir()
    seen: list[Json] = []
    script = (
        "({html: document.getElementById('qa').innerHTML, text: document.getElementById('qa').innerText,"
        " night: document.body.classList.contains('nightMode'),"
        " open: [...document.querySelectorAll('#qa details')].map(d => d.open)})"
    )

    def begin() -> None:
        window = aqt.mw
        window.set_theme(Theme.DARK if dark else Theme.LIGHT)
        window.resize(900, 760)
        ids = list(window.col.db.list("select id from cards order by nid,ord"))
        window.col.decks.select(window.col.decks.id_for_name(DECK))
        window.moveToState("review")

        def show(index: int) -> None:
            if index == len(ids):
                write(target / "cards.json", seen)
                window.unloadProfileAndExit()
                return
            card = window.col.get_card(ids[index])
            card.start_timer()
            window.reviewer.card = card
            lemma = dict(card.note().items()).get("Lemma", f"note {card.nid}")
            entry: Json = {"lemma": lemma, "type": card.note_type()["name"], "ordinal": card.ord}
            window.reviewer._showQuestion()
            keep(entry, "front", lambda: answer(entry, index))

        def answer(entry: Json, index: int) -> None:
            window.reviewer._showAnswer()
            keep(entry, "back", lambda: finish(entry, index))

        def keep(entry: Json, side: str, then: Callable[[], None], last: str = "", tries: int = 60) -> None:
            """Wait until the page shows this side unchanged for two readings, at most nine seconds."""

            def store(result: Json) -> None:
                current = "back" if 'class="latinitas-answer"' in result["html"] else "front"
                shown = current == side and result["text"].strip()
                if tries and not (shown and result["html"] == last):
                    keep(entry, side, then, result["html"], tries - 1)
                    return
                kind = entry["type"].removeprefix("Latinitas ").split()[0]
                name = f"{entry['lemma'].replace('|', '')}-{kind}-{entry['ordinal']}-{side}.png"
                window.grab().save(str(target / name))
                markup = re.sub(r"<style>.*?</style>", "", result["html"], flags=re.DOTALL)
                entry[side] = result | {"html": markup, "picture": name}
                then()

            QTimer.singleShot(150, lambda: window.web.evalWithCallback(script, store))

        def finish(entry: Json, index: int) -> None:
            seen.append(entry)
            show(index + 1)

        QTimer.singleShot(800, lambda: show(0))

    aqt.gui_hooks.profile_did_open.append(lambda: QTimer.singleShot(1000, begin))
    sys.argv = ["anki", "-b", str(folder / "base"), "-p", "Kit", "-l", "en_US"]
    aqt.run()
    problems = display_problems(case, dark, read(target / "cards.json"))
    write(target / "report.json", {"case": case, "theme": theme, "cards": len(seen), "problems": problems})
    conclude(f"{case} {theme}, {len(seen)} cards", problems)


# From sections 5 to 8 of the contract and its example files; the rest is the text of v0.5.0, which stays "as today".
# Only the heading of the nominal comparison has no such source: it is the program's own wording since T-209.
ROLE_LABELS = {
    "de": {
        VERBS: ("Präsens, 1. Person Singular", "Infinitiv", "Perfekt, 1. Person Singular"),
        "ppp": "Partizip Perfekt Passiv (PPP)",
        "deponent": (
            "Präsens, 1. Person Singular (Deponens, passive Form)",
            "Infinitiv (Deponens)",
            "Perfekt, 1. Person Singular (zusammengesetzt mit sum)",
        ),
        "semi": (
            "Präsens, 1. Person Singular (Semideponens)",
            "Infinitiv (Semideponens)",
            "Perfekt, 1. Person Singular (zusammengesetzt mit sum)",
        ),
        NOMINALS: (
            *("Nominativ Singular", "Genitiv Singular", "Genus", "Nominativ Plural", "Genitiv Plural"),
            *("maskulin", "feminin", "neutrum", "maskulin/feminin", "alle Genera"),
        ),
        "neutral": "Analyse zurückgehalten; einzelne Belege prüfen.",
        "placeholder": "Weitere Stämme: Analyse zurückgehalten.",
        "review": "— (sprachliche Prüfung erforderlich)",
        "marker": "sprachliche Prüfung erforderlich; Zielform zurückgehalten",
        "withheld": "— (Zurückgehalten) · Sprachliche Prüfung erforderlich; Zielform zurückgehalten. "
        "Einzelne Rollenbelege ausdrücklich prüfen.",
        "absent": "— (Nicht vorhanden) · Nicht vorhanden; Quelle oder Rollenprofil prüfen.",
        "source": "Quellform im bestätigten Rollenprofil; Analyse benötigt gesonderte Prüfung.",
        "related": "Verwandte Stämme: Infinitiv: laudā- | -re",
        "heading": {VERBS: "Stammformen vergleichen", NOMINALS: "Formen vergleichen"},
        "analysis": "laudā- | -re · laudā- ist der Präsensstamm, -re die Endung des Infinitivs.",
        "meaning": "Bedeutung",
    },
    "en": {
        VERBS: ("Present, 1st person singular", "Present infinitive", "Perfect, 1st person singular"),
        "ppp": "Perfect passive participle (PPP)",
        "deponent": (
            "Present, 1st person singular (deponent, passive form)",
            "Present infinitive (deponent)",
            "Perfect, 1st person singular (compound with sum)",
        ),
        "semi": (
            "Present, 1st person singular (semi-deponent)",
            "Present infinitive (semi-deponent)",
            "Perfect, 1st person singular (compound with sum)",
        ),
        NOMINALS: (
            *("Nominative singular", "Genitive singular", "Gender", "Nominative plural", "Genitive plural"),
            *("masculine", "feminine", "neuter", "masculine/feminine", "all genders"),
        ),
        "neutral": "Analysis withheld; check the individual evidence.",
        "placeholder": "Other stems: analysis withheld.",
        "review": "— (linguistic review required)",
        "marker": "linguistic review required; target withheld",
        "withheld": "— (Withheld) · Linguistic review required; target withheld. "
        "Explicitly check each role's evidence.",
        "absent": "— (Not present) · Not present; check the source or role profile.",
        "source": "Source form in the confirmed role profile; analysis needs separate review.",
        "related": "Related stems: Present infinitive: laudā- | -re",
        "heading": {VERBS: "Compare principal parts", NOMINALS: "Compare forms"},
        "analysis": "laudā- | -re · laudā- is the present stem, -re the infinitive ending.",
        "meaning": "Meaning",
    },
}


def role_label(language: str, kind: str, label: str, ordinal: int) -> str:
    """The label of the asked role from the tables in sections 5 and 6 of the contract."""
    words: Any = ROLE_LABELS[language]
    _, role = asked(kind, ordinal)
    if kind == NOMINALS:
        return str(words[NOMINALS][role])
    if role == 3:
        return str(words["ppp"])
    group = {"loquī": "deponent", "audēre": "semi", "gaudēre": "semi"}.get(label, VERBS)
    return str(words[group][role])


def squeezed(text: str) -> str:
    return "".join(text.split())


def display_problems(case: str, dark: bool, cards: list[Json]) -> list[str]:
    """Check front and back of each shown card; colours and layout stay for the eye."""
    language, mode, front_meaning, back_meaning = DISPLAY[case]
    words: Any = ROLE_LABELS[language]
    problems = []
    shown = {(card["type"], card["lemma"], card["ordinal"]) for card in cards}
    wanted = {(kind, label, o) for kind, notes in INVENTORY.items() for label, ords in notes.items() for o in ords}
    if shown != wanted:
        problems.append(f"cards differ: missing {sorted(wanted - shown)}, extra {sorted(shown - wanted)}")
    for card in cards:
        front, back = card["front"], card["back"]
        kind, label, ordinal = card["type"], card["lemma"], card["ordinal"]
        if (kind, label, ordinal) not in wanted:
            continue  # reported above
        name = f"{label} {ordinal}"
        meaning = meaning_of(label)
        meaning = ENGLISH[meaning] if language == "en" else meaning
        shown_roles = unblocked(kind, label)

        def check(ok: bool, text: str, name: str = name) -> None:
            if not ok:
                problems.append(f"{name}: {text}")

        check(front["night"] == dark and back["night"] == dark, "the client theme is not the requested one")
        on_front = meaning if front_meaning == "show" else ""
        problem = front_problem(language, kind, label, ordinal, front["html"], shown_roles, on_front)
        check(not problem, problem)
        problem = answer_problem(language, kind, label, ordinal, back["html"], shown_roles, mode)
        check(not problem, problem)
        check(squeezed(front["text"]) == squeezed(visible(front["html"])), "the styling changes the front")
        own, _, repeated = back["text"].partition(f"\n{label} · ")
        above, table, _ = panel(back["html"])
        check(all(squeezed(line) in squeezed(own) for line in above + table), "the styling hides a part of the answer")
        control = back_meaning == "disclosure" and bool(meaning)
        check(back["open"] == [False] * control, f"the controls are open: {back['open']}")
        want = listed(language, kind, label, shown_roles, mode)
        if meaning:
            want += f" {words['meaning']}" if control else f" · {meaning}"
        check(spaced(repeated) == want, f"below the comparison: {spaced(repeated)}, want {want}")
        want = f"{label} · {want}{meaning * control}"  # the closed control contains the meaning
        rest = spaced(" ".join(visible_lines(back["html"].partition(PANEL_END)[2])))
        check(rest == want, f"the markup below the comparison has {rest}, want {want}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, *arguments: str, text: str) -> argparse.ArgumentParser:
        entry = commands.add_parser(name, help=text)
        for argument in ("kit", *arguments):
            entry.add_argument(argument, type=Path if argument == "kit" else str)
        return entry

    preparing = command("prepare", text="build every fixture")
    preparing.add_argument("--candidate", required=True, help="the accepted revision; src/ must equal it")
    preparing.add_argument("--special-guid", action="store_true", help='give dūcere a GUID with & < > "')
    command("plan", "case", "step", text="write an approved managed update for the import dialog")
    command("after", "case", "step", text="check the closed collection after a step")
    command("refuse", "case", "step", text="check that a changed collection is refused")
    command("revoke", "case", text="revoke the mandate of a delegated card")
    for name, text in (
        ("nine-start", "build the collection for the nine automatic cards"),
        ("nine", "check their import"),
    ):
        command(name, text=text).add_argument("files", type=Path, nargs="+")
    driven = command("drive", "case", text="operate the open import dialog through its webview")
    driven.add_argument("file", type=Path)
    driven.add_argument("--port", type=int, default=9333)
    command("layout", "case", "step", text="enter a printed note type, back or styling in Anki's dialogs")
    command("render", "case", text="show and check each card in the reviewer").add_argument(
        "--dark", action="store_true"
    )
    args = parser.parse_args()
    kit: Path = args.kit.resolve()
    if args.command == "prepare":
        prepare(kit, args.candidate, args.special_guid)
    elif args.command == "nine-start":
        nine_start(kit, [file.resolve() for file in args.files])
    elif args.command == "nine":
        nine(kit, [file.resolve() for file in args.files])
    elif args.command == "revoke":
        revoke(kit, args.case)
    elif args.command == "drive":
        drive(kit, args.case, args.file.resolve(), args.port)
    elif args.command == "render":
        render(kit, args.case, args.dark)
    else:
        {"plan": plan, "after": after, "refuse": refuse, "layout": layout_dialogs}[args.command](
            kit, args.case, args.step
        )


if __name__ == "__main__":
    main()
