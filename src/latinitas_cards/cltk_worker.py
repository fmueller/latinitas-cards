"""Private isolated CPU worker for the stock CLTK Latin Stanza pipeline."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

from .acceptance_records import canonical
from .annotation import analyze_cltk_word
from .cltk_library import Token, WorkerResult, resource_fingerprint


def deny_network(attempts: list[str]) -> None:
    def audit(event: str, args: tuple[object, ...]) -> None:
        if (event == "socket.__new__" and args[1] in (2, 10)) or event in (
            "socket.connect",
            "socket.connect_ex",
            "socket.getaddrinfo",
            "socket.gethostbyname",
            "urllib.Request",
        ):
            attempts.append(event)
            raise PermissionError("CLTK offline worker denies network access")

    sys.addaudithook(audit)


def preflight(resources: Path, package: str = "default") -> tuple[str, ...]:
    """Resolve the stock backend's complete load list without initializing models."""
    from stanza.resources.common import (
        add_dependencies,
        flatten_processor_list,
        load_resources_json,
        maintain_processor_list,
        process_pipeline_parameters,
    )

    lang, _, package, processors = process_pipeline_parameters(
        "Latin", str(resources), package, "tokenize,pos,lemma,depparse"
    )
    metadata = load_resources_json(str(resources))
    lang = lang.lower()
    while "alias" in metadata[lang]:
        lang = metadata[lang]["alias"]
    selected = maintain_processor_list(metadata, lang, package, processors)
    if not {"tokenize", "pos", "lemma", "depparse"} <= {name for name, _ in selected}:
        raise ValueError("complete local tokenize/pos/lemma/depparse models required")
    selected = flatten_processor_list(add_dependencies(metadata, lang, selected))
    paths = []
    for processor, model in selected:
        path = resources / lang / processor / (model + ".pt")
        if not path.resolve().is_relative_to((resources / "la").resolve()):
            raise ValueError("selected CLTK/Stanza resources must remain inside the fingerprinted Latin model tree")
        if not path.is_file():
            raise ValueError(
                f"local CLTK/Stanza model missing: {processor}/{model}; provision it before offline execution"
            )
        expected = metadata[lang][processor][model]
        actual = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
        if actual not in (expected["md5"], expected.get("alternate_md5")):
            raise ValueError(f"local CLTK/Stanza model checksum mismatch: {processor}/{model}")
        paths.append(path.relative_to(resources).as_posix())
    return tuple(sorted(set(paths)))


def main() -> None:
    attempts: list[str] = []
    deny_network(attempts)
    normalized = ""
    tokens: tuple[Token, ...] = ()
    models: tuple[str, ...] = ()
    error = None
    try:
        request = json.loads(sys.stdin.buffer.read())
        resources = Path(request["resources"])
        if resource_fingerprint(resources) != request["fingerprint"]:
            raise ValueError("CLTK resource fingerprint changed before worker initialization")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            models = preflight(resources)
            from cltk import NLP

            torch = import_module("torch")
            if torch.cuda.is_available():
                raise ValueError("CLTK worker requires CPU-only execution")
            nlp: Any = NLP(language_code="lat", backend="stanza", suppress_banner=True)
            doc = nlp.analyze(request["text"])
            normalized = doc.normalized_text or ""
            collected = []
            for word in doc.words:
                mapped = analyze_cltk_word(word)
                collected.append(
                    Token(
                        text=word.string or "",
                        start=word.index_char_start,
                        end=word.index_char_stop,
                        lemma=mapped.lemma,
                        upos=mapped.upos,
                        feats=mapped.morph_features,
                    )
                )
            tokens = tuple(collected)
        if resource_fingerprint(resources) != request["fingerprint"]:
            raise ValueError("CLTK resource fingerprint changed during worker analysis")
    except Exception as exc:
        error = f"CLTK setup/analysis unavailable ({type(exc).__name__}): {exc}"
    sys.stdout.buffer.write(
        canonical(
            WorkerResult(
                normalized=normalized, tokens=tokens, models=models, error=error, network_attempts=len(attempts)
            )
        )
    )


if __name__ == "__main__":
    main()
