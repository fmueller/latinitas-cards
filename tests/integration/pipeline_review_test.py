"""review.md beside report.json: one snapshot, inert untrusted text, read-only staleness checks."""

import hashlib
import json
import re
from html import unescape
from pathlib import Path

import pytest
from grammar_pipeline_test import (
    as_historical,
    call,
    configure_pipeline_http,
    rebind,
    runner,
    synthetic_pipeline_http,
    write,
)
from markdown_it import MarkdownIt
from meaning_evidence_test import captured_answer, meaning_fixture

from latinitas_cards.cli import app
from latinitas_cards.review_guidance import ACTIONS

UNSAFE = (
    "<img src=https://evil.example/x.png>\n\n# Forged heading\n[click](https://evil.example) "
    "![pixel](https://evil.example/p.png) \x1b[31m``tick`` $ latinitas-cards pipeline review --accept\u202e"
)


def test_mixed_run_writes_matching_inert_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import grammar_pipeline_test as fixtures

    monkeypatch.setattr(fixtures, "provider_answer", captured_answer)
    profile, objectives = meaning_fixture(tmp_path, "en")
    data = json.loads((tmp_path / "inputs.json").read_text())
    data["entries"][0]["forms"] = data["entries"][0]["forms"][:1]
    rebind(profile, data)
    raw = json.loads(objectives.read_text())
    # A second card carries unchecked, hostile explanation prose next to the fully checked one.
    raw["forms"].append({**raw["forms"][0], "object_key": "prose", "explanation": UNSAFE, "caveats": []})
    write(objectives, raw)
    output = tmp_path / "workflow"
    with synthetic_pipeline_http() as (url, _, _):
        configure_pipeline_http(profile, url)
        settings = json.loads(profile.read_text())
        settings["selection"]["entries"] = ["v"]
        settings["processing"]["max_source_units"] = None
        write(profile, settings)
        result = call("run", "--profile", str(profile), "--objectives", str(objectives), "--output", str(output))
        human = runner.invoke(app, ["pipeline", "resume", "--run", str(output / "run")])
    report, review = output / "report.json", output / "review.md"
    assert result["review"] == {"path": str(review), "state": "current"}
    text = review.read_text()
    assert f"`{hashlib.sha256(report.read_bytes()).hexdigest()}`" in text.splitlines()[2]
    cards = [o for o in result["outcome_report"]["details"]["outcomes"] if o["card_key"]]
    assert sorted(o["hold"] for o in cards) == ["linguistic", "policy_only"]
    assert {o["outcome"] for o in cards} == {"withheld"} and result["file_export"]["exported"] == 0
    assert {o["reason"] for o in cards} == {"policy_not_enabled"}
    prose = next(o for o in cards if o["hold"] == "linguistic")
    states = {c["assertion_id"]: c["state"] for c in prose["claims"]}
    assert states["explanation"] == "unchecked" and states["target"] == "supported"
    assert prose["preview_answer"].endswith(UNSAFE)
    # Hostile prose never becomes markup, a remote resource, a heading or a terminal control.
    html = MarkdownIt("commonmark").render(text)
    outside_code = re.sub(r"<code>.*?</code>", "", html, flags=re.DOTALL)
    for marker in ("evil.example", "Forged heading", "--accept", "<img", "<a ", "\x1b", "\u202e"):
        assert marker not in outside_code, marker
    assert "\x1b" not in text and "\u202e" not in text
    # The hostile prose is still listed, escaped, with the withheld card's preview and next action.
    assert "Forged heading" in text and "\\u001b" in text and "\\u202e" in text
    assert ACTIONS["linguistic"] in text and ACTIONS["policy_only"] in text
    assert "policy-only hold" in text and "linguistic hold" in text
    assert "No items are withheld." not in text
    # Human output is a short summary with both paths; --json above parsed as pure JSON.
    assert human.exit_code == 0, human.output
    assert human.stdout.count("\n") <= 8 and "{" not in human.stdout
    assert f"Report: {report}" in human.stdout and f"Review: {review} (current)" in human.stdout
    # Editing the Markdown approves nothing; a changed report.json flags the pair as stale.
    review.write_text(text.replace("policy-only hold", "accepted"))
    assert {c["state"] for c in call("preview", "--run", str(output / "run"))["cards"]} == {"withheld"}
    edited = review.read_bytes()
    report.write_bytes(report.read_bytes() + b"\n")
    assert call("report", "--run", str(output / "run"))["review"]["state"] == "stale"
    # Human report leads with the same short counts and both paths, without writing either file.
    stored = report.read_bytes()
    summary = runner.invoke(app, ["pipeline", "report", "--run", str(output / "run")]).stdout.splitlines()[:6]
    assert f"Report: {report}" in summary and f"Review: {review} (stale)" in summary
    assert "Withheld by hold: 1 linguistic, 1 policy_only" in summary
    assert report.read_bytes() == stored and review.read_bytes() == edited
    # A historical report states that holds were not recorded instead of reporting none.
    historical = json.loads(stored)
    historical["outcome_report"] = as_historical(historical["outcome_report"], 3)
    historical["outcome_report"]["record"]["run_id"] += "\u202e\u2028"
    write(report, historical)
    printed = runner.invoke(app, ["pipeline", "report", "--run", str(output / "run")]).stdout
    summary = printed.splitlines()[:6]
    assert "Withheld by hold: not recorded in report v3" in summary and f"Report: {report}" in summary
    # Bidi overrides and Unicode line separators are shown escaped, as in review.md.
    assert "\u202e" not in printed and "\u2028" not in printed and "\\u202e\\u2028" in printed
    report.write_bytes(stored)
    review.write_text("edited\n")
    assert call("report", "--run", str(output / "run"))["review"]["state"] == "invalid"
    review.unlink()
    assert call("report", "--run", str(output / "run"))["review"]["state"] == "missing"
    assert not review.exists()


@pytest.mark.parametrize("presentation", ["answer-only", "supported-details"])
@pytest.mark.parametrize("analysis", ["unavailable", "unknown", "compatible", "disagreement"])
def test_v3_actionable_review_matches_packet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, presentation: str, analysis: str
) -> None:
    from cltk_fakes import install_v2
    from production_presentation_test import production_fixture

    from latinitas_cards.cltk_library import CLTKLatinLibrary, Token, WorkerResult

    profile, objectives = production_fixture(tmp_path, presentation)
    settings = json.loads(profile.read_bytes())
    settings["selection"]["entries"] = ["v"]
    write(profile, settings)
    if analysis == "unknown":
        raw = json.loads(objectives.read_bytes())
        raw["forms"][0]["caveats"] = [UNSAFE]
        write(objectives, raw)

    def load(self: CLTKLatinLibrary, text: str) -> WorkerResult:
        # A disagreeing analyzer reads every macron-bearing exact query as an adverb.
        adverb = analysis == "disagreement" and text != text.replace("ā", "a").replace("ō", "o")
        reading = (text, "ADV") if adverb else ("amo", "VERB")
        return WorkerResult(
            normalized=text,
            tokens=(Token(text=text, start=0, end=len(text), lemma=reading[0], upos=reading[1], feats=""),),
            models=("synthetic-engineering-only",),
            error="synthetic unavailable" if analysis == "unavailable" else None,
            network_attempts=0,
        )

    resources = install_v2(monkeypatch, tmp_path, load)
    output = tmp_path / "workflow"
    call(
        "run",
        "--profile",
        str(profile),
        "--objectives",
        str(objectives),
        "--output",
        str(output),
        "--prepare-only",
        *resources,
    )
    root = output / "run"
    for stage in ("analyze", "propose", "counter_check", "decide", "select"):
        result = call("stage", stage, "--run", str(root))
        if stage == "analyze" and analysis == "unavailable":
            diagnostic = next(o for o in result["outcome_report"]["details"]["outcomes"] if o["card_key"])
            assert diagnostic["guidance"]["category"] == "setup"
            assert diagnostic["review"]["analyzer_evidence"]
    outcome = next(o for o in result["outcome_report"]["details"]["outcomes"] if o["card_key"])
    shown = call(
        "review-packet", "--run", str(root), "--note-id", outcome["note_id"], "--card-key", outcome["card_key"]
    )
    assert result["outcome_report"]["schema_version"] == 7
    # Profile v3 has no adaptive graph: no chain in the report or review.
    assert outcome["adaptive_chain"] is None
    assert shown["version"] == 2
    assert shown["prompt"] == outcome["preview_prompt"]
    assert shown["answer"] == outcome["preview_answer"]
    assert shown["review"] == outcome["review"]
    assert shown["review"]["reviewed_sha256"] == shown["reviewed_sha256"]
    assert shown["review"]["binding"] == shown["binding"]
    assert shown["review"]["assertions"] == shown["assertions"]
    assert shown["guidance"] == outcome["guidance"]
    assert (
        shown["guidance"]["category"]
        == {
            "unavailable": "setup",
            "unknown": "linguistic",
            "compatible": "policy_only",
            "disagreement": "policy_only",
        }[analysis]
    )
    assert shown["review"]["presentation"] == presentation
    assert shown["review"]["omissions"][0]["reason"] == "optional_not_presented"
    assert shown["review"]["analyzer_evidence"]
    text = (output / "review.md").read_text()
    assert "Review presentation: 2" in text and "Adaptive chain" not in text
    html = MarkdownIt("commonmark").render(text)
    for label, expected in (("Front", shown["prompt"]), ("Back", shown["answer"])):
        body = re.search(rf"<li>{label}: (.*?)</li>", html, flags=re.DOTALL)
        assert body is not None
        displayed = unescape(re.sub(r"<[^>]*>", "", body[1].replace("<br>", "\n"))).strip()
        assert displayed == expected.replace("\x1b", "\\u001b").replace("\u202e", "\\u202e")
    assert (
        text.index("Front:") < text.index("Back:") < text.index("Recommended action:") < text.index("Reviewed SHA-256:")
    )
    assert shown["guidance"]["explanation"] in text
    assert shown["guidance"]["recommended_action"] in text
    assert "not decisions or acceptance evidence" in text
    assert shown["reviewed_sha256"] in text
    assert {c["state"] for c in call("preview", "--run", str(root))["cards"]} == {"withheld"}
    assert result.get("file_export", {}).get("exported", 0) == 0
    from latinitas_cards.acceptance_records import canonical, digest
    from latinitas_cards.pipeline_reporting import safe_snapshot

    assert digest({"binding": shown["binding"], "assertions": shown["assertions"]}) == shown["reviewed_sha256"]
    for assertion in shown["assertions"]:
        assert canonical(assertion).decode().replace("\\", "\\u005c").replace("\u202e", "\\u202e") in unescape(html)
    omission = shown["review"]["omissions"][0]
    assert omission["text"] in text and "not an asserted claim" in text
    assert "Analyzer provenance:" in text
    resolution = outcome["cltk_resolution"]
    codes = {
        "unavailable": ["analyzer_query_only", "isolation_unavailable"],
        "unknown": ["analyzer_query_only", "independent_support_unresolved"],
        "compatible": ["analyzer_query_only"],
        "disagreement": ["reference_resolved", "analyzer_query_only"],
    }[analysis]
    assert resolution["guidance_version"] == "cltk-guidance/1"
    assert [g["code"] for g in resolution["guidance"]] == codes
    assert {c["status"] for c in resolution["comparisons"]} == {
        {
            "unavailable": "unavailable",
            "unknown": "unresolved",
            "compatible": "independently-supported",
            "disagreement": "reference-resolved",
        }[analysis]
    }
    assert [v["variant"] for v in resolution["comparisons"][-1]["variants"]] == ["exact", "macron-stripped"]
    # Exact card sides first, then fixed guidance, then comparison evidence and digests.
    assert (
        text.index("Back:")
        < text.index("CLTK guidance (cltk-guidance/1")
        < text.index("Reviewed SHA-256:")
        < text.index("CLTK comparison ")
        < text.index("Resolution SHA-256:")
    )
    for guidance in resolution["guidance"]:
        assert guidance["explanation"] in text
    printed = runner.invoke(app, ["pipeline", "report", "--run", str(root)]).stdout
    expected = {
        "unavailable": "1 analyzer_query_only, 1 isolation_unavailable",
        "unknown": "1 analyzer_query_only, 1 independent_support_unresolved",
        "compatible": "1 analyzer_query_only",
        "disagreement": "1 reference_resolved, 1 analyzer_query_only",
    }[analysis]
    assert f"CLTK guidance (cltk-guidance/1; not acceptance evidence): {expected}" in printed
    secret = shown["answer"].splitlines()[0]
    with pytest.raises(ValueError, match="report_credential_collision"):
        safe_snapshot(result, (secret,))
    outcome["preview_answer"] += " Bearer SYNTHETIC_TOKEN"
    with pytest.raises(ValueError, match="report_credential_collision"):
        safe_snapshot(result)
    if analysis == "compatible":
        from pipeline_human_review_test import evidence_file, review

        evidence = evidence_file(tmp_path / "withheld.json", shown)
        recorded = runner.invoke(
            app,
            review(root, shown, shown["reviewed_sha256"], evidence, "--decision", "withheld", "--attest-human-review"),
        )
        assert recorded.exit_code == 0, recorded.output
        after = call(
            "review-packet", "--run", str(root), "--note-id", shown["note_id"], "--card-key", shown["card_key"]
        )
        assert after["current"]["state"] == "withheld"
        assert after["review"]["analyzer_evidence"] == shown["review"]["analyzer_evidence"]
        analysis_path = next((root / "analyses").glob("*.json"))
        saved_analysis = json.loads(analysis_path.read_bytes())
        check = next(
            c for c in saved_analysis["checks"] if any(e["source"] == "bound-cltk-comparison" for e in c["evidence"])
        )
        comparison = next(e for e in check["evidence"] if e["source"] == "bound-cltk-comparison")
        comparison["text"] += " tampered"
        write(analysis_path, saved_analysis)
        metadata_path = root / "analysis-contexts" / analysis_path.name
        metadata = json.loads(metadata_path.read_bytes())
        metadata["analysis_digest"] = hashlib.sha256(analysis_path.read_bytes()).hexdigest()
        write(metadata_path, metadata)
        corrupted = call(
            "review-packet", "--run", str(root), "--note-id", shown["note_id"], "--card-key", shown["card_key"]
        )
        assert corrupted["review"]["analyzer_evidence"] == []
        from latinitas_cards.acceptance import check_envelope
        from latinitas_cards.pipeline_consumers import Analysis

        parsed = Analysis.read_json(canonical(saved_analysis))
        altered_check = next(c for c in parsed.checks if c.id == check["id"])
        check["input_sha256"] = digest(
            check_envelope(
                parsed.binding,
                parsed.versions,
                "rule",
                tuple(a for a in parsed.assertions if a.id == altered_check.id),
                reference_constraints=altered_check.evidence,
            )
        )
        write(analysis_path, saved_analysis)
        metadata["analysis_digest"] = hashlib.sha256(analysis_path.read_bytes()).hexdigest()
        write(metadata_path, metadata)
        rebound = call(
            "review-packet", "--run", str(root), "--note-id", shown["note_id"], "--card-key", shown["card_key"]
        )
        assert rebound["review"]["analyzer_evidence"] == []
