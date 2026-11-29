"""review.md beside report.json: one snapshot, inert untrusted text, read-only staleness checks."""

import hashlib
import json
import re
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
from latinitas_cards.pipeline_reporting import NEXT_ACTIONS

UNSAFE = (
    "<img src=https://evil.example/x.png>\n# Forged heading\n[click](https://evil.example) "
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
    assert NEXT_ACTIONS["linguistic"] in text and NEXT_ACTIONS["policy_only"] in text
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
