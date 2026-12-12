"""Installed-wheel control: no checkout imports or unshipped evidence fallback."""

import os
import subprocess
import sys
from pathlib import Path

from bounded_reference_test import bounded_fixture
from grammar_pipeline_test import call


def test_installed_wheel_evidence_and_non_html_integrity(tmp_path: Path) -> None:
    project = Path(__file__).resolve().parents[2]
    profile, objectives = bounded_fixture(tmp_path / "inputs", "īnsula")
    root = tmp_path / "run"
    call(
        "adapt",
        "--kind",
        "phrase-inputs",
        "--profile",
        str(profile),
        "--objectives",
        str(objectives),
        "--output",
        str(root),
    )
    environment = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}

    def run(*args: str, cwd: Path = tmp_path) -> str:
        result = subprocess.run(args, cwd=cwd, env=environment, text=True, capture_output=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    wheel_dir = tmp_path / "dist"
    run("uv", "build", "--wheel", "--out-dir", str(wheel_dir), cwd=project)
    requirements = tmp_path / "requirements.txt"
    requirements.write_text(
        run("uv", "export", "--locked", "--no-dev", "--no-hashes", "--no-emit-project", cwd=project)
    )
    venv = tmp_path / "installed"
    run("uv", "venv", "--python", sys.executable, str(venv))
    python = str(venv / "bin" / "python")
    dependencies = ["-r", str(requirements)]
    if "MUTANT_UNDER_TEST" in environment:
        # Instrumented wheels import mutmut, and stats trampolines read its config from cwd.
        constraints = tmp_path / "constraints.txt"
        constraints.write_text(run("uv", "export", "--locked", "--only-dev", "--no-hashes", cwd=project))
        dependencies.extend(["-c", str(constraints), "mutmut"])
        (tmp_path / "pyproject.toml").symlink_to(project / "pyproject.toml")
    run("uv", "pip", "install", "--python", python, *dependencies, str(next(wheel_dir.glob("*.whl"))))
    output = run(
        python,
        "-I",
        "-c",
        """
import sys
from pathlib import Path
import latinitas_cards
from latinitas_cards.acceptance_policy import implementation_digest
from latinitas_cards.latin_library import ProcessingUnavailable
from latinitas_cards.pipeline_consumers import current_cards, load_run, load_source, rule_checks
from latinitas_cards.production_evidence import REFERENCES, reference_evidence

project, profile, root = map(Path, sys.argv[1:])
assert not Path(latinitas_cards.__file__).is_relative_to(project)
saved = load_run(root)
def checks():
    card = current_cards(profile, saved.profile, saved.objectives, root)[0][0]
    return rule_checks(load_source(profile, saved.profile), card, root)
assert len(reference_evidence()) == 9
assert all(c.result == 'pass' for c in checks())
original_digest = implementation_digest()
for name in ('production-source-manifest.json', 'wiktionary-insula.excerpt.txt', 'REFERENCE-NOTICE.txt'):
    path = REFERENCES / name
    original = path.read_bytes()
    for missing in (False, True):
        if missing:
            path.unlink()
        else:
            path.write_bytes(original + b'altered')
        assert implementation_digest() != original_digest
        try:
            reference_evidence()
        except ProcessingUnavailable:
            pass
        else:
            raise AssertionError('accepted changed/missing ' + name)
        assert all(c.result != 'pass' for c in checks())
        path.write_bytes(original)
assert implementation_digest() == original_digest
assert all(c.result == 'pass' for c in checks())
print('PASS: installed wheel; all adopted resources; supported cell; six non-HTML integrity refusals')
""",
        str(project),
        str(profile),
        str(root),
    )
    assert "six non-HTML integrity refusals" in output
