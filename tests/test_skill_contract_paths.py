"""Drift guard: script paths referenced by skill contracts must exist.

The skill contracts (skills/*/SKILL.md) are prose that points at deterministic
scripts — the Deterministic_First split. A rename under scripts/ or
run_examples/ would today fail at agent runtime on a user's machine, not in
CI. This guard makes every referenced path a CI-checked fact.

Both directions:
  * forward — every referenced path exists (rename drift);
  * inverse — every load-bearing deterministic script is referenced by at
    least one skill contract (orphaning drift: a script the contracts no
    longer point at silently stops being part of the agent surface).

GPU-free, stdlib-only.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_FILES = sorted(REPO_ROOT.glob("skills/*/SKILL.md"))

# scripts/foo.py, run_examples/bar.py — optionally followed by :NN[-NN] line
# anchors or CLI flags, which are not part of the path.
_REF = re.compile(r"\b(?:scripts|run_examples)/[A-Za-z0-9_\-./]+")


def _extract_refs(text: str) -> set[str]:
    refs = set()
    for match in _REF.findall(text):
        ref = match.rstrip(".")            # sentence-final period
        ref = re.sub(r":[\d\-]+$", "", ref)  # :18-20 line anchors
        if ref.endswith("/"):
            continue                        # bare directory mention
        refs.add(ref)
    return refs


def test_skill_files_exist():
    assert SKILL_FILES, "no skills/*/SKILL.md found"


def test_all_referenced_script_paths_exist():
    missing = []
    for skill in SKILL_FILES:
        for ref in sorted(_extract_refs(skill.read_text())):
            if not (REPO_ROOT / ref).exists():
                missing.append(f"{skill.relative_to(REPO_ROOT)} -> {ref}")
    assert not missing, (
        "skill contracts reference paths that do not exist "
        "(rename drift):\n" + "\n".join(missing)
    )


LOAD_BEARING = [
    "scripts/setup_survey.py",
    "scripts/setup_guardrail.py",
    "scripts/setup_verify.py",
    "scripts/setup_sweep.py",
    "scripts/catbench_jobgen.py",
    "scripts/ft_dataset.py",
    "scripts/ft_run.py",
    "scripts/ft_verify.py",
    "scripts/catbench_report.py",
    "scripts/distill_bootstrap.py",
    "scripts/build_lammps_nnmtp.sh",
]


def test_load_bearing_scripts_are_referenced_by_a_skill():
    all_refs: set[str] = set()
    for skill in SKILL_FILES:
        all_refs |= _extract_refs(skill.read_text())
    orphaned = [s for s in LOAD_BEARING if s not in all_refs]
    assert not orphaned, (
        "load-bearing scripts no longer referenced by any skill contract "
        "(orphaning drift):\n" + "\n".join(orphaned)
    )


def test_extractor_strips_anchors_and_punctuation():
    text = (
        "see `scripts/setup_guardrail.py:18-20` and scripts/setup_survey.py. "
        "run run_examples/single_point.py --json now; ignore scripts/ alone"
    )
    assert _extract_refs(text) == {
        "scripts/setup_guardrail.py",
        "scripts/setup_survey.py",
        "run_examples/single_point.py",
    }


def test_every_skill_references_an_executable_path():
    """AC7 proxy: a skill may instruct an agent, but the actions it drives must
    exist as committed files — every SKILL.md names at least one scripts/ or
    run_examples/ path, so no skill can ask an agent to author ad-hoc code."""
    import re

    for skill_md in sorted((REPO_ROOT / "skills").glob("*/SKILL.md")):
        text = skill_md.read_text(encoding="utf-8")
        refs = re.findall(r"(?:scripts|run_examples)/[A-Za-z0-9_./-]+", text)
        assert refs, f"{skill_md.relative_to(REPO_ROOT)} references no scripts/ or run_examples/ path"


def test_every_agents_section_the_skills_and_recipes_cite_exists():
    import re
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    def headings_of(rel: str) -> list[str]:
        return [l for l in (repo / rel).read_text(encoding="utf-8").splitlines() if l.startswith("#")]

    def exists(ref: str, headings: list[str]) -> bool:
        m = re.fullmatch(r"(\d+)([A-Z])?(?:\.(\d+))?", ref)
        top, letter, sub = m.groups()
        if letter:
            return any(h.startswith(f"### ({letter})") for h in headings) and any(h.startswith(f"## {top}.") for h in headings)
        if sub:
            return any(h.startswith(f"### {top}.{sub} ") for h in headings)
        return any(h.startswith(f"## {top}.") for h in headings)

    files = (list((repo / "skills").glob("*/SKILL.md")) + list((repo / "recipes").glob("*.md"))
             + list((repo / "docs" / "agent").glob("*.md")) + [repo / "AGENTS.md"])
    missing = []
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert not re.search(r"AGENTS\.md`? ?§", text), f"{f}: AGENTS.md has no numbered sections any more"
        for rel, ref in re.findall(r"(docs/agent/[a-z]+\.md)`?,? ?§ ?(\d+[A-Z]?(?:\.\d+)?)", text):
            if not (repo / rel).is_file() or not exists(ref, headings_of(rel)):
                missing.append((f.relative_to(repo).as_posix(), rel, ref))
    assert not missing, missing


def test_the_setup_skill_carries_no_hard_coded_gated_list():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "skills" / "setup" / "SKILL.md").read_text(encoding="utf-8")
    assert "facebook/UMA" not in text and "eSEN-30M-OAM" not in text
