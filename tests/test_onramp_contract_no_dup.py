"""Regression guard for the on-ramp contract surfaces (Phase 5 / G006).

The catbench and distill on-ramp contracts are documented in dedicated
"frozen" surfaces (skills/catbench/SKILL.md -> docs/agent/workflows.md §3B ->
run_examples/catbench_quickstart.py). The single
source of truth for agent strategy is AGENTS.md; the on-ramp surfaces must
POINT to it, never re-encode it. This guard asserts there is no duplicated
knowledge block — zero shared 10-grams between each on-ramp surface and
AGENTS.md — so a future edit that copy-pastes strategy into a surface fails CI.

GPU-free, dependency-free.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENTS = REPO_ROOT / "AGENTS.md"

# On-ramp contract surfaces that must reference (not duplicate) AGENTS.md.
# Scope expansion (P6): every pointer-style skill joins the guard. skills/setup/
# joined in FU7: its former 292-line procedural body was split — duplicated
# knowledge deleted, unique agent-facing procedure moved into docs/agent/install.md §9 (and
# its subsections), and the skill rewritten as a pointer, same as the rest.
ONRAMP_SURFACES = [
    "skills/catbench/SKILL.md",
    "skills/finetune/SKILL.md",
    "skills/distill/SKILL.md",
    "skills/run/SKILL.md",
    "skills/setup/SKILL.md",
    "docs/catbench_data_format.md",
    # G1 (end-to-end recipes): the shared workflow recipes layer a job
    # protocol on AGENTS.md's mechanics sections and must point at them,
    # never restate them. recipes/README.md is the index + protocol.
    "recipes/README.md",
    "recipes/setup.md",
    "recipes/run.md",
    "recipes/catbench.md",
    "recipes/finetune.md",
    "recipes/distill.md",
]
NGRAM = 10


def _ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    # Inline code (`...`) is left out: the same exact command is meant to appear
    # wherever its workflow is named; what must not repeat is the prose around it.
    text = re.sub(r"`[^`\n]*`", " | ", text)
    words = re.sub(r"[^a-z0-9 |]", " ", text.lower()).split()
    return {g for g in (tuple(words[i : i + n]) for i in range(len(words) - n + 1)) if "|" not in g}


def test_onramp_surfaces_exist():
    for rel in ONRAMP_SURFACES:
        assert (REPO_ROOT / rel).is_file(), f"missing on-ramp surface: {rel}"
    assert AGENTS.is_file()


def test_no_shared_10gram_with_agents():
    guide = [AGENTS, *sorted((REPO_ROOT / "docs" / "agent").glob("*.md"))]
    agents_grams = set().union(*(_ngrams(p.read_text(encoding="utf-8")) for p in guide))
    offenders = {}
    for rel in ONRAMP_SURFACES:
        shared = _ngrams((REPO_ROOT / rel).read_text(encoding="utf-8")) & agents_grams
        if shared:
            offenders[rel] = sorted(" ".join(g) for g in shared)[:5]
    assert not offenders, f"on-ramp surfaces re-encode AGENTS.md (shared 10-grams): {offenders}"
