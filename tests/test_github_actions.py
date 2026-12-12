"""Supply-chain guard: every GitHub Action is pinned to a commit SHA.

A tag like @v7 can be moved to different code; a full SHA cannot. The version
comment keeps the pin readable and lets Dependabot update it.

Actions listed in UNTAGGED_ACTIONS publish no releases, so their pin names a
commit on main with a dated comment instead. Dependabot can't update those;
refresh them by hand.
"""

import re
from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"
USES = re.compile(r"^\s*(?:-\s*)?uses:\s*(\S+)(.*)$", re.MULTILINE)
PINNED = re.compile(r"([^@\s]+)@[0-9a-f]{40}")
VERSION_COMMENT = re.compile(r"\s+#\s*v\d+(\.\d+)*\s*$")
BRANCH_COMMENT = re.compile(r"\s+#\s*main @ \d{4}-\d{2}-\d{2}\b.*$")
UNTAGGED_ACTIONS = frozenset({"anthropics/claude-code-security-review"})


def pin_problem(ref: str, rest: str) -> str | None:
    """Why a `uses:` line is not an acceptable pin, or None if it is."""
    if ref.startswith("./"):  # local actions live in this repo
        return None
    pinned = PINNED.fullmatch(ref)
    if pinned is None:
        return f"{ref} is not pinned to a commit SHA"
    if VERSION_COMMENT.match(rest):
        return None
    if pinned.group(1) in UNTAGGED_ACTIONS and BRANCH_COMMENT.match(rest):
        return None
    return f"{ref} has no '# vX.Y.Z' comment"


def _workflow_files() -> list[Path]:
    return sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])


def test_workflows_exist() -> None:
    assert _workflow_files(), f"no workflow files found in {WORKFLOWS}"


def test_actions_are_pinned_to_full_commit_shas_with_version_comment() -> None:
    problems = [
        f"{path.name}: {problem}"
        for path in _workflow_files()
        for ref, rest in USES.findall(path.read_text())
        if (problem := pin_problem(ref, rest)) is not None
    ]

    assert not problems, "\n".join(problems)


SHA = "0c6a49f1fa56a1d472575da86a94dbc1edb78eda"


@pytest.mark.parametrize(
    ("line", "ok"),
    [
        (f"uses: actions/checkout@{SHA}  # v7.0.1", True),
        ("uses: ./local-action", True),
        ("uses: actions/checkout@v7.0.1", False),
        (f"uses: actions/checkout@{SHA}", False),
        (
            f"uses: anthropics/claude-code-security-review@{SHA}  # main @ 2026-12-12",
            True,
        ),
        ("uses: anthropics/claude-code-security-review@main", False),
        (f"uses: anthropics/claude-code-security-review@{SHA}  # main", False),
        (f"uses: some/other-action@{SHA}  # main @ 2026-12-12", False),
    ],
)
def test_pin_rules(line: str, ok: bool) -> None:
    ref, rest = USES.findall(line)[0]
    assert (pin_problem(ref, rest) is None) is ok
