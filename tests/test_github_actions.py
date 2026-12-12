"""Supply-chain guard: every GitHub Action is pinned to a commit SHA.

A tag like @v7 can be moved to different code; a full SHA cannot. The version
comment keeps the pin readable and lets Dependabot update it.
"""

import re
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"
USES = re.compile(r"^\s*(?:-\s*)?uses:\s*(\S+)(.*)$", re.MULTILINE)
PINNED = re.compile(r"[^@\s]+@[0-9a-f]{40}")
VERSION_COMMENT = re.compile(r"\s+#\s*v\d+(\.\d+)*\s*$")


def _workflow_files() -> list[Path]:
    return sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])


def test_workflows_exist() -> None:
    assert _workflow_files(), f"no workflow files found in {WORKFLOWS}"


def test_actions_are_pinned_to_full_commit_shas_with_version_comment() -> None:
    problems: list[str] = []
    for path in _workflow_files():
        for ref, rest in USES.findall(path.read_text()):
            if ref.startswith("./"):  # local actions live in this repo
                continue
            if not PINNED.fullmatch(ref):
                problems.append(f"{path.name}: {ref} is not pinned to a commit SHA")
            elif not VERSION_COMMENT.match(rest):
                problems.append(f"{path.name}: {ref} has no '# vX.Y.Z' comment")

    assert not problems, "\n".join(problems)
