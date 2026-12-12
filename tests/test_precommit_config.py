"""Supply-chain guard: every remote pre-commit hook is pinned to a commit."""

import re
from pathlib import Path

CONFIG = Path(__file__).resolve().parent.parent / ".pre-commit-config.yaml"


def test_remote_hooks_are_pinned_to_full_commit_shas() -> None:
    revs = re.findall(r"^\s*rev:\s*(\S+)", CONFIG.read_text(), flags=re.MULTILINE)

    assert revs, "no rev: entries found"
    for rev in revs:
        assert re.fullmatch(r"[0-9a-f]{40}", rev), f"rev {rev!r} is not a commit SHA"
