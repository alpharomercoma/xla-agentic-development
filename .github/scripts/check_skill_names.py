# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Check that every SKILL.md declares a name matching its directory.

The agentskills.io spec requires `name` to match the parent directory, and Codex
relies on it for invocation. Claude Code is more forgiving, so a mismatch would
otherwise only surface as a skill that works in one tool and not the other.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def frontmatter_name(path: Path) -> str | None:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return None
    _, _, rest = text.partition("---")
    block, _, _ = rest.partition("\n---")
    for line in block.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() == "name":
            return value.strip().strip("\"'")
    return None


def main() -> int:
    failures = []
    for skill_md in sorted(Path("skills").glob("*/SKILL.md")):
        directory = skill_md.parent.name
        declared = frontmatter_name(skill_md)
        if declared is None:
            failures.append(f"{skill_md}: no `name` in frontmatter")
        elif declared != directory:
            failures.append(
                f"{skill_md}: name '{declared}' does not match directory '{directory}'"
            )
        elif not NAME_RE.match(declared):
            failures.append(
                f"{skill_md}: name '{declared}' is not lowercase-kebab-case"
            )

    for failure in failures:
        print(f"::error::{failure}")
    if failures:
        return 1
    print("all skill names match their directories")
    return 0


if __name__ == "__main__":
    sys.exit(main())
