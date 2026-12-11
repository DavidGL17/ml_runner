"""Print one version's entry from CHANGELOG.md, for the GitHub Release notes.

Usage: python .github/scripts/changelog_section.py <crate|exporter> <version> [changelog]

Prints the body of the `### <version> (...)` heading under `## Rust crate` (crate)
or `## Python exporter` (exporter), up to the next `###` or `##` heading.
Exits with an error if the entry is missing or empty, so the publish jobs stop
before anything is published.
"""

import sys
from pathlib import Path

SECTIONS = {"crate": "## Rust crate", "exporter": "## Python exporter"}


def changelog_section(text: str, package: str, version: str) -> str:
    """Return the body of `version`'s entry in `package`'s section of `text`."""
    section_heading = SECTIONS[package]
    in_section = False
    body: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("## "):
            if body is not None:
                break
            in_section = line.startswith(section_heading)
        elif line.startswith("### ") and in_section:
            if body is not None:
                break
            title = line.removeprefix("### ").strip()
            if title == version or title.startswith(f"{version} "):
                body = []
        elif body is not None:
            body.append(line)
    if body is None:
        msg = f"no '### {version}' entry under '{section_heading}' in the changelog"
        raise ValueError(msg)
    notes = "\n".join(body).strip()
    if not notes:
        msg = f"the '### {version}' entry under '{section_heading}' is empty"
        raise ValueError(msg)
    return notes


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3) or argv[0] not in SECTIONS:
        sys.stderr.write(f"usage: changelog_section.py <{'|'.join(SECTIONS)}> <version> [changelog]\n")
        return 2
    package, version = argv[0], argv[1]
    path = Path(argv[2]) if len(argv) == 3 else Path("CHANGELOG.md")
    try:
        notes = changelog_section(path.read_text(encoding="utf-8"), package, version)
    except (OSError, ValueError) as e:
        sys.stderr.write(f"error: {e}\n")
        return 1
    sys.stdout.write(notes + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
