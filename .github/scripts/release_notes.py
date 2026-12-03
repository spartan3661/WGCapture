"""Print the CHANGELOG.md section for a release tag (e.g. v0.2.0); exit 1 if there is none.

Usage: python release_notes.py TAG [CHANGELOG]
"""
import re
import sys

tag = sys.argv[1]
path = sys.argv[2] if len(sys.argv) > 2 else "CHANGELOG.md"
version = tag[1:] if tag.startswith("v") else tag

lines = open(path, encoding="utf-8").read().splitlines()
heading = re.compile(r"^## \[?(?P<version>[^\]\s]+)\]?")

section = None
for line in lines:
    m = heading.match(line)
    if m:
        if section is not None:
            break
        if m.group("version") == version:
            section = []
        continue
    if section is not None:
        section.append(line)

if section is None or not "".join(section).strip():
    print(f"::error::{path} has no section for {version}; add '## [{version}]' before tagging",
          file=sys.stderr)
    sys.exit(1)
print("\n".join(section).strip())
