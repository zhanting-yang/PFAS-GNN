"""
check_ascii.py — Fail if non-ASCII characters appear in source files.

Intended to keep the repository English-only after the translation of all
comments and console outputs. Run manually or via GitHub Actions
(.github/workflows/ascii-check.yml). Files under the data/ directory are
exempt (they may contain non-ASCII metadata).

Usage:
    python scripts/check_ascii.py
Exit code 0 = clean; exit code 1 = non-ASCII text found.
"""

import pathlib
import sys

EXEMPT_DIRS = {"data", ".git", ".github", "results", "figures", "models"}


def main() -> int:
    bad = []
    for p in pathlib.Path(".").rglob("*"):
        if not p.is_file():
            continue
        if any(part in EXEMPT_DIRS for part in p.parts):
            continue
        if p.suffix.lower() not in {".py", ".md", ".yml", ".yaml", ".txt",
                                    ".toml", ".cfg", ".json"}:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if any(ord(ch) > 127 for ch in line):
                bad.append(f"{p}:{i}: {line.strip()[:80]}")
    if bad:
        print("Non-ASCII text found in source files:")
        print("\n".join(bad))
        return 1
    print("OK: source files are ASCII-only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
